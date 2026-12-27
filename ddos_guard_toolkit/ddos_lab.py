#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ddos_lab.py -- مختبر محاكاة للكشف عن هجمات DDoS والتخفيف منها
================================================================
DDoS Detection & Mitigation Lab (defensive, simulation-only)

Everything here operates on *synthetic aggregated packet attributes*
(source id, dst port, size, SYN flag, UDP flag) held in memory. No real
packets are crafted or sent, and no network I/O is performed. The goal is
to evaluate DEFENSIVE mechanisms under controlled, reproducible conditions.

Experiments
-----------
E1  Detection  : three detectors on 1-second windows
                 (D1) robust z-score on entropy/volume features  (statistical)
                 (D2) Isolation Forest, trained on normal traffic only (unsupervised)
                 (D3) Random Forest, trained on labelled windows       (supervised)
                 Chronological train/test split; a *novel* attack family
                 ("pulse"/carpet-bombing) appears only in the test period;
                 flash crowds act as a hard legitimate negative class.
E2  Mitigation : packet-level policies applied after detection
                 (none | global cap | per-source limit | history-based
                 filtering | history + per-source), with detection delay.

Usage
-----
    python ddos_lab.py --seeds 10 --windows 6000 --outdir results
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score

# ----------------------------------------------------------------------------
# Global simulation constants
# ----------------------------------------------------------------------------
ID_SPACE = 1_000_000          # size of the (synthetic) source-identifier space
N_CLIENTS = 3000              # legitimate client population
BASE_PPS = 1500               # mean legitimate packets per 1-second window
HISTORY_W = 300               # a source is "known" if seen in last 300 windows
WARMUP = 300                  # windows discarded before the dataset starts
DPORTS = np.array([80, 443, 53, 22, 8080, 25])
DPORT_CDF = np.cumsum([0.30, 0.45, 0.10, 0.05, 0.07, 0.03])
ATTACK_KINDS = ("syn", "udp", "http", "pulse")
FEATURES = ["log_pps", "mean_size", "log_nsrc", "h_src", "h_dport",
            "top1_share", "syn_ratio", "udp_ratio", "new_src_frac"]
STAT_FEATURES = ["log_pps", "h_src", "h_dport", "syn_ratio",
                 "new_src_frac", "top1_share", "mean_size"]


def entropy_bits(counts):
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


# ----------------------------------------------------------------------------
# Traffic generator
# ----------------------------------------------------------------------------
class TrafficGenerator:
    """Generates per-window synthetic packet arrays for legit and attack traffic."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.clients = r.choice(ID_SPACE, N_CLIENTS, replace=False)
        w = r.lognormal(0.0, 1.0, N_CLIENTS)
        self.cdf = np.cumsum(w / w.sum())
        # botnet: 20% compromised *legitimate* clients, 80% unseen hosts
        n_bot = 4000
        comp = r.choice(self.clients, int(0.2 * n_bot), replace=False)
        other = r.choice(ID_SPACE, n_bot - len(comp), replace=False)
        self.bots = np.concatenate([comp, other])
        self.reflectors = r.choice(ID_SPACE, 60, replace=False)
        self.pulse_bots = r.choice(self.bots, 500, replace=False)
        self.last_seen = np.full(ID_SPACE, -10 ** 6, dtype=np.int32)
        self.last_seen[self.clients] = 0

    # ---- legitimate -------------------------------------------------------
    def legit(self, t, mult=1.0, fresh_extra=0.0, pool=None, syn_rate=0.06):
        r = self.rng
        lam = BASE_PPS * mult * (1 + 0.2 * np.sin(2 * np.pi * t / 1440.0))
        n = int(r.poisson(lam))
        src = self.clients[np.minimum(np.searchsorted(self.cdf, r.random(n)), N_CLIENTS - 1)]
        fresh = r.random(n) < (0.01 + fresh_extra)
        k = int(fresh.sum())
        if k:
            src[fresh] = (r.choice(pool, k) if pool is not None
                          else r.integers(0, ID_SPACE, k))
        dport = DPORTS[np.minimum(np.searchsorted(DPORT_CDF, r.random(n)), 5)]
        small = r.random(n) < 0.6
        size = np.where(small, r.integers(60, 120, n), r.integers(1000, 1500, n))
        syn = r.random(n) < syn_rate
        udp = (dport == 53) & (r.random(n) < 0.9)
        return dict(src=src, dport=dport, size=size, syn=syn, udp=udp,
                    attack=np.zeros(n, bool))

    # ---- attacks ------------------------------------------------------------
    def attack(self, kind, intensity):
        r = self.rng
        if kind == "syn":                       # spoofed-source SYN flood
            n = int(BASE_PPS * intensity)
            src = r.integers(0, ID_SPACE, n)
            dport = np.full(n, r.choice([80, 443]))
            return self._pack(src, dport, np.full(n, 60), np.ones(n, bool), np.zeros(n, bool))
        if kind == "udp":                       # reflection/amplification responses
            n = int(BASE_PPS * intensity)
            w = 1.0 / np.arange(1, len(self.reflectors) + 1) ** 0.5
            idx = np.searchsorted(np.cumsum(w / w.sum()), r.random(n))
            src = self.reflectors[np.minimum(idx, len(self.reflectors) - 1)]
            return self._pack(src, r.integers(1024, 65535, n), r.integers(900, 1500, n),
                              np.zeros(n, bool), np.ones(n, bool))
        if kind == "http":                      # application-layer botnet flood
            n = int(BASE_PPS * intensity)
            src = self.bots[r.integers(0, len(self.bots), n)]
            return self._pack(src, r.choice([80, 443], n), r.integers(300, 600, n),
                              r.random(n) < 0.10, np.zeros(n, bool))
        if kind == "pulse":                     # novel: carpet-bombing, many ports
            n = int(BASE_PPS * intensity)
            src = self.pulse_bots[r.integers(0, len(self.pulse_bots), n)]
            return self._pack(src, r.integers(1, 65535, n), r.integers(100, 200, n),
                              r.random(n) < 0.30, r.random(n) < 0.5)
        raise ValueError(kind)

    @staticmethod
    def _pack(src, dport, size, syn, udp):
        return dict(src=src, dport=dport, size=size, syn=syn, udp=udp,
                    attack=np.ones(len(src), bool))

    # ---- one window ----------------------------------------------------------
    def window(self, t, kind=None, intensity=1.0, phase_on=True, pool=None):
        if kind == "flash":
            lg = self.legit(t, mult=intensity, fresh_extra=0.35, pool=pool, syn_rate=0.12)
            return lg
        lg = self.legit(t)
        if kind in ATTACK_KINDS and phase_on:
            at = self.attack(kind, intensity)
            return {k: np.concatenate([lg[k], at[k]]) for k in lg}
        return lg


def featurize(t, pk, last_seen, update=True):
    src = pk["src"]
    n = len(src)
    u, c = np.unique(src, return_counts=True)
    ud, cd = np.unique(pk["dport"], return_counts=True)
    new_frac = float(np.mean(last_seen[src] < t - HISTORY_W))
    if update:
        last_seen[src] = t
    return dict(log_pps=np.log1p(n), mean_size=float(pk["size"].mean()),
                log_nsrc=np.log1p(len(u)), h_src=entropy_bits(c), h_dport=entropy_bits(cd),
                top1_share=float(c.max() / n), syn_ratio=float(pk["syn"].mean()),
                udp_ratio=float(pk["udp"].mean()), new_src_frac=new_frac)


# ----------------------------------------------------------------------------
# Scenario scheduling and dataset generation
# ----------------------------------------------------------------------------
def make_schedule(rng, start, end, kinds, probs):
    """Non-overlapping episodes inside [start, end)."""
    ev, t = [], start + int(rng.integers(60, 160))
    while True:
        length = int(rng.integers(40, 121))
        if t + length >= end - 5:
            break
        kind = str(rng.choice(kinds, p=probs))
        intensity = float(np.exp(rng.uniform(np.log(0.03), np.log(5.0))))
        if kind == "flash":
            intensity = float(rng.uniform(2.0, 5.0))
        ev.append(dict(start=t, end=t + length, kind=kind, intensity=intensity))
        t += length + int(rng.integers(100, 260))
    return ev


def simulate(seed, n_windows):
    gen = TrafficGenerator(seed)
    r = gen.rng
    split = WARMUP + int(0.6 * n_windows)
    total = WARMUP + n_windows
    kinds_tr = ["syn", "udp", "http", "flash"]
    kinds_te = ["syn", "udp", "http", "flash", "pulse"]
    sched = (make_schedule(r, WARMUP, split, kinds_tr, [0.28, 0.28, 0.28, 0.16]) +
             make_schedule(r, split, total, kinds_te, [0.22, 0.22, 0.22, 0.16, 0.18]))
    kind_at = {}
    for i, e in enumerate(sched):
        e["id"] = i
        e["pool"] = (r.integers(0, ID_SPACE, 2000) if e["kind"] == "flash" else None)
        for t in range(e["start"], e["end"]):
            kind_at[t] = e
    rows = []
    for t in range(1, total):
        e = kind_at.get(t)
        if e is None:
            pk, kind, ep = gen.window(t), "normal", -1
        else:
            on = True
            if e["kind"] == "pulse":
                on = ((t - e["start"]) // 5) % 2 == 0
            pk = gen.window(t, e["kind"], e["intensity"], on, e["pool"])
            kind, ep = e["kind"], e["id"]
        if t < WARMUP:
            featurize(t, pk, gen.last_seen)       # warm the history only
            continue
        f = featurize(t, pk, gen.last_seen)
        f.update(t=t, kind=kind, episode=ep, label=int(pk["attack"].any()),
                 split="train" if t < split else "test")
        rows.append(f)
    return pd.DataFrame(rows), sched


# ----------------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------------
class RobustZ:
    """D1: max |robust z-score| over selected features; threshold = quantile on train-normal."""

    def __init__(self, q=0.99):
        self.q = q

    def fit(self, X, y):
        Xn = X[y == 0][STAT_FEATURES]
        self.med = Xn.median()
        self.mad = (Xn - self.med).abs().median() * 1.4826 + 1e-9
        self.thr = np.quantile(self.score(X[y == 0]), self.q)
        return self

    def score(self, X):
        z = ((X[STAT_FEATURES] - self.med) / self.mad).abs()
        return z.max(axis=1).values


class IForest:
    """D2: Isolation Forest fitted on normal windows only."""

    def __init__(self, q=0.99, seed=0):
        self.q, self.seed = q, seed

    def fit(self, X, y):
        self.m = IsolationForest(n_estimators=200, random_state=self.seed)
        self.m.fit(X[y == 0][FEATURES])
        self.thr = np.quantile(self.score(X[y == 0]), self.q)
        return self

    def score(self, X):
        return -self.m.score_samples(X[FEATURES])


class RForest:
    """D3: Random Forest on labelled windows (threshold 0.5)."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        self.m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                        class_weight="balanced_subsample",
                                        random_state=self.seed, n_jobs=1)
        self.m.fit(X[FEATURES], y)
        self.thr = 0.5
        self.imp = dict(zip(FEATURES, self.m.feature_importances_))
        return self

    def score(self, X):
        return self.m.predict_proba(X[FEATURES])[:, 1]


def evaluate_detector(det, te, sched_te):
    s = det.score(te)
    alarm = s > det.thr
    y = te["label"].values
    tp = int((alarm & (y == 1)).sum())
    fp = int((alarm & (y == 0)).sum())
    fn = int((~alarm & (y == 1)).sum())
    tn = int((~alarm & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    out = dict(precision=prec, recall=rec, f1=f1, fpr=fp / max(fp + tn, 1),
               auc=roc_auc_score(y, s))
    kinds = te["kind"].values
    mf, mn = kinds == "flash", kinds == "normal"
    out["fpr_flash"] = float(alarm[mf].mean()) if mf.any() else np.nan
    out["fpr_normal"] = float(alarm[mn].mean()) if mn.any() else np.nan
    for k in ATTACK_KINDS:
        m = (kinds == k) & (y == 1)
        out["recall_" + k] = float(alarm[m].mean()) if m.any() else np.nan
    # episode-level detection and delay
    ts, eps = te["t"].values, te["episode"].values
    delays, detected, n_ep = [], 0, 0
    for e in sched_te:
        if e["kind"] not in ATTACK_KINDS:
            continue
        n_ep += 1
        idx = np.where((eps == e["id"]) & (y == 1) & alarm)[0]
        if len(idx):
            detected += 1
            delays.append(int(ts[idx[0]] - e["start"]))
    out["episode_detect_rate"] = detected / max(n_ep, 1)
    out["median_delay"] = float(np.median(delays)) if delays else np.nan
    out["_scores"] = s
    return out


# ----------------------------------------------------------------------------
# Mitigation policies (packet-level, per window)
# ----------------------------------------------------------------------------
def policy_none(pk, ctx):
    return np.ones(len(pk["src"]), bool)


def policy_global_cap(pk, ctx):
    n = len(pk["src"])
    cap = ctx["cap"]
    if n <= cap:
        return np.ones(n, bool)
    keep = np.zeros(n, bool)
    keep[ctx["rng"].choice(n, cap, replace=False)] = True
    return keep


def _per_source_mask(src, limit, rng):
    n = len(src)
    if n == 0:
        return np.zeros(0, bool)
    perm = rng.permutation(n)
    s = src[perm]
    order = np.argsort(s, kind="stable")
    ss = s[order]
    start = np.ones(n, bool)
    start[1:] = ss[1:] != ss[:-1]
    first = np.maximum.accumulate(np.where(start, np.arange(n), 0))
    keep_sorted = (np.arange(n) - first) < limit
    mp = np.empty(n, bool)
    mp[order] = keep_sorted
    mask = np.empty(n, bool)
    mask[perm] = mp
    return mask


def policy_per_source(pk, ctx):
    return _per_source_mask(pk["src"], ctx["limit"], ctx["rng"])


def policy_history(pk, ctx):
    known = ctx["known"][pk["src"]]
    keep = known.copy()
    unk = np.where(~known)[0]
    budget = ctx["budget"]
    if len(unk) > budget:
        keep[ctx["rng"].choice(unk, budget, replace=False)] = True
    else:
        keep[unk] = True
    return keep


def policy_history_plus_source(pk, ctx):
    keep = policy_history(pk, ctx)
    idx = np.where(keep)[0]
    sub = _per_source_mask(pk["src"][idx], ctx["limit"], ctx["rng"])
    out = np.zeros(len(keep), bool)
    out[idx[sub]] = True
    return out


POLICIES = {"none": policy_none, "global_cap": policy_global_cap,
            "per_source": policy_per_source, "history": policy_history,
            "history+per_source": policy_history_plus_source}


def mitigation_experiment(seed, reps=12, ep_len=60, delays=(1, 3, 10)):
    """For each event kind, simulate `reps` episodes; the policy becomes active
    `delay` windows after the episode starts (modelling detection latency)."""
    gen = TrafficGenerator(10_000 + seed)
    rng = gen.rng
    # calibrate per-source limit: 99.9th percentile of legit per-source counts
    cnts = []
    for t in range(1, WARMUP + 1):
        pk = gen.legit(t)
        _, c = np.unique(pk["src"], return_counts=True)
        cnts.append(c)
        gen.last_seen[pk["src"]] = t
    limit = int(np.ceil(np.quantile(np.concatenate(cnts), 0.999)))
    cap = int(1.5 * BASE_PPS)
    budget = int(0.05 * BASE_PPS)
    t = WARMUP
    recs = []
    for kind in ("syn", "udp", "http", "pulse", "flash"):
        for rep in range(reps):
            for _ in range(30):                                  # quiet gap
                t += 1
                pk = gen.legit(t)
                gen.last_seen[pk["src"]] = t
            inten = (float(rng.uniform(2.0, 5.0)) if kind == "flash"
                     else float(np.exp(rng.uniform(np.log(1.0), np.log(5.0)))))
            pool = rng.integers(0, ID_SPACE, 2000) if kind == "flash" else None
            known = gen.last_seen >= (t - HISTORY_W)             # frozen at episode start
            ctx = dict(rng=rng, cap=cap, limit=limit, budget=budget, known=known)
            per = {p: [] for p in POLICIES}
            off_a, off_l = [], []
            for w in range(ep_len):
                t += 1
                on = ((w // 5) % 2 == 0) if kind == "pulse" else True
                pk = gen.window(t, kind, inten, on, pool)
                a = pk["attack"]
                off_a.append(int(a.sum()))
                off_l.append(int((~a).sum()))
                for name, fn in POLICIES.items():
                    keep = fn(pk, ctx)
                    per[name].append((int((keep & a).sum()), int((keep & ~a).sum())))
            for d in delays:
                for name in POLICIES:
                    pa = sum(per["none"][w][0] if w < d else per[name][w][0] for w in range(ep_len))
                    pl = sum(per["none"][w][1] if w < d else per[name][w][1] for w in range(ep_len))
                    recs.append(dict(seed=seed, kind=kind, delay=d, policy=name,
                                     attack_pass=pa / max(sum(off_a), 1) if sum(off_a) else np.nan,
                                     legit_loss=1 - pl / max(sum(off_l), 1)))
    return pd.DataFrame(recs), dict(limit=limit, cap=cap, budget=budget)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--windows", type=int, default=6000)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--reps", type=int, default=12, help="episodes per kind in E2")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    det_rows, mit_frames, imps, sizes = [], [], [], []
    t0 = time.time()
    for seed in range(a.seeds):
        df, sched = simulate(seed, a.windows)
        tr, te = df[df.split == "train"], df[df.split == "test"]
        sched_te = [e for e in sched if e["start"] >= tr["t"].max()]
        sizes.append(dict(seed=seed, train=len(tr), test=len(te),
                          train_attack=int(tr.label.sum()), test_attack=int(te.label.sum())))
        dets = {"D1_RobustZ": RobustZ().fit(tr, tr.label.values),
                "D2_IsolationForest": IForest(seed=seed).fit(tr, tr.label.values),
                "D3_RandomForest": RForest(seed=seed).fit(tr, tr.label.values)}
        imps.append(dets["D3_RandomForest"].imp)
        for name, d in dets.items():
            m = evaluate_detector(d, te, sched_te)
            m.pop("_scores")
            m.update(seed=seed, detector=name)
            det_rows.append(m)
        mdf, params = mitigation_experiment(seed, reps=a.reps)
        mit_frames.append(mdf)
        print(f"seed {seed} done  ({time.time() - t0:.0f}s)  limit={params['limit']}", flush=True)

    det = pd.DataFrame(det_rows)
    mit = pd.concat(mit_frames)
    det.to_csv(os.path.join(a.outdir, "detection_per_seed.csv"), index=False)
    mit.to_csv(os.path.join(a.outdir, "mitigation_per_seed.csv"), index=False)
    pd.DataFrame(sizes).to_csv(os.path.join(a.outdir, "dataset_sizes.csv"), index=False)

    metric_cols = [c for c in det.columns if c not in ("seed", "detector")]
    summ = det.groupby("detector")[metric_cols].agg(["mean", "std"]).round(4)
    summ.to_csv(os.path.join(a.outdir, "detection_summary.csv"))
    msum = (mit.groupby(["delay", "kind", "policy"])[["attack_pass", "legit_loss"]]
            .agg(["mean", "std"]).round(4))
    msum.to_csv(os.path.join(a.outdir, "mitigation_summary.csv"))
    imp = pd.DataFrame(imps).agg(["mean", "std"]).T.round(4)
    imp.to_csv(os.path.join(a.outdir, "rf_feature_importance.csv"))
    json.dump(dict(args=vars(a), mitigation_params=params,
                   runtime_sec=round(time.time() - t0, 1)),
              open(os.path.join(a.outdir, "run_meta.json"), "w"), indent=2)
    pd.set_option("display.width", 220, "display.max_columns", 50)
    print("\n=== DETECTION (mean over seeds) ===")
    print(det.groupby("detector")[metric_cols].mean().round(3).T)
    print("\n=== MITIGATION (delay=3) ===")
    print(mit[mit.delay == 3].groupby(["kind", "policy"])[["attack_pass", "legit_loss"]].mean().round(3))


if __name__ == "__main__":
    main()
