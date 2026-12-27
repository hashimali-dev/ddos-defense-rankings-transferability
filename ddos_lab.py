#!/usr/bin/env python3
"""
ddos_lab.py -- unified in-memory DDoS defensive laboratory (single traffic generator for all experiments).

Experiments:
  * E1  : detector comparison (D1-D4), per-type recall, episode detection, significance tests
  * E2  : open-loop mitigation policies under assumed detection delays
  * E3 / E1 extras:
  * D4  : lightweight deep-learning baseline (dense autoencoder, trained on normal windows only)
  * E3  : closed-loop joint evaluation (detector alarms -> persistence/cooldown -> mitigation)
  * A1  : leave-one-feature-out ablation of D3 (h_dport, syn_ratio, new_src_frac)
  * L1  : inference-latency and model-footprint comparison

Simulation only: nothing is sent on any network; everything is held in memory.
All experiments of the paper (E1, E2, E3, A1, L1) share the one generator below.
"""
import argparse, json, os, pickle, time, tracemalloc
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ID_SPACE = 10**6
N_CLIENTS = 3000
BASE_PPS = 1500
PORTS = np.array([80, 443, 53, 22, 8080, 25])
PORT_P = np.array([.30, .45, .10, .05, .07, .03])
FEATS = ["log_pps", "mean_size", "log_nsrc", "h_src", "h_dport", "top1_share",
         "syn_ratio", "udp_ratio", "new_src_frac"]
D1_FEATS = ["log_pps", "h_src", "h_dport", "syn_ratio", "new_src_frac", "top1_share", "mean_size"]
TYPES = ["syn", "udp", "http", "pulse", "flash"]
WARM, N_TRAIN, N_TEST = 300, 3600, 2400
HIST_WIN = 300
BUDGET_B = 75


# ----------------------------------------------------------------------------- generator
class Gen:
    def __init__(self, rng):
        self.r = rng
        self.client_ids = rng.choice(ID_SPACE, N_CLIENTS, replace=False)
        w = rng.lognormal(0, 1.0, N_CLIENTS)
        self.cum = np.cumsum(w / w.sum())
        self.last_seen = np.full(ID_SPACE, -10**6, dtype=np.int32)  # feature state

    def legit(self, t, mult=1.0, flash_pool=None):
        r = self.r
        lam = BASE_PPS * (1 + 0.2 * np.sin(2 * np.pi * t / 1440.0)) * mult
        n = max(int(r.poisson(lam)), 1)
        src = self.client_ids[np.minimum(np.searchsorted(self.cum, r.random(n)), N_CLIENTS - 1)]
        p_new = 0.01
        if flash_pool is not None:
            p_new = 0.35
        m = r.random(n) < p_new
        if m.any():
            src[m] = flash_pool[r.integers(0, len(flash_pool), m.sum())] if flash_pool is not None \
                else r.integers(0, ID_SPACE, m.sum())
        port = r.choice(PORTS, n, p=PORT_P)
        size = np.where(r.random(n) < 0.6, r.integers(60, 120, n), r.integers(1000, 1500, n))
        syn = r.random(n) < (0.12 if flash_pool is not None else 0.06)
        udp = port == 53
        return src, port, size, syn, udp

    def attack(self, kind, t, t_e, inten, st):
        r = self.r
        if kind == "pulse" and ((t - t_e) % 10) >= 5:
            return None
        n = int(r.poisson(inten * BASE_PPS))
        if n == 0:
            return None
        if kind == "syn":
            src = r.integers(0, ID_SPACE, n); port = r.choice([80, 443], n)
            size = np.full(n, 60); syn = np.ones(n, bool); udp = np.zeros(n, bool)
        elif kind == "udp":
            src = st["refl"][np.minimum(np.searchsorted(st["refl_cum"], r.random(n)), 59)]
            port = r.integers(1024, 65536, n); size = r.integers(900, 1500, n)
            syn = np.zeros(n, bool); udp = np.ones(n, bool)
        elif kind == "http":
            src = st["hosts"][r.integers(0, len(st["hosts"]), n)]
            port = r.choice([80, 443], n); size = r.integers(300, 601, n)
            syn = r.random(n) < 0.10; udp = np.zeros(n, bool)
        else:  # pulse
            src = st["hosts"][r.integers(0, len(st["hosts"]), n)]
            port = r.integers(1, 65536, n); size = r.integers(100, 200, n)
            syn = r.random(n) < 0.30; udp = r.random(n) < 0.50
        return src, port, size, syn, udp

    def episode_state(self, kind):
        r = self.r
        st = {}
        if kind == "udp":
            st["refl"] = r.integers(0, ID_SPACE, 60)
            w = 1 / np.sqrt(np.arange(1, 61)); st["refl_cum"] = np.cumsum(w / w.sum())
        elif kind == "http":
            st["hosts"] = np.concatenate([r.choice(self.client_ids, 800, replace=False),
                                          r.integers(0, ID_SPACE, 3200)])
        elif kind == "pulse":
            st["hosts"] = r.integers(0, ID_SPACE, 500)
        elif kind == "flash":
            st["pool"] = r.integers(0, ID_SPACE, 2000)
            st["mult"] = r.uniform(2, 5)
        return st


def make_schedule(rng, start, end, kinds):
    """episodes (start, length, kind, intensity) inside [start,end) never crossing the boundary"""
    eps, t = [], start + int(rng.integers(20, 120))
    while True:
        L = int(rng.integers(40, 121))
        if t + L > end:
            break
        kind = kinds[int(rng.integers(0, len(kinds)))]
        inten = float(np.exp(rng.uniform(np.log(0.03), np.log(5.0))))
        eps.append((t, L, kind, inten))
        t += L + int(rng.integers(100, 261))
    return eps


def featurize(g, t, pk):
    src, port, size, syn, udp = pk
    n = len(src)
    us, cs = np.unique(src, return_counts=True)
    pr = cs / n
    h_src = float(-(pr * np.log2(pr)).sum())
    _, cp = np.unique(port, return_counts=True)
    pp = cp / n
    h_dp = float(-(pp * np.log2(pp)).sum())
    new = float(np.mean((t - g.last_seen[src]) > HIST_WIN))
    g.last_seen[src] = t
    return [np.log(n), float(size.mean()), np.log(len(us)), h_src, h_dp,
            float(cs.max() / n), float(syn.mean()), float(udp.mean()), new]


def run_period(g, t0, n_win, eps, keep_packets=False, legit_counts=None):
    """generate n_win windows starting at time index t0; return features, labels, types, (packets)"""
    ev = {}
    for (s, L, kind, inten) in eps:
        st = g.episode_state(kind)
        for t in range(s, s + L):
            ev[t] = (kind, s, inten, st)
    X, y, typ, pks = [], [], [], []
    for t in range(t0, t0 + n_win):
        e = ev.get(t)
        flash_pool = None; mult = 1.0
        if e is not None and e[0] == "flash":
            flash_pool, mult = e[3]["pool"], e[3]["mult"]
        s, p, z, sy, ud = g.legit(t, mult, flash_pool)
        atk = np.zeros(len(s), bool)
        label, ty = 0, "normal"
        if e is not None:
            ty = e[0]
            if e[0] != "flash":
                a = g.attack(e[0], t, e[1], e[2], e[3])
                if a is not None:
                    s = np.concatenate([s, a[0]]); p = np.concatenate([p, a[1]])
                    z = np.concatenate([z, a[2]]); sy = np.concatenate([sy, a[3]])
                    ud = np.concatenate([ud, a[4]])
                    atk = np.concatenate([atk, np.ones(len(a[0]), bool)])
                    label = 1
        X.append(featurize(g, t, (s, p, z, sy, ud)))
        y.append(label); typ.append(ty)
        if keep_packets:
            pks.append((s.astype(np.int32), atk))
        if legit_counts is not None and label == 0:
            legit_counts.append(np.unique(s[~atk], return_counts=True)[1])
    return np.array(X), np.array(y), np.array(typ), pks


# ----------------------------------------------------------------------------- detectors
class RobustZ:
    name = "D1"
    def fit(self, X, y):
        Xn = X[y == 0][:, [FEATS.index(f) for f in D1_FEATS]]
        self.m = np.median(Xn, 0)
        self.s = 1.4826 * np.median(np.abs(Xn - self.m), 0) + 1e-9
        self.tau = np.quantile(self.score(X[y == 0]), 0.99)
        return self
    def score(self, X):
        Xs = X[:, [FEATS.index(f) for f in D1_FEATS]]
        return np.abs((Xs - self.m) / self.s).max(1)


class IForest:
    name = "D2"
    def __init__(self, seed): self.seed = seed
    def fit(self, X, y):
        self.m = IsolationForest(n_estimators=200, random_state=self.seed).fit(X[y == 0])
        self.tau = np.quantile(self.score(X[y == 0]), 0.99)
        return self
    def score(self, X): return -self.m.score_samples(X)


class RForest:
    name = "D3"
    def __init__(self, seed, drop=()):
        self.seed, self.drop = seed, drop
        self.idx = [i for i, f in enumerate(FEATS) if f not in drop]
    def fit(self, X, y):
        self.m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                        class_weight="balanced_subsample",
                                        random_state=self.seed, n_jobs=1).fit(X[:, self.idx], y)
        self.tau = 0.5
        return self
    def score(self, X):
        pr = self.m.predict_proba(X[:, self.idx])
        return pr[:, 1] if pr.shape[1] > 1 else np.zeros(len(X))


class AutoEnc:
    """D4: dense autoencoder 9-16-4-16-9 (scikit-learn MLPRegressor), normal windows only."""
    name = "D4"
    def __init__(self, seed): self.seed = seed
    def fit(self, X, y):
        Xn = X[y == 0]
        self.sc = StandardScaler().fit(Xn)
        Z = self.sc.transform(Xn)
        self.m = MLPRegressor(hidden_layer_sizes=(16, 4, 16), activation="tanh", max_iter=400,
                              learning_rate_init=3e-3, random_state=self.seed).fit(Z, Z)
        self.tau = np.quantile(self.score(Xn), 0.99)
        return self
    def score(self, X):
        Z = self.sc.transform(X)
        return ((self.m.predict(Z) - Z) ** 2).mean(1)


def alarms(det, X): return (det.score(X) > det.tau).astype(int)


# ----------------------------------------------------------------------------- metrics
def prf(y, a):
    tp = int(((a == 1) & (y == 1)).sum()); fp = int(((a == 1) & (y == 0)).sum())
    fn = int(((a == 0) & (y == 1)).sum()); tn = int(((a == 0) & (y == 0)).sum())
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F, (fp / (fp + tn) if fp + tn else 0.0)


def detection_row(det, X, y, typ):
    sc = det.score(X); a = (sc > det.tau).astype(int)
    P, R, F, FPR = prf(y, a)
    try: auc = roc_auc_score(y, sc)
    except ValueError: auc = np.nan
    row = dict(precision=P, recall=R, f1=F, fpr=FPR, auc=auc)
    for k in ["syn", "udp", "http", "pulse"]:
        m = typ == k
        row["rec_" + k] = a[m & (y == 1)].mean() if (m & (y == 1)).any() else np.nan
    mf = typ == "flash"
    row["fpr_flash"] = a[mf].mean() if mf.any() else np.nan
    return row, a


# ----------------------------------------------------------------------------- policies
POLICIES = ["global_cap", "per_source", "history", "history+per_source"]
CAP_C = 2250


def window_groups(src, atk):
    us, inv = np.unique(src, return_inverse=True)
    c = np.bincount(inv).astype(float)
    ca = np.bincount(inv, weights=atk.astype(float), minlength=len(us))
    return us, c, ca, c - ca


def apply_policy(policy, src, atk, last, tref, Lcap, rng):
    """expected (attack, legit) packets passed in one window under an ACTIVE policy.
    last/tref define the known-source history: known <=> tref - last[src] <= HIST_WIN."""
    n = len(src); na = float(atk.sum()); nl = n - na
    if policy == "none":
        return na, nl
    if policy == "global_cap":
        if n <= CAP_C:
            return na, nl
        f = CAP_C / n
        return na * f, nl * f
    us, c, ca, cl = window_groups(src, atk)
    if policy == "per_source":
        f = np.minimum(c, Lcap) / c
        return float((ca * f).sum()), float((cl * f).sum())
    kn = (tref - last[us]) <= HIST_WIN
    ua, ul = float(ca[~kn].sum()), float(cl[~kn].sum())
    k = int(min(BUDGET_B, ua + ul))
    pa = int(rng.hypergeometric(int(ua), int(ul), k)) if ua + ul > 0 and k > 0 else 0
    pl = k - pa
    if policy == "history":
        return float(ca[kn].sum()) + pa, float(cl[kn].sum()) + pl
    f = np.minimum(c, Lcap) / c           # history+per_source
    return float((ca[kn] * f[kn]).sum()) + pa, float((cl[kn] * f[kn]).sum()) + pl


# ----------------------------------------------------------------------------- E2 (open loop)
def run_e2(g, rng, ref_last, Lcap, n_eps=12, T=60, delays=(1, 3, 10)):
    rows = []
    for kind in ["syn", "udp", "http", "pulse", "flash"]:
        for ep in range(n_eps):
            inten = float(rng.uniform(1, 5)); t0 = int(rng.integers(0, 1440))
            st = g.episode_state(kind)
            win = []
            for j in range(T):
                t = t0 + j
                if kind == "flash":
                    s, p, z, sy, ud = g.legit(t, st["mult"], st["pool"]); atk = np.zeros(len(s), bool)
                else:
                    s, p, z, sy, ud = g.legit(t); atk = np.zeros(len(s), bool)
                    a = g.attack(kind, t, t0, inten, st)
                    if a is not None:
                        s = np.concatenate([s, a[0]]); atk = np.concatenate([atk, np.ones(len(a[0]), bool)])
                win.append((s, atk))
            na = np.array([w[1].sum() for w in win], float); nl = np.array([(~w[1]).sum() for w in win], float)
            for pol in POLICIES:
                pr = np.random.default_rng(int(rng.integers(0, 2**31)))
                ap = np.zeros(T); lp = np.zeros(T)
                for j, (s, atk) in enumerate(win):
                    ap[j], lp[j] = apply_policy(pol, s, atk, ref_last, WARM, Lcap, pr)
                for d in delays:
                    A_p = na[:d].sum() + ap[d:].sum(); L_p = nl[:d].sum() + lp[d:].sum()
                    rows.append(dict(kind=kind, policy=pol, d=d,
                                     attack_pass=A_p / na.sum() if na.sum() > 0 else np.nan,
                                     legit_loss=1 - L_p / nl.sum()))
            for d in delays:
                rows.append(dict(kind=kind, policy="none", d=d,
                                 attack_pass=1.0 if na.sum() > 0 else np.nan, legit_loss=0.0))
    return rows


# ----------------------------------------------------------------------------- E3 (closed loop)
class Mitigator:
    """policy driven by an alert state machine (2-on / 10-off, as in ddos_guard.py)."""
    def __init__(self, rng, policy, Lcap):
        self.r, self.policy, self.L = rng, policy, Lcap
        self.clean = np.full(ID_SPACE, -10**6, dtype=np.int32)
        self.active = False; self.on = 0; self.off = 0

    def apply(self, t, src, atk):
        if not self.active:
            return float(atk.sum()), float((~atk).sum())
        return apply_policy(self.policy, src, atk, self.clean, t, self.L, self.r)

    def update_detector(self, t, a, src):
        if a == 0:
            self.clean[src] = t
        if a:
            self.on += 1; self.off = 0
        else:
            self.off += 1; self.on = 0
        if not self.active and self.on >= 2:
            self.active = True
        elif self.active and self.off >= 10:
            self.active = False


def closed_loop(seed, alarms_by_det, y, typ, pks, test_eps, t0, Lcap, oracle_delay=3):
    n = len(pks)
    orc_active = np.zeros(n, bool)
    for (s, L, kind, _) in test_eps:
        if kind != "flash":
            orc_active[max(s - t0 + oracle_delay, 0): s - t0 + L] = True
    ep_att = [(s - t0, L, kind) for (s, L, kind, _) in test_eps if kind != "flash"]
    out = []
    for pi, pol in enumerate(POLICIES):
        for ci, name in enumerate(["oracle_d3"] + list(alarms_by_det)):
            mit = Mitigator(np.random.default_rng([5000 + seed, pi, ci]), pol, Lcap)
            A_off = A_pass = L_off = L_pass = 0.0
            Lf_off = Lf_pass = Ln_off = Ln_pass = 0.0
            act = np.zeros(n, bool)
            for i in range(n):
                src, atk = pks[i]; t = t0 + i
                if name == "oracle_d3":
                    mit.active = bool(orc_active[i])
                act[i] = mit.active
                pa, pl = mit.apply(t, src, atk)
                na, nl = float(atk.sum()), float((~atk).sum())
                A_off += na; A_pass += pa; L_off += nl; L_pass += pl
                if typ[i] == "flash": Lf_off += nl; Lf_pass += pl
                elif typ[i] == "normal": Ln_off += nl; Ln_pass += pl
                if name == "oracle_d3":
                    if y[i] == 0: mit.clean[src] = t
                else:
                    mit.update_detector(t, int(alarms_by_det[name][i]), src)
            delays, nm = [], 0
            for (s, L, kind) in ep_att:
                idx = np.where(act[s:s + L])[0]
                if len(idx):
                    nm += 1; delays.append(int(idx[0]))
            out.append(dict(seed=seed, policy=pol, cfg=name,
                attack_pass=A_pass / A_off if A_off else np.nan,
                legit_loss_total=1 - L_pass / L_off,
                legit_loss_flash=(1 - Lf_pass / Lf_off) if Lf_off else np.nan,
                legit_loss_normal=(1 - Ln_pass / Ln_off) if Ln_off else np.nan,
                false_active_frac=float(act[y == 0].mean()),
                ep_mitigated=nm / len(ep_att) if ep_att else np.nan,
                e2e_delay_median=float(np.median(delays)) if delays else np.nan,
                e2e_delay_mean=float(np.mean(delays)) if delays else np.nan))
    return out


def ep_stats(a, y, te_eps, te0):
    det, dl = 0, []
    eps = [e for e in te_eps if e[2] != "flash"]
    for (s, L, kind, _) in eps:
        w = np.where((a[s - te0:s - te0 + L] == 1) & (y[s - te0:s - te0 + L] == 1))[0]
        if len(w):
            det += 1; dl.append(int(w[0]))
    return (det / len(eps) if eps else np.nan,
            float(np.median(dl)) if dl else np.nan, float(np.mean(dl)) if dl else np.nan)


# ----------------------------------------------------------------------------- main
def one_seed(seed, verbose=True):
    rng = np.random.default_rng(1000 + seed)
    g = Gen(rng)
    run_period(g, 0, WARM, [])
    ref_last = g.last_seen.copy()                       # clean history frozen for E2
    tr_eps = make_schedule(rng, WARM, WARM + N_TRAIN, ["syn", "udp", "http", "flash"])
    lc = []
    Xtr, ytr, ttr, _ = run_period(g, WARM, N_TRAIN, tr_eps, legit_counts=lc)
    Lcap = float(np.ceil(np.quantile(np.concatenate(lc), 0.999)))
    te0 = WARM + N_TRAIN
    te_eps = make_schedule(rng, te0, te0 + N_TEST, ["syn", "udp", "http", "pulse", "flash"])
    Xte, yte, tte, pks = run_period(g, te0, N_TEST, te_eps, keep_packets=True)
    dets = dict(D1=RobustZ().fit(Xtr, ytr), D2=IForest(seed).fit(Xtr, ytr),
                D3=RForest(seed).fit(Xtr, ytr), D4=AutoEnc(seed).fit(Xtr, ytr))
    det_rows, al = [], {}
    for k, d in dets.items():
        row, a = detection_row(d, Xte, yte, tte)
        row["ep_detected"], row["delay_median"], row["delay_mean"] = ep_stats(a, yte, te_eps, te0)
        row.update(seed=seed, det=k); det_rows.append(row); al[k] = a
    imp = dict(seed=seed, **{f: float(v) for f, v in zip(FEATS, dets["D3"].m.feature_importances_)})
    abl_rows = []
    for name, drop in [("full", ()), ("-h_dport", ("h_dport",)), ("-syn_ratio", ("syn_ratio",)),
                       ("-new_src_frac", ("new_src_frac",)),
                       ("-all three", ("h_dport", "syn_ratio", "new_src_frac"))]:
        d = dets["D3"] if name == "full" else RForest(seed, drop).fit(Xtr, ytr)
        row, _ = detection_row(d, Xte, yte, tte); row.update(seed=seed, variant=name); abl_rows.append(row)
    cl_rows = closed_loop(seed, al, yte, tte, pks, te_eps, te0, Lcap)
    e2_rows = [dict(seed=seed, **r) for r in run_e2(g, rng, ref_last, Lcap)]
    meta = dict(seed=seed, L_per_source=Lcap, train_flash_windows=int((ttr == "flash").sum()),
                train_attack_windows=int(ytr.sum()), test_attack_windows=int(yte.sum()),
                test_flash_windows=int((tte == "flash").sum()),
                test_pulse_windows=int(((tte == "pulse") & (yte == 1)).sum()),
                n_test_att_eps=sum(1 for e in te_eps if e[2] != "flash"))
    lat = latency(dets, Xte) if seed == 0 else None
    if verbose:
        print(f"seed {seed}: " + " ".join(f"{r['det']} F1={r['f1']:.3f}" for r in det_rows), flush=True)
    return det_rows, abl_rows, cl_rows, e2_rows, imp, meta, lat



def a2_seed(seed):
    """A2: class-coverage test -- every detector re-trained with flash-crowd windows removed from training."""
    rng = np.random.default_rng(1000 + seed)
    g = Gen(rng)
    run_period(g, 0, WARM, [])
    tr_eps = make_schedule(rng, WARM, WARM + N_TRAIN, ["syn", "udp", "http", "flash"])
    Xtr, ytr, ttr, _ = run_period(g, WARM, N_TRAIN, tr_eps)
    te0 = WARM + N_TRAIN
    te_eps = make_schedule(rng, te0, te0 + N_TEST, ["syn", "udp", "http", "pulse", "flash"])
    Xte, yte, tte, _ = run_period(g, te0, N_TEST, te_eps)
    keep = ttr != "flash"
    rows = []
    for var, (X, y) in {"with flash in training": (Xtr, ytr), "flash removed from training": (Xtr[keep], ytr[keep])}.items():
        for k, d in dict(D1=RobustZ(), D2=IForest(seed), D3=RForest(seed), D4=AutoEnc(seed)).items():
            d.fit(X, y)
            row, _ = detection_row(d, Xte, yte, tte); row.update(seed=seed, det=k, variant=var); rows.append(row)
    return rows


def latency(dets, Xte, n=300):
    out = []
    for k, d in dets.items():
        # score exactly one window at a time (streaming use)
        for i in range(10): d.score(Xte[i:i + 1])
        ts = []
        for i in range(n):
            t0 = time.perf_counter(); d.score(Xte[i:i + 1]); ts.append((time.perf_counter() - t0) * 1e3)
        tracemalloc.start(); d.score(Xte[0:1]); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        obj = d.m if hasattr(d, "m") and not isinstance(d, RobustZ) else d
        size = len(pickle.dumps(d))
        # batch throughput
        t0 = time.perf_counter(); d.score(Xte[:2000]); bt = (time.perf_counter() - t0) / 2000 * 1e3
        out.append(dict(det=k, lat_median_ms=float(np.median(ts)), lat_p95_ms=float(np.percentile(ts, 95)),
                        batch_ms_per_window=bt, peak_alloc_kb=peak / 1024, model_kb=size / 1024))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20, help="run seeds [start, seeds)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--a2-only", action="store_true", help="run only the class-coverage test A2")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.a2_only:
        rows = []
        for s_ in range(a.start, a.seeds):
            rows += a2_seed(s_); print("A2 seed", s_, flush=True)
        pd.DataFrame(rows).to_csv(f"{a.outdir}/a2_class_coverage_{a.start}.csv", index=False)
        return
    D, A, C, E, I, M, L = [], [], [], [], [], [], None
    t0 = time.time()
    for s in range(a.start, a.seeds):
        d, ab, cl, e2, imp, meta, lat = one_seed(s)
        D += d; A += ab; C += cl; E += e2; I.append(imp); M.append(meta)
        if lat: L = lat
    for name, rows in [("detection_per_seed", D), ("ablation_per_seed", A), ("closed_loop_per_seed", C),
                       ("e2_per_episode", E), ("feature_importance", I), ("dataset_sizes", M)]:
        pd.DataFrame(rows).to_csv(f"{a.outdir}/{name}.csv", index=False)
    if L: json.dump(L, open(f"{a.outdir}/latency.json", "w"), indent=1)
    json.dump(dict(seconds=time.time() - t0), open(f"{a.outdir}/run_meta.json", "w"))
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
