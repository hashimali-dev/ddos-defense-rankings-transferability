#!/usr/bin/env python3
"""
ddos_lab_ext.py -- additional experiments for ddos_lab.py (same generator, same seeds, same splits).

  T1  : threshold sensitivity of D1-D4 and validation-based tuning of all detectors. The last 20% of the
        training period (cut at an episode boundary) is the validation split; the test period is never
        used for selection. After selection each detector is refitted on the whole training period.
  D5  : LSTM over a sequence of k consecutive windows (PyTorch, CPU), supervised like D3.
  D6  : 1D-CNN over the same sequences, supervised like D3.
  E3x : closed-loop evaluation (as E3 of ddos_lab.py) of D5, D6 and the tuned detectors.
  A3  : adaptive attacker that warms up its sources before each attack so that history-based
        filtering treats them as known.
  L1x : inference cost of D1-D6 on this machine (seed 0).

Simulation only: nothing is sent on any network; everything is held in memory.
Usage: python ddos_lab_ext.py --seeds 20 --workers 6 --outdir results
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import argparse, copy, json, pickle, platform, time, tracemalloc, warnings
from collections import defaultdict
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy, sklearn, torch, torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import ddos_lab as L

warnings.filterwarnings("ignore", category=ConvergenceWarning)
torch.set_num_threads(1)

QS = [0.95, 0.975, 0.99, 0.995, 0.999]          # quantile thresholds (D1, D2, D4)
PS = [0.3, 0.4, 0.5, 0.6, 0.7]                  # probability thresholds (D3, D5, D6)
VAL_FRAC = 0.2
GRIDS = {
    "D1": [dict()],
    "D2": [dict(n_estimators=n, max_samples=m) for n in (200, 100, 400) for m in ("auto", 1024, 1.0)],
    "D3": [dict(min_samples_leaf=l, max_features=f) for l in (2, 1, 5, 10) for f in ("sqrt", None)],
    "D4": [dict(hidden=h, max_iter=i) for h in ((16, 4, 16), (16, 8, 16), (32, 8, 32), (64, 16, 64))
           for i in (400, 1000)],
    "D5": [dict(k=k, h=h) for k in (10, 5, 20) for h in (32, 16)],
    "D6": [dict(k=k, h=h) for k in (10, 5, 20) for h in (32, 16)],
}
DEFAULT_THR = {"D1": 0.99, "D2": 0.99, "D3": 0.5, "D4": 0.99, "D5": 0.5, "D6": 0.5}
THR_GRID = {"D1": QS, "D2": QS, "D3": PS, "D4": QS, "D5": PS, "D6": PS}


# ----------------------------------------------------------------------------- detectors
class Quantile:
    """unsupervised detector: threshold = q-quantile of scores of normal training windows."""
    def set_thr(self, q):
        self.thr = q; self.tau = float(np.quantile(self.ref, q)); return self


class RZ(Quantile):
    name = "D1"
    def __init__(self, seed, **kw): pass
    def fit(self, X, y):
        self.idx = [L.FEATS.index(f) for f in L.D1_FEATS]
        Xn = X[y == 0][:, self.idx]
        self.m = np.median(Xn, 0)
        self.s = 1.4826 * np.median(np.abs(Xn - self.m), 0) + 1e-9
        self.ref = self.score(X[y == 0]); return self
    def score(self, X, ctx=None):
        return np.abs((X[:, self.idx] - self.m) / self.s).max(1)


class IF(Quantile):
    name = "D2"
    def __init__(self, seed, n_estimators=200, max_samples="auto"):
        self.seed, self.n, self.ms = seed, n_estimators, max_samples
    def fit(self, X, y):
        self.m = IsolationForest(n_estimators=self.n, max_samples=self.ms, random_state=self.seed).fit(X[y == 0])
        self.ref = self.score(X[y == 0]); return self
    def score(self, X, ctx=None): return -self.m.score_samples(X)


class AE(Quantile):
    name = "D4"
    def __init__(self, seed, hidden=(16, 4, 16), max_iter=400):
        self.seed, self.hidden, self.it = seed, hidden, max_iter
    def fit(self, X, y):
        Xn = X[y == 0]
        self.sc = StandardScaler().fit(Xn); Z = self.sc.transform(Xn)
        self.m = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", max_iter=self.it,
                              learning_rate_init=3e-3, random_state=self.seed).fit(Z, Z)
        self.ref = self.score(Xn); return self
    def score(self, X, ctx=None):
        Z = self.sc.transform(X); return ((self.m.predict(Z) - Z) ** 2).mean(1)


class RF:
    name = "D3"
    def __init__(self, seed, min_samples_leaf=2, max_features="sqrt"):
        self.seed, self.leaf, self.mf = seed, min_samples_leaf, max_features
    def fit(self, X, y):
        self.m = RandomForestClassifier(n_estimators=200, min_samples_leaf=self.leaf, max_features=self.mf,
                                        class_weight="balanced_subsample", random_state=self.seed,
                                        n_jobs=1).fit(X, y)
        return self
    def set_thr(self, p): self.thr = p; self.tau = p; return self
    def score(self, X, ctx=None):
        pr = self.m.predict_proba(X); return pr[:, 1] if pr.shape[1] > 1 else np.zeros(len(X))


class LSTMNet(nn.Module):
    def __init__(self, h):
        super().__init__(); self.rnn = nn.LSTM(len(L.FEATS), h, batch_first=True); self.out = nn.Linear(h, 1)
    def forward(self, x):
        o, _ = self.rnn(x); return self.out(o[:, -1]).squeeze(-1)


class CNNNet(nn.Module):
    """two valid 1D convolutions (kernel 3) over time, flattened, dense output."""
    def __init__(self, h, k):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(len(L.FEATS), h, 3), nn.ReLU(), nn.Conv1d(h, h, 3), nn.ReLU())
        self.out = nn.Linear(h * (k - 4), 1)
    def forward(self, x):
        return self.out(self.c(x.transpose(1, 2)).flatten(1)).squeeze(-1)


class Seq:
    """D5 (LSTM) / D6 (1D-CNN): score of window t from windows t-k+1..t; supervised like D3.
    ctx = windows that precede X in time (e.g. the end of the training period for the test period)."""
    def __init__(self, seed, arch="lstm", k=10, h=32, epochs=30, batch=64, lr=1e-3):
        self.seed, self.arch, self.k, self.h, self.ep, self.bs, self.lr = seed, arch, k, h, epochs, batch, lr
        self.name = "D5" if arch == "lstm" else "D6"
    def _seq(self, X, ctx):
        Z = X if ctx is None or len(ctx) == 0 else np.vstack([ctx[-(self.k - 1):], X])
        Z = self.sc.transform(Z)
        pad = self.k - 1 - (len(Z) - len(X))
        if pad > 0:
            Z = np.vstack([np.repeat(Z[:1], pad, 0), Z])
        S = sliding_window_view(Z, self.k, axis=0).transpose(0, 2, 1)
        return torch.tensor(np.ascontiguousarray(S), dtype=torch.float32)
    def fit(self, X, y, ctx=None):
        self.sc = StandardScaler().fit(X)
        S = self._seq(X, ctx); t = torch.tensor(y, dtype=torch.float32)
        torch.manual_seed(self.seed)
        self.net = LSTMNet(self.h) if self.arch == "lstm" else CNNNet(self.h, self.k)
        pos = float(y.sum()); neg = float(len(y) - pos)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1.0)))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(self.ep):
            perm = torch.randperm(len(S), generator=gen)
            for i in range(0, len(S), self.bs):
                b = perm[i:i + self.bs]
                opt.zero_grad(); lossf(self.net(S[b]), t[b]).backward(); opt.step()
        self.net.eval(); return self
    def set_thr(self, p): self.thr = p; self.tau = p; return self
    def score(self, X, ctx=None):
        with torch.no_grad():
            return torch.sigmoid(self.net(self._seq(X, ctx))).numpy()
    def n_params(self): return sum(p.numel() for p in self.net.parameters())


def build(det, seed, params):
    if det == "D1": return RZ(seed)
    if det == "D2": return IF(seed, **params)
    if det == "D3": return RF(seed, **params)
    if det == "D4": return AE(seed, **params)
    return Seq(seed, "lstm" if det == "D5" else "cnn", **params)


def fit(d, X, y, ctx=None):
    return d.fit(X, y, ctx) if isinstance(d, Seq) else d.fit(X, y)


def thr_value(d, thr):
    return float(np.quantile(d.ref, thr)) if isinstance(d, Quantile) else thr


# ----------------------------------------------------------------------------- metrics
def metrics(sc, tau, y, typ, eps, t0):
    a = (sc > tau).astype(int)
    P, R, F, FPR = L.prf(y, a)
    try: auc = roc_auc_score(y, sc)
    except ValueError: auc = np.nan
    row = dict(precision=P, recall=R, f1=F, fpr=FPR, auc=auc)
    for k in ["syn", "udp", "http", "pulse"]:
        m = (typ == k) & (y == 1)
        row["rec_" + k] = a[m].mean() if m.any() else np.nan
    mf = typ == "flash"
    row["fpr_flash"] = a[mf].mean() if mf.any() else np.nan
    row["ep_detected"], row["delay_median"], row["delay_mean"] = L.ep_stats(a, y, eps, t0)
    return row, a


def val_cut(tr_eps):
    """validation split = last VAL_FRAC of the training period, moved back so no episode crosses it."""
    v = int(L.N_TRAIN * (1 - VAL_FRAC))
    for (s, Ln, _, _) in tr_eps:
        a, b = s - L.WARM, s - L.WARM + Ln
        if a < v < b:
            v = a
    return v


# ----------------------------------------------------------------------------- data
class AdaptiveGen(L.Gen):
    """same generator; a SYN flood whose episode state holds a 'pool' spoofs only addresses of that pool.
    The mapping reuses the original random draw, so the generator's random stream is unchanged."""
    def attack(self, kind, t, t_e, inten, st):
        a = L.Gen.attack(self, kind, t, t_e, inten, st)
        if a is not None and kind == "syn" and "pool" in st:
            a = (st["pool"][a[0] % len(st["pool"])],) + tuple(a[1:])
        return a


def base_state(seed):
    """identical to ddos_lab.one_seed up to the generation of the test period."""
    rng = np.random.default_rng(1000 + seed)
    g = AdaptiveGen(rng)
    L.run_period(g, 0, L.WARM, [])
    tr_eps = L.make_schedule(rng, L.WARM, L.WARM + L.N_TRAIN, ["syn", "udp", "http", "flash"])
    lc = []
    Xtr, ytr, ttr, _ = L.run_period(g, L.WARM, L.N_TRAIN, tr_eps, legit_counts=lc)
    Lcap = float(np.ceil(np.quantile(np.concatenate(lc), 0.999)))
    te0 = L.WARM + L.N_TRAIN
    te_eps = L.make_schedule(rng, te0, te0 + L.N_TEST, ["syn", "udp", "http", "pulse", "flash"])
    return g, tr_eps, Xtr, ytr, ttr, Lcap, te0, te_eps


def attacker_sources(kind, st):
    if kind == "syn": return st["pool"]
    if kind == "udp": return st["refl"]
    return st["hosts"]


def run_test(g, t0, n_win, eps, seed, pool=0, rho=0.0, ww=90, reps=1):
    """test period as ddos_lab.run_period(keep_packets=True), optionally with an adaptive attacker:
    pool>0 : SYN floods spoof only `pool` addresses drawn per episode;
    rho>0  : before each attack episode a fraction rho of the attacker's sources sends `reps` benign-looking
             packets each, at random windows of the ww windows that precede the episode (warm-up).
    Packet classes: 0 legitimate, 1 attack, 2 warm-up. Extra randomness uses its own stream, so pool=0,
    rho=0 reproduces ddos_lab.run_period exactly."""
    rw = np.random.default_rng([9000 + seed, pool, int(rho * 1000), ww, reps])
    ev, plan = {}, defaultdict(list)
    for (s, Ln, kind, inten) in eps:
        st = g.episode_state(kind)                        # same draws as ddos_lab.run_period
        if kind == "syn" and pool:
            st["pool"] = rw.integers(0, L.ID_SPACE, pool)
        for t in range(s, s + Ln):
            ev[t] = (kind, s, inten, st)
        if rho > 0 and kind != "flash" and (kind != "syn" or pool):
            S = np.unique(attacker_sources(kind, st))
            m = int(round(rho * len(S)))
            W = rw.choice(S, m, replace=False)
            for _ in range(reps):
                for w, tt in zip(W, rw.integers(max(s - ww, t0), s, m)):
                    plan[int(tt)].append(w)
    X, y, typ, pks, wu = [], [], [], [], []
    for t in range(t0, t0 + n_win):
        e = ev.get(t)
        flash_pool, mult = None, 1.0
        if e is not None and e[0] == "flash":
            flash_pool, mult = e[3]["pool"], e[3]["mult"]
        s, p, z, sy, ud = g.legit(t, mult, flash_pool)
        cls = np.zeros(len(s), np.int8)
        label, ty = 0, "normal"
        if e is not None:
            ty = e[0]
            if e[0] != "flash":
                a = g.attack(e[0], t, e[1], e[2], e[3])
                if a is not None:
                    s = np.concatenate([s, a[0]]); p = np.concatenate([p, a[1]]); z = np.concatenate([z, a[2]])
                    sy = np.concatenate([sy, a[3]]); ud = np.concatenate([ud, a[4]])
                    cls = np.concatenate([cls, np.ones(len(a[0]), np.int8)]); label = 1
        if t in plan:
            ws = np.array(plan[t], dtype=s.dtype); nw = len(ws)
            wp = rw.choice(L.PORTS, nw, p=L.PORT_P)
            s = np.concatenate([s, ws]); p = np.concatenate([p, wp])
            z = np.concatenate([z, rw.integers(60, 120, nw)]); sy = np.concatenate([sy, rw.random(nw) < 0.06])
            ud = np.concatenate([ud, wp == 53]); cls = np.concatenate([cls, np.full(nw, 2, np.int8)])
        X.append(L.featurize(g, t, (s, p, z, sy, ud)))
        y.append(label); typ.append(ty); wu.append(t in plan)
        pks.append((s.astype(np.int32), cls))
    return np.array(X), np.array(y), np.array(typ), pks, np.array(wu)


# ----------------------------------------------------------------------------- closed loop with 3 classes
def apply_policy3(policy, src, cls, last, tref, Lcap, rng):
    """expected packets passed per class (legit, attack, warm-up) under an ACTIVE policy; same rules as
    ddos_lab.apply_policy. Also returns the attack packets that came from known sources."""
    us, inv = np.unique(src, return_inverse=True)
    c = np.bincount(inv, minlength=len(us)).astype(float)
    per = np.stack([np.bincount(inv, weights=(cls == k).astype(float), minlength=len(us)) for k in range(3)])
    if policy == "global_cap":
        f = min(1.0, L.CAP_C / len(src)); return per.sum(1) * f, np.nan
    if policy == "per_source":
        f = np.minimum(c, Lcap) / c; return (per * f).sum(1), np.nan
    kn = (tref - last[us]) <= L.HIST_WIN
    f = np.minimum(c, Lcap) / c if policy == "history+per_source" else np.ones_like(c)
    passed = (per[:, kn] * f[kn]).sum(1)
    unk = np.rint(per[:, ~kn].sum(1)).astype(np.int64)
    k = int(min(L.BUDGET_B, unk.sum()))
    if k > 0:
        passed = passed + rng.multivariate_hypergeometric(unk, k)
    return passed, float(per[1, kn].sum())


def closed_loop3(seed, tag, alarms_by_det, y, typ, pks, wu, test_eps, t0, Lcap, policies, oracle_delay=3):
    """as ddos_lab.closed_loop, with warm-up packets kept out of the legitimate and attack totals.
    Policy 'history-2' is history-based filtering in which a source is known only if it was seen in at
    least two different clean windows within the last HIST_WIN windows."""
    n = len(pks)
    orc = np.zeros(n, bool)
    for (s, Ln, kind, _) in test_eps:
        if kind != "flash":
            orc[max(s - t0 + oracle_delay, 0): s - t0 + Ln] = True
    ep_att = [(s - t0, Ln) for (s, Ln, kind, _) in test_eps if kind != "flash"]
    out = []
    for pi, pol in enumerate(policies):
        for ci, name in enumerate(["oracle_d3"] + list(alarms_by_det)):
            rng = np.random.default_rng([6000 + seed, pi, ci])
            clean = np.full(L.ID_SPACE, -10**6, dtype=np.int32)
            two = pol == "history-2"
            clean2 = np.full(L.ID_SPACE, -10**6, dtype=np.int32) if two else None
            def mark(src, t):
                if two:
                    u = np.unique(src); u = u[clean[u] != t]
                    clean2[u] = clean[u]; clean[u] = t
                else:
                    clean[src] = t
            active, on, off = False, 0, 0
            off_c = np.zeros(3); pas_c = np.zeros(3)
            A_t = defaultdict(float); P_t = defaultdict(float)
            act = np.zeros(n, bool); kn_att = att_act = 0.0
            for i in range(n):
                src, cls = pks[i]; t = t0 + i
                if name == "oracle_d3":
                    active = bool(orc[i])
                act[i] = active
                cnt = np.bincount(cls, minlength=3).astype(float)
                if active:
                    pas, ka = apply_policy3("history" if two else pol, src, cls, clean2 if two else clean,
                                            t, Lcap, rng)
                    if cnt[1] > 0 and not np.isnan(ka):
                        kn_att += ka; att_act += cnt[1]
                else:
                    pas = cnt
                off_c += cnt; pas_c += pas
                if cnt[1] > 0:
                    A_t[typ[i]] += cnt[1]; P_t[typ[i]] += pas[1]
                if name == "oracle_d3":
                    if y[i] == 0: mark(src, t)
                else:
                    a = int(alarms_by_det[name][i])
                    if a == 0: mark(src, t)
                    if a: on += 1; off = 0
                    else: off += 1; on = 0
                    if not active and on >= 2: active = True
                    elif active and off >= 10: active = False
            nm = sum(1 for (s, Ln) in ep_att if act[s:s + Ln].any())
            row = dict(seed=seed, cond=tag, policy=pol, cfg=name,
                       attack_pass=pas_c[1] / off_c[1] if off_c[1] else np.nan,
                       legit_loss_total=1 - pas_c[0] / off_c[0],
                       false_active_frac=float(act[y == 0].mean()),
                       ep_mitigated=nm / len(ep_att) if ep_att else np.nan,
                       known_attack_frac=kn_att / att_act if att_act else np.nan,
                       warmup_active_frac=float(act[wu].mean()) if wu.any() else np.nan)
            for k in ["syn", "udp", "http", "pulse"]:
                row["attack_pass_" + k] = P_t[k] / A_t[k] if A_t[k] else np.nan
            out.append(row)
    return out


# ----------------------------------------------------------------------------- one seed
def tune(det, seed, Xtr, ytr, tr_eps):
    """grid search on the validation split; returns (params, thr, val_f1)."""
    v = val_cut(tr_eps)
    Xa, ya, Xv, yv = Xtr[:v], ytr[:v], Xtr[v:], ytr[v:]
    best = None
    thrs = sorted(THR_GRID[det], key=lambda q: abs(q - DEFAULT_THR[det]))   # ties keep the default
    for params in GRIDS[det]:                                                # default params first
        d = fit(build(det, seed, params), Xa, ya)
        sv = d.score(Xv, Xa)
        for thr in thrs:
            f1 = L.prf(yv, (sv > thr_value(d, thr)).astype(int))[2]
            if best is None or f1 > best[2] + 1e-12:
                best = (params, thr, f1)
    return best


def one_seed(seed, quick=False, conds=None):
    t_start = time.time()
    g, tr_eps, Xtr, ytr, ttr, Lcap, te0, te_eps = base_state(seed)
    g_a3 = copy.deepcopy(g)
    Xte, yte, tte, pks, wu = run_test(g, te0, L.N_TEST, te_eps, seed)
    tun_rows, sens_rows, alarms_cl = [], [], {}
    dets_default = {}
    for det in ["D1", "D2", "D3", "D4", "D5", "D6"]:
        p0 = GRIDS[det][0]
        d = fit(build(det, seed, p0), Xtr, ytr).set_thr(DEFAULT_THR[det])
        sc = d.score(Xte, Xtr)
        row, a = metrics(sc, d.tau, yte, tte, te_eps, te0)
        tun_rows.append(dict(seed=seed, det=det, variant="default", params=str(p0), thr=DEFAULT_THR[det],
                             val_f1=np.nan, **row))
        dets_default[det] = d; alarms_cl[det] = a
        for thr in THR_GRID[det]:                          # threshold sensitivity on the test period
            r, _ = metrics(sc, thr_value(d, thr), yte, tte, te_eps, te0)
            sens_rows.append(dict(seed=seed, det=det, thr=thr, **r))
    for det in ["D1", "D2", "D3", "D4", "D5", "D6"]:
        if quick and det in ("D2", "D4"):
            continue
        params, thr, vf1 = tune(det, seed, Xtr, ytr, tr_eps)
        d = fit(build(det, seed, params), Xtr, ytr).set_thr(thr)
        row, a = metrics(d.score(Xte, Xtr), d.tau, yte, tte, te_eps, te0)
        tun_rows.append(dict(seed=seed, det=det, variant="tuned", params=str(params), thr=thr, val_f1=vf1, **row))
        alarms_cl[det + "t"] = a
    # closed loop; D1-D4 keep the configuration indices of ddos_lab.closed_loop (identical results to E3)
    cl_rows = L.closed_loop(seed, alarms_cl, yte, tte, [(s, c == 1) for s, c in pks], te_eps, te0, Lcap)
    # A3 adaptive attacker
    a3_rows, a3_det = [], []
    det4 = {k: dets_default[k] for k in ["D1", "D2", "D3", "D4"]}
    for tag, pool, rho, ww, reps in (conds or A3_CONDS):
        gc = copy.deepcopy(g_a3)
        X3, y3, t3, p3, wu3 = run_test(gc, te0, L.N_TEST, te_eps, seed, pool, rho, ww, reps)
        al = {}
        for k, d in det4.items():
            r, a = metrics(d.score(X3, Xtr), d.tau, y3, t3, te_eps, te0)
            r["warmup_alarm_frac"] = float(a[wu3].mean()) if wu3.any() else np.nan
            a3_det.append(dict(seed=seed, cond=tag, det=k, **r)); al[k] = a
        a3_rows += closed_loop3(seed, tag, al, y3, t3, p3, wu3, te_eps, te0, Lcap,
                                ["history", "history+per_source", "history-2"])
    print(f"seed {seed} done in {time.time() - t_start:.0f}s", flush=True)
    return tun_rows, sens_rows, cl_rows, a3_rows, a3_det


A3_CONDS = [("baseline", 0, 0.0, 90, 1),            # original attacker
            ("pool, no warm-up", 5000, 0.0, 90, 1),
            ("warm-up 25%", 5000, 0.25, 90, 1),
            ("warm-up 50%", 5000, 0.5, 90, 1),
            ("warm-up 100%", 5000, 1.0, 90, 1),
            ("warm-up 100%, slow", 5000, 1.0, 270, 1),
            ("warm-up 100%, 2 packets", 5000, 1.0, 90, 2)]


def latency(seed=0, n=300):
    g, tr_eps, Xtr, ytr, ttr, Lcap, te0, te_eps = base_state(seed)
    Xte = run_test(g, te0, L.N_TEST, te_eps, seed)[0]
    out = []
    for det in ["D1", "D2", "D3", "D4", "D5", "D6"]:
        d = fit(build(det, seed, GRIDS[det][0]), Xtr, ytr).set_thr(DEFAULT_THR[det])
        seq = isinstance(d, Seq)
        def one(i):  # score window i of the test period, with its context
            return d.score(Xte[i:i + 1], Xte[max(0, i - 20):i] if i else Xtr[-20:]) if seq else d.score(Xte[i:i + 1])
        for i in range(10): one(i)
        ts = []
        for i in range(n):
            t0 = time.perf_counter(); one(i); ts.append((time.perf_counter() - t0) * 1e3)
        tracemalloc.start(); one(0); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        t0 = time.perf_counter(); d.score(Xte[:2000], Xtr) if seq else d.score(Xte[:2000])
        bt = (time.perf_counter() - t0) / 2000 * 1e3
        dd = copy.copy(d); dd.__dict__.pop("ref", None)      # reference scores are not part of the model
        out.append(dict(det=det, lat_median_ms=float(np.median(ts)), lat_p95_ms=float(np.percentile(ts, 95)),
                        batch_ms_per_window=bt, peak_alloc_kb=peak / 1024, model_kb=len(pickle.dumps(dd)) / 1024,
                        n_params=d.n_params() if seq else None))
    return out


def _job(args):
    return one_seed(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--quick", action="store_true", help="smoke test: skip the D2/D4 grids")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time()
    jobs = [(s, a.quick) for s in range(a.start, a.seeds)]
    if a.workers > 1:
        with Pool(a.workers) as p:
            res = p.map(_job, jobs, chunksize=1)
    else:
        res = [_job(j) for j in jobs]
    names = ["tuning_per_seed", "threshold_sensitivity", "closed_loop_ext_per_seed",
             "a3_adaptive_per_seed", "a3_detection_per_seed"]
    for i, name in enumerate(names):
        pd.DataFrame([r for rr in res for r in rr[i]]).to_csv(f"{a.outdir}/{name}.csv", index=False)
    wall = time.time() - t0
    lat = latency() if a.start == 0 else None
    if lat:
        json.dump(lat, open(f"{a.outdir}/latency_ext.json", "w"), indent=1)
    json.dump(dict(seconds_wall=wall, workers=a.workers, seeds=[a.start, a.seeds], python=platform.python_version(),
                   numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
                   torch=torch.__version__, cpu=platform.processor()),
              open(f"{a.outdir}/ext_run_meta.json", "w"), indent=1)
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
