"""v4 statistics: paired Wilcoxon tests of the main text, Holm correction over the whole family,
matched-pairs rank-biserial effect size, and percentile bootstrap 95% CIs of the mean paired difference."""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata

R = sys.argv[1]
OUT = sys.argv[2]
rng = np.random.default_rng(0)
B = 10000

det = pd.read_csv(f"{R}/detection_per_seed.csv")
cl = pd.read_csv(f"{R}/closed_loop_per_seed.csv")
a2 = pd.read_csv(f"{R}/a2_class_coverage.csv")
a3 = pd.read_csv(f"{R}/a3_adaptive_per_seed.csv")


def col(df, metric, **flt):
    g = df
    for k, v in flt.items():
        g = g[g[k] == v]
    return g.set_index("seed")[metric].sort_index()


def boot_ci(x):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def rbc(d):
    d = d[d != 0]
    rk = rankdata(np.abs(d))
    wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    return float((wp - wm) / (wp + wm))


tests = []


def T(group, comp, metric, a, b):
    d = (a - b).dropna()
    d = d.values
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    lo, hi = boot_ci(d)
    tests.append(dict(group=group, comp=comp, metric=metric, n=len(d), mean=float(d.mean()), lo=lo, hi=hi,
                      r=rbc(d), p=p))


# ---- E1 (Table VII)
D = lambda k, m: col(det, m, det=k)
for x, y in [("D3", "D1"), ("D3", "D2"), ("D1", "D2"), ("D4", "D1"), ("D4", "D2"), ("D4", "D3")]:
    T("E1", f"{x} vs {y}", "F1", D(x, "f1"), D(y, "f1"))
for x, y in [("D3", "D1"), ("D4", "D3")]:
    T("E1", f"{x} vs {y}", "Recall", D(x, "recall"), D(y, "recall"))
for x, y in [("D3", "D1"), ("D3", "D2"), ("D4", "D1"), ("D4", "D3")]:
    T("E1", f"{x} vs {y}", "FPR on flash", D(x, "fpr_flash"), D(y, "fpr_flash"))
# ---- E3
C = lambda pol, cfg, m: col(cl, m, policy=pol, cfg=cfg)
h = "history"
T("E3", "D1 vs oracle (history)", "Total legit_loss", C(h, "D1", "legit_loss_total"), C(h, "oracle_d3", "legit_loss_total"))
T("E3", "D3 vs oracle (history)", "attack_pass", C(h, "D3", "attack_pass"), C(h, "oracle_d3", "attack_pass"))
T("E3", "D4 vs oracle (history)", "attack_pass", C(h, "D4", "attack_pass"), C(h, "oracle_d3", "attack_pass"))
T("E3", "D4 vs D3 (history)", "attack_pass", C(h, "D4", "attack_pass"), C(h, "D3", "attack_pass"))
T("E3", "D4 vs D3 (history)", "Total legit_loss", C(h, "D4", "legit_loss_total"), C(h, "D3", "legit_loss_total"))
T("E3", "D4 vs D1 (history)", "attack_pass", C(h, "D4", "attack_pass"), C(h, "D1", "attack_pass"))
T("E3", "D4 vs D1 (history)", "Total legit_loss", C(h, "D4", "legit_loss_total"), C(h, "D1", "legit_loss_total"))
T("E3", "D3 vs oracle (global_cap)", "Total legit_loss", C("global_cap", "D3", "legit_loss_total"),
  C("global_cap", "oracle_d3", "legit_loss_total"))
# ---- A2
for k in ["D1", "D2", "D3", "D4"]:
    w = col(a2, "fpr_flash", det=k, variant="with flash in training")
    wo = col(a2, "fpr_flash", det=k, variant="flash removed from training")
    T("A2", f"{k}: flash removed vs kept", "FPR on flash", wo, w)
# ---- A3
A = lambda cond, pol, cfg, m: col(a3, m, cond=cond, policy=pol, cfg=cfg)
for c in ["warm-up 25%", "warm-up 50%", "warm-up 100%"]:
    T("A3", f"oracle: {c} vs none", "attack_pass", A(c, h, "oracle_d3", "attack_pass"), A("baseline", h, "oracle_d3", "attack_pass"))
for cfg in ["oracle_d3", "D4"]:
    T("A3", f"{cfg}: history-2 vs history (no warm-up)", "Total legit_loss",
      A("baseline", "history-2", cfg, "legit_loss_total"), A("baseline", h, cfg, "legit_loss_total"))

# ---- Holm over the whole family
m = len(tests)
order = sorted(range(m), key=lambda i: tests[i]["p"])
adj, run = [0.0] * m, 0.0
for k, i in enumerate(order):
    run = max(run, (m - k) * tests[i]["p"])
    adj[i] = min(1.0, run)
for t, a in zip(tests, adj):
    t["p_holm"] = a

# ---- bootstrap CIs of key means
cis = {}
for k in ["D1", "D2", "D3", "D4"]:
    cis[f"E1 {k} F1"] = (float(D(k, "f1").mean()), *boot_ci(D(k, "f1")))
    cis[f"E1 {k} fpr_flash"] = (float(D(k, "fpr_flash").dropna().mean()), *boot_ci(D(k, "fpr_flash").dropna()))
for k in ["oracle_d3", "D1", "D2", "D3", "D4"]:
    for mtr in ["attack_pass", "legit_loss_total"]:
        s = C(h, k, mtr)
        cis[f"E3 {k} {mtr}"] = (float(s.mean()), *boot_ci(s))

json.dump(dict(tests=tests, cis=cis), open(OUT, "w"), indent=1)
pd.set_option("display.width", 220)
df = pd.DataFrame(tests)
print(df[["group", "comp", "metric", "n", "mean", "lo", "hi", "r", "p", "p_holm"]].round(4).to_string())
print(f"family size {m}; significant raw<0.05: {(df.p < 0.05).sum()}, Holm<0.05: {(df.p_holm < 0.05).sum()}")
for k, v in cis.items():
    print(k, [round(x, 4) for x in v])
