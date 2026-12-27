#!/usr/bin/env python3
"""Summarise the outputs of ddos_lab_ext.py (results/*.csv) into results/ext_summary.json and print tables.
Run with the Python that has pandas and scipy:  python tools/summarize_ext.py [results]"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = sys.argv[1] if len(sys.argv) > 1 else "results"
out = {}


def ms(s):
    s = pd.Series(s).dropna()
    return [float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else 0.0, int(len(s))]


def wx(a, b):
    d = (pd.Series(a).reset_index(drop=True) - pd.Series(b).reset_index(drop=True)).dropna()
    if len(d) == 0 or (d == 0).all():
        return [float(d.mean()) if len(d) else 0.0, 1.0, int(len(d))]
    return [float(d.mean()), float(wilcoxon(d).pvalue), int(len(d))]


# ------------------------------------------------------------------ T1, D5, D6
t = pd.read_csv(f"{R}/tuning_per_seed.csv").sort_values(["det", "variant", "seed"])
M = ["precision", "recall", "f1", "fpr", "fpr_flash", "rec_syn", "rec_udp", "rec_http", "rec_pulse",
     "ep_detected", "auc"]
out["tuning"] = {f"{d}|{v}": {m: ms(g[m]) for m in M} for (d, v), g in t.groupby(["det", "variant"])}
out["tuning_tests"] = {}
for d in t.det.unique():
    a = t[(t.det == d) & (t.variant == "tuned")].set_index("seed")
    b = t[(t.det == d) & (t.variant == "default")].set_index("seed")
    out["tuning_tests"][d] = {m: wx(a[m], b[m]) for m in ["f1", "fpr_flash", "rec_pulse", "recall", "precision"]}
    out.setdefault("chosen", {})[d] = {
        "params": a["params"].value_counts().to_dict(), "thr": {str(k): int(v) for k, v in a["thr"].value_counts().items()},
        "val_f1": ms(a["val_f1"]), "default_kept": int(((a["params"] == b["params"]) & (a["thr"] == b["thr"])).sum())}
dflt = t[t.variant == "default"].pivot(index="seed", columns="det")
out["temporal_tests"] = {}
for x in ["D5", "D6"]:
    for y in ["D1", "D3", "D4"]:
        out["temporal_tests"][f"{x}-{y}"] = {m: wx(dflt[m][x], dflt[m][y]) for m in ["f1", "fpr_flash", "rec_pulse", "recall", "precision"]}
out["temporal_tests"]["D5-D6"] = {m: wx(dflt[m]["D5"], dflt[m]["D6"]) for m in ["f1", "fpr_flash", "rec_pulse"]}

s = pd.read_csv(f"{R}/threshold_sensitivity.csv")
out["sensitivity"] = {f"{d}|{thr}": {m: ms(g[m]) for m in ["f1", "recall", "precision", "fpr_flash", "rec_pulse", "ep_detected"]}
                      for (d, thr), g in s.groupby(["det", "thr"])}

# ------------------------------------------------------------------ E3x closed loop
c = pd.read_csv(f"{R}/closed_loop_ext_per_seed.csv")
CM = ["attack_pass", "legit_loss_total", "legit_loss_flash", "legit_loss_normal", "false_active_frac",
      "ep_mitigated", "e2e_delay_median"]
out["closed_loop"] = {f"{p}|{k}": {m: ms(g[m]) for m in CM} for (p, k), g in c.groupby(["policy", "cfg"])}
out["closed_loop_tests"] = {}
for p in c.policy.unique():
    cp = c[c.policy == p].pivot(index="seed", columns="cfg")
    for x, y in [("D5", "D3"), ("D5", "D4"), ("D6", "D3"), ("D6", "D4"), ("D5", "oracle_d3"), ("D6", "oracle_d3")] + \
                [(k + "t", k) for k in ["D1", "D2", "D3", "D4", "D5", "D6"]]:
        out["closed_loop_tests"][f"{p}|{x}-{y}"] = {m: wx(cp[m][x], cp[m][y]) for m in ["attack_pass", "legit_loss_total"]}

# ------------------------------------------------------------------ A3 adaptive attacker
a = pd.read_csv(f"{R}/a3_adaptive_per_seed.csv")
AM = ["attack_pass", "attack_pass_syn", "attack_pass_udp", "attack_pass_http", "attack_pass_pulse",
      "legit_loss_total", "false_active_frac", "ep_mitigated", "known_attack_frac", "warmup_active_frac"]
out["a3"] = {f"{cd}|{p}|{k}": {m: ms(g[m]) for m in AM} for (cd, p, k), g in a.groupby(["cond", "policy", "cfg"])}
out["a3_tests"] = {}
for p in a.policy.unique():
    for k in a.cfg.unique():
        base = a[(a.cond == "baseline") & (a.policy == p) & (a.cfg == k)].set_index("seed")
        for cd in a.cond.unique():
            if cd == "baseline":
                continue
            x = a[(a.cond == cd) & (a.policy == p) & (a.cfg == k)].set_index("seed")
            out["a3_tests"][f"{cd}|{p}|{k}"] = {m: wx(x[m], base[m]) for m in ["attack_pass", "legit_loss_total"]}
    # history-2 against history in the same condition
for cd in a.cond.unique():
    for k in a.cfg.unique():
        h1 = a[(a.cond == cd) & (a.policy == "history") & (a.cfg == k)].set_index("seed")
        h2 = a[(a.cond == cd) & (a.policy == "history-2") & (a.cfg == k)].set_index("seed")
        out["a3_tests"][f"{cd}|h2-h1|{k}"] = {m: wx(h2[m], h1[m]) for m in ["attack_pass", "legit_loss_total"]}
ad = pd.read_csv(f"{R}/a3_detection_per_seed.csv")
out["a3_det"] = {f"{cd}|{k}": {m: ms(g[m]) for m in ["f1", "recall", "precision", "rec_syn", "rec_udp", "rec_http",
                                                      "rec_pulse", "fpr", "fpr_flash", "warmup_alarm_frac", "ep_detected"]}
                 for (cd, k), g in ad.groupby(["cond", "det"])}

out["latency"] = json.load(open(f"{R}/latency_ext.json"))
out["meta"] = json.load(open(f"{R}/ext_run_meta.json"))
json.dump(out, open(f"{R}/ext_summary.json", "w"), indent=1)


def f(v, n=3):
    return f"{v[0]:.{n}f}±{v[1]:.{n}f}"


pd.set_option("display.width", 250)
print("== T1 / D5 / D6 (mean±std over seeds)")
rows = []
for k, v in out["tuning"].items():
    rows.append(dict(cfg=k, **{m: f(v[m]) for m in ["f1", "precision", "recall", "fpr_flash", "rec_http", "rec_pulse", "ep_detected"]}))
print(pd.DataFrame(rows).to_string(index=False))
print("tests tuned-default:", json.dumps({d: {m: [round(x, 4) for x in v] for m, v in r.items()} for d, r in out["tuning_tests"].items()}))
print("chosen:", json.dumps(out["chosen"], indent=0)[:3000])
print("temporal tests:", json.dumps({k: {m: [round(x, 4) for x in v] for m, v in r.items()} for k, r in out["temporal_tests"].items()}))
print("== threshold sensitivity (F1 mean / fpr_flash mean)")
for d in ["D1", "D2", "D3", "D4", "D5", "D6"]:
    print(d, " ".join(f"{k.split('|')[1]}:{v['f1'][0]:.3f}/{v['fpr_flash'][0]:.3f}/{v['recall'][0]:.3f}"
                      for k, v in out["sensitivity"].items() if k.startswith(d + "|")))
print("== closed loop (attack_pass / legit_loss_total / flash / FAF / ep_mitigated / delay)")
for p in ["history", "history+per_source", "per_source", "global_cap"]:
    for k, v in out["closed_loop"].items():
        if k.startswith(p + "|"):
            print(f"{k:28s} {f(v['attack_pass'])} {f(v['legit_loss_total'],4)} {f(v['legit_loss_flash'])} "
                  f"{f(v['false_active_frac'])} {f(v['ep_mitigated'])} {v['e2e_delay_median'][0]:.2f}")
print("closed-loop tests:", json.dumps({k: {m: [round(x, 4) for x in vv] for m, vv in r.items()} for k, r in out["closed_loop_tests"].items() if k.startswith("history|")}))
print("== A3 (attack_pass / legit_loss / known_attack_frac / warmup_active_frac)")
for k, v in out["a3"].items():
    print(f"{k:50s} {f(v['attack_pass'])} {f(v['legit_loss_total'],4)} {f(v['known_attack_frac'])} {f(v['warmup_active_frac'])}"
          f"  syn {v['attack_pass_syn'][0]:.3f} udp {v['attack_pass_udp'][0]:.3f} http {v['attack_pass_http'][0]:.3f} pulse {v['attack_pass_pulse'][0]:.3f}")
print("== A3 detection (f1 / rec_syn / warmup_alarm_frac / fpr)")
for k, v in out["a3_det"].items():
    print(f"{k:40s} {f(v['f1'])} {f(v['rec_syn'])} {f(v['warmup_alarm_frac'])} {f(v['fpr'])} {f(v['ep_detected'])}")
print("== latency", json.dumps(out["latency"], indent=0))
print("== meta", out["meta"])
