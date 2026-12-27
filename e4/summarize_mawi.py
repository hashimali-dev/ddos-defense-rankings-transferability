#!/usr/bin/env python3
"""Aggregate the E4 mode-(ii) runs on MAWI (e4/run_mawi.sh) into e4/mawi_summary.json.
Per trace (10 seeds) and pooled over the three traces (30 runs): mean and std of the E1 metrics of D1-D4 and of the
E3 closed-loop metrics; how often each detector had the highest F1 and each policy the lowest attack_pass; the
simulated reference (results/detection_per_seed.csv, results/closed_loop_per_seed.csv) for the same quantities;
and facts about each trace and its victim (e4/mawi/victim_<day>.txt, data/mawi_<day>.npz)."""
import json, os, re, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DAYS = ["14", "15", "16"]
DETS = ["D1", "D2", "D3", "D4"]
E1 = ["precision", "recall", "f1", "fpr", "auc", "rec_syn", "rec_udp", "rec_http", "rec_pulse"]
POL = ["global_cap", "per_source", "history", "history+per_source"]
CFG = ["oracle_d3", "D1", "D2", "D3", "D4"]
E3 = ["attack_pass", "legit_loss_total", "legit_loss_normal", "false_active_frac", "ep_mitigated", "e2e_delay_median"]


def ms(v):
    v = np.asarray(v, float)
    ok = ~np.isnan(v)
    return [float(np.mean(v[ok])), float(np.std(v[ok])), int(ok.sum())] if ok.any() else [None, None, 0]


def load(day, seed):
    d = os.path.join(HERE, "mawi", day, f"seed{seed}")
    e1 = pd.read_csv(f"{d}/e1_external.csv").set_index("det")
    e3 = pd.read_csv(f"{d}/e3_external.csv")
    meta = json.load(open(f"{d}/meta_external.json"))
    return dict(day=day, seed=seed, e1=e1, e3=e3, meta=meta)


def agg(R):
    out = dict(runs=len(R), e1={}, e3={}, best_f1={}, best_policy={})
    for det in DETS:
        out["e1"][det] = {m: ms([r["e1"].loc[det, m] if m in r["e1"].columns else np.nan for r in R]) for m in E1}
    for p in POL:
        for c in CFG:
            rows = [r["e3"][(r["e3"].policy == p) & (r["e3"].cfg == c)].iloc[0] for r in R]
            out["e3"][f"{p}|{c}"] = {m: ms([x[m] for x in rows]) for m in E3}
    f1 = np.array([[r["e1"].loc[d, "f1"] for d in DETS] for r in R])
    win = [DETS[i] for i in np.argmax(f1, 1)]
    out["best_f1"] = {d: win.count(d) for d in DETS}
    out["f1_rank_mean"] = {d: float(v) for d, v in zip(DETS, pd.DataFrame(-f1).rank(axis=1).mean().values)}
    for c in CFG:
        ap = np.array([[r["e3"][(r["e3"].policy == p) & (r["e3"].cfg == c)].iloc[0]["attack_pass"] for p in POL]
                       for r in R])
        best = [POL[i] for i in np.argmin(ap, 1)]
        out["best_policy"][c] = {p: best.count(p) for p in POL}
    return out


def victim_facts(day):
    t = open(os.path.join(HERE, "mawi", f"victim_{day}.txt"), encoding="utf-8").read()
    v = re.search(r"^victim: (\S+)", t, re.M).group(1)
    row = re.search(rf"^\s+{re.escape(v)}\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)", t, re.M)
    first = re.search(r"first (\d+) s: ([\d,]+) IPv4 TCP/UDP packets \(([\d,]+) per second\)", t)
    return dict(victim=v, sources_60s=int(row.group(1)), pps_60s=int(row.group(2)), tcp_share_60s=float(row.group(3)),
                mean_size_60s=int(row.group(4)), link_pps_60s=int(first.group(3).replace(",", "")))


def trace_stats(day, metas):
    """Source concentration and churn of the victim's real traffic (from the packet cache), and the share of normal
    test windows that fall in the 10-window cooldown after an injected episode (from the run metadata)."""
    out = {}
    cache = os.path.join(ROOT, "data", f"mawi_{day}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        src, sec = z["src"], np.floor(z["ts"] - z["ts"].min()).astype(np.int64)
        o = np.argsort(sec, kind="stable"); src, sec = src[o], sec[o]
        c = np.sort(np.unique(src, return_counts=True)[1])[::-1]
        last, new, tot = {}, 0, 0
        for x, t in zip(src.tolist(), sec.tolist()):
            l = last.get(x)
            if t >= 300:
                tot += 1; new += l is None or t - l > 300
            last[x] = t
        out.update(top1_share=float(c[0] / c.sum()), top10_share=float(c[:10].sum() / c.sum()),
                   new_source_packet_share=new / tot)
    cool = []
    for m in metas:
        n, sp = m["windows"], 300 + m["train_windows"]
        y, cd = np.zeros(n, bool), np.zeros(n, bool)
        for (s0, L, _, _) in m["episodes_test"]:
            y[s0:s0 + L] = True; cd[s0 + L:s0 + L + 10] = True
        cool.append((cd & ~y)[sp:].sum() / (~y[sp:]).sum())
    out["cooldown_share_normal_test"] = float(np.mean(cool))
    return out


def main():
    seeds = sorted({int(s[4:]) for day in DAYS for s in os.listdir(os.path.join(HERE, "mawi", day))
                    if s.startswith("seed")})
    R = {day: [load(day, s) for s in seeds] for day in DAYS}
    out = dict(seeds=seeds, traces={}, pooled=agg([r for day in DAYS for r in R[day]]))
    for day in DAYS:
        m0 = R[day][0]["meta"]
        fam_tr = [k for r in R[day] for (_, _, k, _) in r["meta"]["episodes_train"]]
        fam_te = [k for r in R[day] for (_, _, k, _) in r["meta"]["episodes_test"]]
        facts = dict(victim_facts(day), packets=m0["packets"], windows=m0["windows"], median_pps=m0["median_pps"],
                     distinct_sources=m0["distinct_sources"], L_per_source=m0["L_per_source"], cap_C=m0["cap_C"],
                     budget_B=m0["budget_B"], train_windows=m0["train_windows"], test_windows=m0["test_windows"],
                     duration_s=m0["t_last"] - m0["t_first"] + 1,
                     episodes_train=[len(r["meta"]["episodes_train"]) for r in R[day]],
                     episodes_test=[len(r["meta"]["episodes_test"]) for r in R[day]],
                     test_attack_share=[r["meta"]["test_attack_windows"] / r["meta"]["test_windows"] for r in R[day]],
                     families_train={k: fam_tr.count(k) for k in ("syn", "udp", "http")},
                     families_test={k: fam_te.count(k) for k in ("syn", "udp", "http", "pulse")},
                     **trace_stats(day, [r["meta"] for r in R[day]]))
        out["traces"][day] = dict(facts=facts, **agg(R[day]))
    # simulated reference (main experiments, same metrics)
    d = pd.read_csv(os.path.join(ROOT, "results", "detection_per_seed.csv"))
    c = pd.read_csv(os.path.join(ROOT, "results", "closed_loop_per_seed.csv"))
    out["simulation"] = dict(
        e1={det: {m: ms(d[d.det == det][m]) for m in E1} for det in DETS},
        e3={f"{p}|{g}": {m: ms(c[(c.policy == p) & (c.cfg == g)][m]) for m in ("attack_pass", "legit_loss_total", "false_active_frac")}
            for p in POL for g in CFG})
    json.dump(out, open(os.path.join(HERE, "mawi_summary.json"), "w"), indent=1)
    P = out["pooled"]
    print("pooled F1:", {k: round(v["f1"][0], 3) for k, v in P["e1"].items()}, "best F1 counts:", P["best_f1"])
    for day in DAYS:
        print(day, {k: round(v["f1"][0], 3) for k, v in out["traces"][day]["e1"].items()})
    print(pd.DataFrame({p: {g: f"{P['e3'][f'{p}|{g}']['attack_pass'][0]:.3f}/{P['e3'][f'{p}|{g}']['legit_loss_total'][0]:.3f}"
                            for g in CFG} for p in POL}).to_string())


if __name__ == "__main__":
    main()
