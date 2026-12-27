#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_guard.py -- repeatable end-to-end check of ddos_guard.py on synthetic data
=====================================================================================
For each seed: generate baseline/test CSVs, learn a model from the baseline, detect on
the test file, and compare alerts with the ground-truth episodes. Also checks whether
the class hint of each alert matches the attack kind.

    python benchmark_guard.py --seeds 100 112 --outdir bench

NOTE: data are synthetic and come from the same generator family as the detector's
design assumptions; this is a functional/regression check, not evidence of
performance on production traffic.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import ddos_guard as G
from evaluate_demo import evaluate, overlaps

EXPECTED = {"syn": "syn-flood", "udp": "reflection", "pulse": "port-spread", "http": "new-sources"}


def run_seed(seed, outdir, args):
    d = os.path.join(outdir, f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    subprocess.run([sys.executable, "make_demo_data.py", "--outdir", d, "--seed", str(seed),
                    "--base-pps", str(args.base_pps), "--min-intensity", str(args.min_intensity)],
                   check=True, capture_output=True)
    model_p, alerts_p = os.path.join(d, "model.json"), os.path.join(d, "alerts.json")
    G.main(["baseline", "--input", os.path.join(d, "baseline.csv"), "--model", model_p])
    G.main(["detect", "--input", os.path.join(d, "test.csv"), "--model", model_p,
            "--report", alerts_p])
    alerts = json.load(open(alerts_p))
    labels = json.load(open(os.path.join(d, "labels.json")))
    res = evaluate(alerts, labels)
    hints = defaultdict(lambda: [0, 0])          # kind -> [correct, total] among detected episodes
    for e in labels:
        if e["kind"] == "flash":
            continue
        hit = [a for a in alerts if overlaps(a["start_ts"], a["end_ts"], e["start_ts"], e["end_ts"])]
        if hit:
            best = max(hit, key=lambda a: min(a["end_ts"], e["end_ts"]) - max(a["start_ts"], e["start_ts"]))
            hints[e["kind"]][1] += 1
            hints[e["kind"]][0] += int(best["class_hint"].startswith(EXPECTED[e["kind"]]))
    flash_alerts = [a for a in alerts if any(
        e["kind"] == "flash" and overlaps(a["start_ts"], a["end_ts"], e["start_ts"], e["end_ts"])
        for e in labels)]
    res["hints"] = dict(hints)
    res["flash_alert_hints"] = [a["class_hint"] for a in flash_alerts]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[100, 112], help="first and last+1")
    ap.add_argument("--base-pps", type=int, default=500)
    ap.add_argument("--min-intensity", type=float, default=0.3)
    ap.add_argument("--outdir", default=tempfile.mkdtemp(prefix="guard_bench_"))
    a = ap.parse_args()
    tot = defaultdict(lambda: dict(ep=0, det=0))
    hint_tot = defaultdict(lambda: [0, 0])
    fa_flash = fa_norm = n_flash = n_alerts = on_att = 0
    flash_hints = defaultdict(int)
    for s in range(*a.seeds):
        r = run_seed(s, a.outdir, a)
        for k, v in r["per_kind"].items():
            tot[k]["ep"] += v["episodes"]
            tot[k]["det"] += v["detected"]
        for k, (c, t) in r["hints"].items():
            hint_tot[k][0] += c
            hint_tot[k][1] += t
        fa_flash += r["false_alerts_during_flash"]
        fa_norm += r["false_alerts_during_normal"]
        n_flash += r["flash_episodes"]
        n_alerts += r["total_alerts"]
        on_att += r["alerts_on_attacks"]
        for h in r["flash_alert_hints"]:
            flash_hints[h] += 1
        print(f"seed {s}: alerts={r['total_alerts']} detected={r['detected']}/{r['attack_episodes']} "
              f"fa_flash={r['false_alerts_during_flash']} fa_normal={r['false_alerts_during_normal']}",
              flush=True)
    print("\n=== SUMMARY ===")
    for k in sorted(tot):
        t = tot[k]
        h = hint_tot[k]
        print(f"{k:6s} episodes={t['ep']:3d} detected={t['det']:3d} "
              f"({t['det'] / max(t['ep'], 1):.2f})  hint-correct={h[0]}/{h[1]}")
    n_att = sum(v['ep'] for v in tot.values())
    print(f"alerts overlapping attack episodes={on_att} for {n_att} episodes ({on_att / max(n_att, 1):.2f} per episode)")
    print(f"flash episodes={n_flash}  alerts overlapping flash only={fa_flash}  "
          f"alerts in normal traffic={fa_norm}  total alerts={n_alerts}")
    print("hints on flash-only alerts:", dict(flash_hints))


if __name__ == "__main__":
    main()
