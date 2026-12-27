#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_demo.py -- compare ddos_guard alerts with ground-truth episodes
=========================================================================
    python evaluate_demo.py --alerts alerts.json --labels demo_data/labels.json

Reports, per episode kind, whether an alert overlapped the episode, the detection
delay (seconds from episode start to alert start), and alerts raised outside any
attack episode (split into "during legitimate flash crowd" and "during normal traffic").
"""
import argparse
import json
from collections import defaultdict


def overlaps(a0, a1, b0, b1):
    return a0 < b1 and b0 < a1


def evaluate(alerts, labels):
    attacks = [e for e in labels if e["kind"] != "flash"]
    flashes = [e for e in labels if e["kind"] == "flash"]
    per_kind = defaultdict(lambda: dict(episodes=0, detected=0, delays=[]))
    for e in attacks:
        k = per_kind[e["kind"]]
        k["episodes"] += 1
        hit = [a for a in alerts if overlaps(a["start_ts"], a["end_ts"], e["start_ts"], e["end_ts"])]
        if hit:
            k["detected"] += 1
            k["delays"].append(max(0.0, min(a["start_ts"] for a in hit) - e["start_ts"]))
    fa_flash = fa_normal = on_attack = 0
    for a in alerts:
        if any(overlaps(a["start_ts"], a["end_ts"], e["start_ts"], e["end_ts"]) for e in attacks):
            on_attack += 1
            continue
        if any(overlaps(a["start_ts"], a["end_ts"], e["start_ts"], e["end_ts"]) for e in flashes):
            fa_flash += 1
        else:
            fa_normal += 1
    n_ep = sum(v["episodes"] for v in per_kind.values())
    n_det = sum(v["detected"] for v in per_kind.values())
    return dict(per_kind={k: dict(episodes=v["episodes"], detected=v["detected"],
                                  median_delay_s=(sorted(v["delays"])[len(v["delays"]) // 2]
                                                  if v["delays"] else None))
                          for k, v in per_kind.items()},
                attack_episodes=n_ep, detected=n_det,
                detection_rate=(n_det / n_ep if n_ep else None),
                flash_episodes=len(flashes), false_alerts_during_flash=fa_flash,
                false_alerts_during_normal=fa_normal, alerts_on_attacks=on_attack,
                total_alerts=len(alerts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alerts", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    r = evaluate(json.load(open(a.alerts)), json.load(open(a.labels)))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
