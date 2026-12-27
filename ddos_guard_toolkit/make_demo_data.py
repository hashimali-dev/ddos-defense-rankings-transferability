#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_demo_data.py -- write SYNTHETIC packet-attribute CSVs for testing ddos_guard.py
====================================================================================
Produces (in --outdir):
  baseline.csv   normal traffic (with a couple of legitimate flash crowds)
  test.csv       normal traffic plus labelled attack / flash-crowd episodes
  labels.json    ground-truth episodes for test.csv

The files hold attributes only (timestamp, source id as 10.x.y.z, port, size,
SYN/UDP flags). They are NOT packet captures and cannot be replayed on a network.
Requires ddos_lab.py in the same folder (it provides the traffic generator).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import ddos_lab as L

T0 = 1_700_000_000


def ids_to_ip(ids):
    u, inv = np.unique(ids, return_inverse=True)
    ips = np.array([f"10.{(i >> 16) & 255}.{(i >> 8) & 255}.{i & 255}" for i in u])
    return ips[inv]


def export(gen, windows, episodes, out_csv):
    """windows: iterable of window indices; episodes: dict w -> episode dict or None."""
    rng = gen.rng
    chunks = []
    for t in windows:
        e = episodes.get(t)
        if e is None:
            pk = gen.window(t)
        else:
            on = True
            if e["kind"] == "pulse":
                on = ((t - e["start"]) // 5) % 2 == 0
            pk = gen.window(t, e["kind"], e["intensity"], on, e.get("pool"))
        n = len(pk["src"])
        chunks.append(pd.DataFrame({
            "ts": np.round(T0 + t + rng.random(n), 4),
            "src": ids_to_ip(pk["src"]),
            "dport": pk["dport"], "size": pk["size"],
            "syn": pk["syn"].astype(np.int8), "udp": pk["udp"].astype(np.int8)}))
    pd.concat(chunks).to_csv(out_csv, index=False)


def schedule(rng, start, end, kinds, probs, min_int, max_int):
    ev, t = [], start + int(rng.integers(40, 120))
    while True:
        length = int(rng.integers(40, 100))
        if t + length >= end - 5:
            break
        kind = str(rng.choice(kinds, p=probs))
        inten = float(np.exp(rng.uniform(np.log(min_int), np.log(max_int))))
        if kind == "flash":
            inten = float(rng.uniform(2.0, 4.0))
        e = dict(start=t, end=t + length, kind=kind, intensity=inten,
                 pool=(rng.integers(0, L.ID_SPACE, 2000) if kind == "flash" else None))
        ev.append(e)
        t += length + int(rng.integers(120, 240))
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="demo_data")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base-pps", type=int, default=500, help="mean legitimate packets/second")
    ap.add_argument("--baseline-windows", type=int, default=800)
    ap.add_argument("--test-windows", type=int, default=900)
    ap.add_argument("--min-intensity", type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    L.BASE_PPS = a.base_pps
    gen = L.TrafficGenerator(a.seed)
    rng = gen.rng

    # baseline: warm-up + normal windows with two legitimate flash crowds
    nb = a.baseline_windows
    bl = schedule(rng, 0, nb, ["flash"], [1.0], 1, 2)[:2]
    be = {t: e for e in bl for t in range(e["start"], e["end"])}
    export(gen, range(1, nb + 1), be, os.path.join(a.outdir, "baseline.csv"))

    # test: labelled episodes (continues the same client population and history)
    nt = a.test_windows
    base_t = nb + 1
    ev = schedule(rng, base_t, base_t + nt, ["syn", "udp", "http", "pulse", "flash"],
                  [0.22, 0.22, 0.22, 0.17, 0.17], a.min_intensity, 5.0)
    te = {t: e for e in ev for t in range(e["start"], e["end"])}
    export(gen, range(base_t, base_t + nt), te, os.path.join(a.outdir, "test.csv"))
    labels = [dict(kind=e["kind"], intensity=round(e["intensity"], 2),
                   start_ts=T0 + e["start"], end_ts=T0 + e["end"]) for e in ev]
    json.dump(labels, open(os.path.join(a.outdir, "labels.json"), "w"), indent=2)
    print(f"wrote {a.outdir}/baseline.csv, test.csv, labels.json "
          f"({len(ev)} episodes: {[e['kind'] for e in ev]})")


if __name__ == "__main__":
    main()
