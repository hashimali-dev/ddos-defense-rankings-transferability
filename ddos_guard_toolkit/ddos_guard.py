#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ddos_guard.py -- passive DDoS detection and mitigation advice for real traffic
===============================================================================
DEFENSIVE TOOL. It only READS traffic records (pcap file, CSV, or a passive
live sniff) and WRITES reports and rule files. It never sends packets and never
changes firewall state by itself: mitigation output is a file for a human (or
your own change process) to review and load.

Method (see the accompanying paper, detector D1): one-second windows, nine
traffic-composition features, a robust z-score baseline learned from your own
normal traffic, a persistence filter, and heuristic attack-class hints that map
to the mitigation policies evaluated in the paper.

Sub-commands
------------
  baseline  learn a model from a capture of NORMAL traffic
  detect    score a capture against a model, write alerts / reports / rules
  live      passive live monitoring (needs scapy and capture privileges)

Input formats
-------------
  *.pcap / *.cap   classic libpcap (Ethernet, raw-IP, or Linux cooked); IPv4 TCP/UDP
  *.csv            columns: ts,src,dport,size,syn,udp   (ts = epoch seconds;
                   syn/udp = 0/1; src = IPv4 string or integer id)
"""
import argparse
import ipaddress
import json
import os
import socket
import struct
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

HISTORY_W = 300
FEATURES = ["log_pps", "mean_size", "log_nsrc", "h_src", "h_dport",
            "top1_share", "syn_ratio", "udp_ratio", "new_src_frac"]
STAT_FEATURES = ["log_pps", "h_src", "h_dport", "syn_ratio",
                 "new_src_frac", "top1_share", "mean_size"]
NEG_INF = -10 ** 9


# ----------------------------------------------------------------------------
# Readers
# ----------------------------------------------------------------------------
def read_csv(path):
    df = pd.read_csv(path)
    need = {"ts", "src", "dport", "size", "syn", "udp"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    df["src"] = df["src"].astype(str)
    return df[["ts", "src", "dport", "size", "syn", "udp"]]


def read_pcap(path):
    """Minimal classic-pcap reader (no pcapng). IPv4 TCP/UDP only."""
    rows = []
    with open(path, "rb") as f:
        gh = f.read(24)
        if len(gh) < 24:
            raise ValueError("file too short for a pcap header")
        magic = struct.unpack("<I", gh[:4])[0]
        if magic in (0xA1B2C3D4, 0xA1B23C4D):
            en, nano = "<", magic == 0xA1B23C4D
        elif magic in (0xD4C3B2A1, 0x4D3CB2A1):
            en, nano = ">", magic == 0x4D3CB2A1
        else:
            raise ValueError("not a classic pcap file (pcapng is not supported; "
                             "convert with: editcap -F pcap in.pcapng out.pcap)")
        linktype = struct.unpack(en + "I", gh[20:24])[0]
        div = 1e9 if nano else 1e6
        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            sec, frac, incl, orig = struct.unpack(en + "IIII", hdr)
            data = f.read(incl)
            if len(data) < incl:
                break
            if linktype == 1:                       # Ethernet
                if len(data) < 14:
                    continue
                et, off = struct.unpack("!H", data[12:14])[0], 14
                if et == 0x8100 and len(data) >= 18:  # one VLAN tag
                    et, off = struct.unpack("!H", data[16:18])[0], 18
                if et != 0x0800:
                    continue
            elif linktype == 101:                   # raw IP
                off = 0
            elif linktype == 113:                   # Linux cooked
                if len(data) < 16 or struct.unpack("!H", data[14:16])[0] != 0x0800:
                    continue
                off = 16
            else:
                raise ValueError(f"unsupported link type {linktype}")
            ip = data[off:]
            if len(ip) < 20 or (ip[0] >> 4) != 4:
                continue
            ihl = (ip[0] & 15) * 4
            proto = ip[9]
            src = socket.inet_ntoa(ip[12:16])
            frag = struct.unpack("!H", ip[6:8])[0] & 0x1FFF
            dport, syn, udp = 0, 0, 0
            if frag == 0 and len(ip) >= ihl + 4:
                if proto == 6 and len(ip) >= ihl + 14:
                    dport = struct.unpack("!H", ip[ihl + 2:ihl + 4])[0]
                    syn = 1 if (ip[ihl + 13] & 0x12) == 0x02 else 0
                elif proto == 17:
                    dport = struct.unpack("!H", ip[ihl + 2:ihl + 4])[0]
                    udp = 1
            rows.append((sec + frac / div, src, dport, orig, syn, udp))
    return pd.DataFrame(rows, columns=["ts", "src", "dport", "size", "syn", "udp"])


def load_packets(path):
    low = path.lower()
    if low.endswith((".pcap", ".cap")):
        return read_pcap(path)
    if low.endswith(".csv"):
        return read_csv(path)
    raise ValueError("input must be .pcap, .cap or .csv")


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def entropy_bits(counts):
    p = np.asarray(counts, float)
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


class Featurizer:
    """Streaming per-window feature extraction with source-history tracking."""

    def __init__(self, known=None, start_window=0):
        self.last_seen = {}
        for s in (known or []):
            self.last_seen[s] = start_window - 1
        self._n = 0

    def featurize(self, w, g):
        n = len(g)
        sc = g["src"].value_counts()
        dc = g["dport"].value_counts()
        ls = self.last_seen
        thr = w - HISTORY_W
        new_pk = 0
        for s, c in sc.items():
            if ls.get(s, NEG_INF) < thr:
                new_pk += int(c)
            ls[s] = w
        self._n += 1
        if self._n % 200 == 0:                      # prune old history
            cut = w - 2 * HISTORY_W
            self.last_seen = {s: v for s, v in ls.items() if v >= cut}
        return dict(log_pps=float(np.log1p(n)), mean_size=float(g["size"].mean()),
                    log_nsrc=float(np.log1p(len(sc))), h_src=entropy_bits(sc.values),
                    h_dport=entropy_bits(dc.values), top1_share=float(sc.iloc[0] / n),
                    syn_ratio=float(g["syn"].mean()), udp_ratio=float(g["udp"].mean()),
                    new_src_frac=new_pk / n)


def iter_windows(df, window_s=1.0):
    w = np.floor(df["ts"].values / window_s).astype(np.int64)
    df = df.assign(_w=w)
    for wi, g in df.groupby("_w", sort=True):
        yield int(wi), g


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def fit_model(df, window_s=1.0, quantile=0.99, max_known=200000, warmup=HISTORY_W):
    fz, rows, per_src_max = Featurizer(), [], []
    last_w = None
    for i, (w, g) in enumerate(iter_windows(df, window_s)):
        f = fz.featurize(w, g)
        last_w = w
        if i >= warmup:                              # first windows: history not warm yet
            rows.append(f)
            per_src_max.append(g["src"].value_counts().values)
    if len(rows) < 100:
        raise ValueError(f"baseline too short: {len(rows)} usable windows after the "
                         f"{warmup}-window warm-up (need >= 100; >= 1 day is recommended)")
    X = pd.DataFrame(rows)
    med = X[STAT_FEATURES].median()
    mad = (X[STAT_FEATURES] - med).abs().median() * 1.4826 + 1e-9
    scores = ((X[STAT_FEATURES] - med) / mad).abs().max(axis=1).values
    thr = float(np.quantile(scores, quantile))
    limit = int(np.ceil(np.quantile(np.concatenate(per_src_max), 0.999)))
    known = [s for s, v in fz.last_seen.items() if v >= (last_w - HISTORY_W)]
    known = sorted(known)[:max_known]
    return dict(version=1, window_s=window_s, quantile=quantile, threshold=thr,
                median=med.to_dict(), mad=mad.to_dict(), per_source_limit=limit,
                baseline_mean=X[FEATURES].mean().to_dict(),
                baseline_windows=len(rows), baseline_mean_pps=float(np.expm1(X["log_pps"]).mean()),
                known_sources=known)


def score_window(model, f):
    z = {k: (f[k] - model["median"][k]) / model["mad"][k] for k in STAT_FEATURES}
    top = max(z, key=lambda k: abs(z[k]))
    return abs(z[top]), top, z


# ----------------------------------------------------------------------------
# Alert tracking and classification
# ----------------------------------------------------------------------------
class AlertTracker:
    """Opens an alert after `persist` consecutive alarm windows; closes it after
    `cooldown` quiet windows. Windows of the opening run are included."""

    def __init__(self, persist=2, cooldown=5):
        self.persist, self.cooldown = persist, cooldown
        self.cur, self.quiet = None, 0
        self.pending = []
        self.done = []

    def _add(self, item):
        w, score, top, z, feats, src_counts = item
        self.cur["windows"].append((w, score, top, z, feats))
        self.cur["src"].update(src_counts)

    def push(self, w, alarm, score, top, z, feats, src_counts):
        item = (w, score, top, z, feats, src_counts)
        if alarm:
            self.quiet = 0
            if self.cur is not None:
                self._add(item)
            else:
                self.pending.append(item)
                if len(self.pending) >= self.persist:
                    self.cur = dict(windows=[], src=Counter())
                    for it in self.pending:
                        self._add(it)
                    self.pending = []
        else:
            self.pending = []
            if self.cur is not None:
                self.quiet += 1
                if self.quiet >= self.cooldown:
                    self.done.append(self.cur)
                    self.cur = None

    def finish(self):
        if self.cur is not None:
            self.done.append(self.cur)
            self.cur = None
        return self.done


def summarize_alert(a, model, window_s):
    ws = a["windows"]
    feats = pd.DataFrame([x[4] for x in ws])
    mean = feats.mean()
    peak = max(x[1] for x in ws)
    dom = Counter(x[2] for x in ws).most_common(1)[0][0]
    total_pk = sum(a["src"].values())
    top_src = a["src"].most_common(20)
    n_w = len(ws)
    z_h_src = (mean["h_src"] - model["median"]["h_src"]) / model["mad"]["h_src"]
    z_hdp = (mean["h_dport"] - model["median"]["h_dport"]) / model["mad"]["h_dport"]
    z_new = (mean["new_src_frac"] - model["median"]["new_src_frac"]) / model["mad"]["new_src_frac"]
    top10_share = sum(c for _, c in top_src[:10]) / max(total_pk, 1)

    bm = model.get("baseline_mean", {})
    d_syn = mean["syn_ratio"] - bm.get("syn_ratio", 0.0)
    d_udp = mean["udp_ratio"] - bm.get("udp_ratio", 0.0)
    size_ratio = mean["mean_size"] / max(bm.get("mean_size", mean["mean_size"]), 1.0)

    if d_syn >= 0.3:
        hint = "syn-flood-like"
        advice = ("Spoofed-source SYN flood is likely. Per-source blocking is ineffective "
                  "(each address sends ~1 packet); enable SYN cookies and the history "
                  "(known-source) mode, and request upstream filtering.")
    elif d_udp >= 0.2 and size_ratio >= 1.2:
        hint = "reflection-amplification-like"
        advice = ("Surge of large UDP packets. Per-source limits or blocking of the top "
                  "sources are effective when few sources dominate; also ask the upstream "
                  "provider to filter the abused protocol/source port.")
    elif z_hdp > 3:
        hint = "port-spread-or-pulsing-like"
        advice = ("Unusually wide destination-port coverage. Apply per-source limits and "
                  "consider the history mode; inspect whether traffic is intermittent.")
    elif z_new > 3:
        hint = "new-sources-surge (flash-crowd or botnet; needs review)"
        advice = ("Surge of never-seen sources. This can be a legitimate flash crowd. Do NOT "
                  "enable the history mode blindly (it blocked ~32% of legitimate surge "
                  "traffic in the simulation); prefer application-layer controls.")
    else:
        hint = "volume-or-composition anomaly (unclassified)"
        advice = "Inspect the top contributing feature and sources before acting."
    return dict(start_ts=ws[0][0] * window_s, end_ts=(ws[-1][0] + 1) * window_s,
                windows=n_w, peak_score=round(float(peak), 2),
                threshold=round(model["threshold"], 2), dominant_feature=dom,
                mean_pps=round(float(np.expm1(mean["log_pps"])), 1),
                baseline_mean_pps=round(model["baseline_mean_pps"], 1),
                mean_syn_ratio=round(float(mean["syn_ratio"]), 3),
                mean_udp_ratio=round(float(mean["udp_ratio"]), 3),
                mean_new_src_frac=round(float(mean["new_src_frac"]), 3),
                top10_source_share=round(float(top10_share), 3),
                class_hint=hint, advice=advice,
                top_sources=[dict(src=s, packets=int(c), share=round(c / max(total_pk, 1), 4))
                             for s, c in top_src])


def run_detection(df, model, persist=2, cooldown=10):
    window_s = model["window_s"]
    first_w = int(np.floor(df["ts"].min() / window_s))
    fz = Featurizer(known=model["known_sources"], start_window=first_w)
    tr = AlertTracker(persist, cooldown)
    series = []
    for w, g in iter_windows(df, window_s):
        f = fz.featurize(w, g)
        score, top, z = score_window(model, f)
        alarm = score > model["threshold"]
        tr.push(w, alarm, score, top, z, f, g["src"].value_counts().to_dict() if alarm else {})
        series.append((w * window_s, score, int(alarm)))
    alerts = [summarize_alert(a, model, window_s) for a in tr.finish()]
    return alerts, pd.DataFrame(series, columns=["ts", "score", "alarm"])


# ----------------------------------------------------------------------------
# Rule emission (dry run only: files, never executed)
# ----------------------------------------------------------------------------
def _is_ipv4(s):
    try:
        ipaddress.IPv4Address(s)
        return True
    except ValueError:
        return False


def emit_nft(alerts, model, path, timeout="10m", min_share=0.005, with_known=False):
    lines = ["# Generated by ddos_guard.py -- REVIEW BEFORE LOADING (dry-run output).",
             "# Load only into the table created by deploy/nftables-ddos.nft:",
             "#   nft -f <this file>", ""]
    n = 0
    for a in alerts:
        if a["class_hint"].startswith(("reflection", "port-spread")):
            els = [t["src"] for t in a["top_sources"]
                   if t["share"] >= min_share and _is_ipv4(t["src"])]
            if els:
                lines.append(f"# alert {a['start_ts']:.0f}: {a['class_hint']}")
                lines.append("add element inet ddosguard blocklist { " +
                             ", ".join(f"{e} timeout {timeout}" for e in els) + " }")
                n += len(els)
        else:
            lines.append(f"# alert {a['start_ts']:.0f}: {a['class_hint']} -> no per-source "
                         f"blocklist emitted (see advice in the report)")
    if with_known:
        known = [s for s in model["known_sources"] if _is_ipv4(s)]
        for i in range(0, len(known), 500):
            lines.append("add element inet ddosguard known { " +
                         ", ".join(known[i:i + 500]) + " }")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return n


# ----------------------------------------------------------------------------
# Live mode (passive; needs scapy + capture privileges)
# ----------------------------------------------------------------------------
def live(args):
    try:
        from scapy.all import IP, TCP, UDP, sniff
    except ImportError:
        sys.exit("live mode needs scapy:  pip install scapy   (and run with capture privileges)")
    model = json.load(open(args.model))
    ws = model["window_s"]
    fz = Featurizer(known=model["known_sources"], start_window=int(time.time() // ws))
    tr = AlertTracker(args.persist, args.cooldown)
    buf, cur = [], [None]

    def flush(w):
        if not buf:
            return
        g = pd.DataFrame(buf, columns=["ts", "src", "dport", "size", "syn", "udp"])
        buf.clear()
        f = fz.featurize(w, g)
        score, top, z = score_window(model, f)
        alarm = score > model["threshold"]
        tr.push(w, alarm, score, top, z, f, g["src"].value_counts().to_dict() if alarm else {})
        print(json.dumps(dict(ts=w * ws, score=round(score, 2), alarm=bool(alarm),
                              top_feature=top, pps=len(g))), flush=True)

    def cb(pkt):
        if IP not in pkt:
            return
        w = int(float(pkt.time) // ws)
        if cur[0] is not None and w != cur[0]:
            flush(cur[0])
        cur[0] = w
        ip = pkt[IP]
        dport, syn, udp = 0, 0, 0
        if TCP in pkt:
            dport, syn = int(pkt[TCP].dport), int((int(pkt[TCP].flags) & 0x12) == 0x02)
        elif UDP in pkt:
            dport, udp = int(pkt[UDP].dport), 1
        buf.append((float(pkt.time), ip.src, dport, len(pkt), syn, udp))

    print("passive live monitoring; Ctrl-C to stop", file=sys.stderr)
    try:
        sniff(iface=args.iface, prn=cb, store=False, filter="ip")
    except KeyboardInterrupt:
        pass
    for a in tr.finish():
        print(json.dumps(summarize_alert(a, model, ws)))


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline", help="learn a model from NORMAL traffic")
    b.add_argument("--input", required=True)
    b.add_argument("--model", required=True, help="output model JSON")
    b.add_argument("--window", type=float, default=1.0)
    b.add_argument("--quantile", type=float, default=0.99)
    d = sub.add_parser("detect", help="score a capture against a model")
    d.add_argument("--input", required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--report", help="write alerts as JSON")
    d.add_argument("--series", help="write per-window scores as CSV")
    d.add_argument("--emit-nft", help="write nftables element-add file (dry run)")
    d.add_argument("--with-known", action="store_true", help="also emit the known-source allowlist")
    d.add_argument("--persist", type=int, default=2, help="consecutive alarm windows to open an alert")
    d.add_argument("--cooldown", type=int, default=10, help="quiet windows to close an alert")
    lv = sub.add_parser("live", help="passive live monitoring (alerts only)")
    lv.add_argument("--iface", required=True)
    lv.add_argument("--model", required=True)
    lv.add_argument("--persist", type=int, default=2)
    lv.add_argument("--cooldown", type=int, default=10)
    a = ap.parse_args(argv)

    if a.cmd == "baseline":
        df = load_packets(a.input)
        model = fit_model(df, a.window, a.quantile)
        json.dump(model, open(a.model, "w"))
        print(f"model written: {a.model}  threshold={model['threshold']:.2f}  "
              f"windows={model['baseline_windows']}  per_source_limit={model['per_source_limit']}  "
              f"known_sources={len(model['known_sources'])}")
    elif a.cmd == "detect":
        model = json.load(open(a.model))
        df = load_packets(a.input)
        alerts, series = run_detection(df, model, a.persist, a.cooldown)
        if a.report:
            json.dump(alerts, open(a.report, "w"), indent=2)
        if a.series:
            series.to_csv(a.series, index=False)
        if a.emit_nft:
            n = emit_nft(alerts, model, a.emit_nft, with_known=a.with_known)
            print(f"nft file written: {a.emit_nft} ({n} blocklist entries; NOT applied)")
        print(f"{len(alerts)} alert(s)")
        for x in alerts:
            print(f"  [{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(x['start_ts']))}Z] "
                  f"{x['windows']} windows, peak={x['peak_score']}, {x['class_hint']}")
            print(f"      advice: {x['advice']}")
    else:
        live(a)


if __name__ == "__main__":
    main()
