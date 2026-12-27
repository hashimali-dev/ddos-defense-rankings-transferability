#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for ddos_guard.py.   Run:  python -m unittest -v test_guard
The pcap fixtures are a handful of hand-built benign packets used only to test the parser.
"""
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

import ddos_guard as G
from evaluate_demo import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))


def ip_header(src, proto, payload_len, frag=0):
    total = 20 + payload_len
    return struct.pack("!BBHHHBBH4s4s", 0x45, 0, total, 1, frag, 64, proto, 0,
                       socket.inet_aton(src), socket.inet_aton("192.0.2.1"))


def tcp(dport, flags):
    return struct.pack("!HHIIBBHHH", 40000, dport, 0, 0, 5 << 4, flags, 1024, 0, 0)


def udp(dport, length=8):
    return struct.pack("!HHHH", 5000, dport, length, 0)


def eth(ip):
    return b"\x00" * 12 + b"\x08\x00" + ip


def write_pcap(path, packets, linktype=1):
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, linktype))
        for ts, data in packets:
            f.write(struct.pack("<IIII", int(ts), int((ts % 1) * 1e6), len(data), len(data)))
            f.write(data)


class TestPcapReader(unittest.TestCase):
    def test_tcp_syn_udp_icmp_fragment(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.pcap")
        syn = eth(ip_header("198.51.100.7", 6, 20) + tcp(443, 0x02))
        synack = eth(ip_header("198.51.100.8", 6, 20) + tcp(80, 0x12))
        u = eth(ip_header("198.51.100.9", 17, 8) + udp(53))
        icmp = eth(ip_header("198.51.100.10", 1, 8) + b"\x08\x00\x00\x00\x00\x00\x00\x00")
        frag = eth(ip_header("198.51.100.11", 17, 8, frag=185) + udp(53))
        write_pcap(p, [(1000.0, syn), (1000.2, synack), (1000.4, u), (1000.6, icmp), (1000.8, frag)])
        df = G.read_pcap(p)
        self.assertEqual(len(df), 5)
        r = df.set_index("src")
        self.assertEqual((r.loc["198.51.100.7", "dport"], r.loc["198.51.100.7", "syn"]), (443, 1))
        self.assertEqual(r.loc["198.51.100.8", "syn"], 0)          # SYN-ACK is not a pure SYN
        self.assertEqual((r.loc["198.51.100.9", "dport"], r.loc["198.51.100.9", "udp"]), (53, 1))
        self.assertEqual((r.loc["198.51.100.10", "dport"], r.loc["198.51.100.10", "udp"]), (0, 0))
        self.assertEqual(r.loc["198.51.100.11", "dport"], 0)       # non-first fragment: no ports
        shutil.rmtree(d)

    def test_raw_ip_linktype_and_rejects_pcapng(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "raw.pcap")
        write_pcap(p, [(5.0, ip_header("203.0.113.5", 6, 20) + tcp(22, 0x02))], linktype=101)
        df = G.read_pcap(p)
        self.assertEqual(df.iloc[0]["dport"], 22)
        bad = os.path.join(d, "x.pcapng")
        open(bad, "wb").write(struct.pack("<I", 0x0A0D0D0A) + b"\x00" * 40)
        with self.assertRaises(ValueError):
            G.read_pcap(bad)
        shutil.rmtree(d)

    def test_csv_missing_columns(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "x.csv")
        pd.DataFrame({"ts": [1.0], "src": ["1.1.1.1"]}).to_csv(p, index=False)
        with self.assertRaises(ValueError):
            G.read_csv(p)
        shutil.rmtree(d)


class TestAlertTracker(unittest.TestCase):
    def _push(self, tr, w, alarm):
        tr.push(w, alarm, 20.0 if alarm else 1.0, "log_pps", {}, {"log_pps": 7.0},
                {"1.2.3.4": 5} if alarm else {})

    def test_persistence_and_cooldown_include_opening_windows(self):
        tr = G.AlertTracker(persist=2, cooldown=3)
        pattern = [0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0]      # isolated alarms must not open
        for w, a in enumerate(pattern):
            self._push(tr, w, bool(a))
        done = tr.finish()
        self.assertEqual(len(done), 1)
        self.assertEqual([x[0] for x in done[0]["windows"]], [3, 4, 5, 8])   # run of 3, then 1 inside cooldown
        self.assertEqual(done[0]["src"]["1.2.3.4"], 20)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        subprocess.run([sys.executable, os.path.join(HERE, "make_demo_data.py"), "--outdir", cls.d,
                        "--seed", "11", "--base-pps", "300", "--baseline-windows", "500",
                        "--test-windows", "700", "--min-intensity", "1.0"],
                       check=True, capture_output=True, cwd=HERE)
        cls.model_p = os.path.join(cls.d, "model.json")
        G.main(["baseline", "--input", os.path.join(cls.d, "baseline.csv"), "--model", cls.model_p])
        cls.alerts_p = os.path.join(cls.d, "alerts.json")
        cls.rules_p = os.path.join(cls.d, "rules.nft")
        G.main(["detect", "--input", os.path.join(cls.d, "test.csv"), "--model", cls.model_p,
                "--report", cls.alerts_p, "--emit-nft", cls.rules_p, "--with-known"])
        cls.alerts = json.load(open(cls.alerts_p))
        cls.labels = json.load(open(os.path.join(cls.d, "labels.json")))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d)

    def test_all_attack_episodes_detected(self):
        r = evaluate(self.alerts, self.labels)
        self.assertGreater(r["attack_episodes"], 0)
        self.assertEqual(r["detected"], r["attack_episodes"])
        self.assertEqual(r["false_alerts_during_normal"], 0)

    def test_model_contents(self):
        m = json.load(open(self.model_p))
        for k in ("threshold", "median", "mad", "per_source_limit", "known_sources", "baseline_mean"):
            self.assertIn(k, m)
        self.assertGreater(len(m["known_sources"]), 100)

    def test_nft_file_is_dry_run_and_valid(self):
        txt = open(self.rules_p).read()
        self.assertIn("REVIEW BEFORE LOADING", txt)
        self.assertIn("add element inet ddosguard known", txt)
        for line in txt.splitlines():
            self.assertTrue(line.startswith(("#", "add element inet ddosguard")) or not line.strip())
        if shutil.which("nft"):
            combo = os.path.join(self.d, "combo.nft")
            with open(combo, "w") as f:
                f.write(open(os.path.join(HERE, "deploy", "nftables-ddos.nft")).read() + "\n" + txt)
            r = subprocess.run(["nft", "-c", "-f", combo], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
