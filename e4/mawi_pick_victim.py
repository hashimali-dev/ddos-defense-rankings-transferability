#!/usr/bin/env python3
"""Choose the destination that plays the victim in the MAWI injection runs (E4, mode ii).
Only the first SECONDS seconds of a trace are read, i.e. part of the 300-window warm-up, so the choice does not
look at the training or test periods. Rule: the IPv4 destination with the most distinct source addresses
(a busy service, like the simulated victim with its many clients); ties broken by packets.
Usage: python e4/mawi_pick_victim.py data/MAWI/202501141400.pcap.gz [seconds]"""
import sys, os, gzip, struct
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ext_validation as X

path = sys.argv[1]
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
with X._open(path) as f:
    e, nano, lt = X._header(f, path)
print(f"{os.path.basename(path)}: classic pcap, link type {lt}, {'ns' if nano else 'us'} timestamps")
P = X.read_pcap([path], max_seconds=secs)      # stops after the first SECONDS seconds
t0 = P['ts'].min()
keep = P['ts'] < t0 + secs
P = {k: v[keep] for k, v in P.items()}
n = len(P['ts'])
print(f"first {secs:.0f} s: {n:,} IPv4 TCP/UDP packets ({n / secs:,.0f} per second)")
pair = np.unique((P['dst'].astype(np.uint64) << np.uint64(32)) | P['src'].astype(np.uint64))
dst_of_pair = (pair >> np.uint64(32)).astype(np.uint32)
d_u, d_nsrc = np.unique(dst_of_pair, return_counts=True)
p_u, p_cnt = np.unique(P['dst'], return_counts=True)
pk = dict(zip(p_u.tolist(), p_cnt.tolist()))
ip = lambda v: ".".join(str((int(v) >> s) & 255) for s in (24, 16, 8, 0))
order = sorted(range(len(d_u)), key=lambda i: (-d_nsrc[i], -pk[int(d_u[i])]))[:12]
print("destinations with the most distinct sources (address, sources, packets/s, TCP share, mean size):")
for i in order:
    d = int(d_u[i]); m = P['dst'] == d
    print(f"  {ip(d):15s} {d_nsrc[i]:7d} {pk[d] / secs:9.0f} {1 - P['udp'][m].mean():6.2f} {P['size'][m].mean():7.0f}")
print("victim:", ip(int(d_u[order[0]])))
