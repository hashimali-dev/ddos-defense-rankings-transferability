#!/usr/bin/env python3
"""
ext_validation.py -- external-validation tool (Experiment E4) for ddos_lab.py.

Reads a classic PCAP file (optionally .gz) of packet-level traffic, aggregates it into one-second
windows, extracts the nine window features of the paper, and runs detectors D1-D4 (E1) and the
closed-loop evaluation of the four mitigation policies (E3) on a chronological 60/40 split.

Two modes:
  --mode labelled : the PCAP contains attack traffic. Packets whose source is in --attacker-ips are
                    attack packets; a window is an attack window if it contains one.
                    (e.g. CIC-DDoS2019 PCAP files; use --victim-ip to keep only traffic to the victim)
  --mode inject   : the PCAP is a clean background trace (e.g. MAWI). Synthetic attack packets from
                    the generator of ddos_lab.py are injected at episodes drawn like in the simulation.

Only IPv4 TCP/UDP packets over Ethernet, raw-IP, or Linux-SLL link types are used.
Nothing is sent on any network; the file is only read.

Example:
  python ext_validation.py --pcap trace.pcap.gz --mode inject --outdir ext_results
  python ext_validation.py --pcap cic_syn.pcap --mode labelled --attacker-ips 172.16.0.5 \
        --victim-ip 192.168.50.1 --outdir ext_results
  python ext_validation.py --pcap data/PCAP-03-11 --mode labelled --attacker-ips 172.16.0.5 \
        --victim-ip 192.168.50.0/24 --outdir ext_results   # a folder of capture files (see e4/run_e4.sh)

Files are streamed in 64 MB chunks and filtered by --victim-ip while reading, so memory grows with the
packets kept, not with the size of the capture.
"""
import argparse, csv, gzip, os, struct, json
from datetime import datetime
from types import SimpleNamespace
import numpy as np, pandas as pd
import ddos_lab as L


def ip_to_int(s):
    a = [int(x) for x in s.split('.')]
    return (a[0] << 24) | (a[1] << 16) | (a[2] << 8) | a[3]


def parse_victim(s):
    """'a.b.c.d' or 'a.b.c.d/nn' -> (network, mask) as integers."""
    ip, _, n = s.partition('/')
    bits = int(n) if n else 32
    mask = (0xFFFFFFFF << (32 - bits)) & 0xFFFFFFFF
    return ip_to_int(ip) & mask, mask


def parse_time(s):
    """ISO-8601 time with UTC offset (e.g. 2018-11-03T10:00:00-03:00) or epoch seconds -> epoch seconds."""
    try:
        return float(s)
    except ValueError:
        return datetime.fromisoformat(s).timestamp()


def read_intervals(path):
    """CSV with columns family,start,end (end exclusive; ISO-8601 with UTC offset) -> [(family, t0, t1)]."""
    with open(path, newline='') as f:
        return [(r['family'], parse_time(r['start']), parse_time(r['end'])) for r in csv.DictReader(f)
                if r.get('family') and not r['family'].startswith('#')]


MAGIC = {b'\xd4\xc3\xb2\xa1': ('<', False), b'\xa1\xb2\xc3\xd4': ('>', False),
         b'\x4d\x3c\xb2\xa1': ('<', True), b'\xa1\xb2\x3c\x4d': ('>', True)}
COLS = (('ts', np.float64), ('src', np.uint32), ('dst', np.uint32), ('port', np.uint16),
        ('size', np.uint32), ('syn', bool), ('udp', bool))


def _open(path):
    return gzip.open(path, 'rb') if path.endswith('.gz') else open(path, 'rb')


def _header(f, path):
    gh = f.read(24)
    if len(gh) < 24 or gh[:4] not in MAGIC:
        raise ValueError(f"{path}: not a classic pcap file (pcapng is not supported; convert with editcap -F pcap)")
    e, nano = MAGIC[gh[:4]]
    return e, nano, struct.unpack_from(e + 'I', gh, 20)[0]


def expand_inputs(items):
    """files and/or directories -> list of capture files in chronological order (by first packet)."""
    files = []
    for it in items:
        if os.path.isdir(it):
            files += [os.path.join(it, x) for x in os.listdir(it) if os.path.isfile(os.path.join(it, x))]
        else:
            files.append(it)

    def first_ts(path):
        with _open(path) as f:
            e, nano, _ = _header(f, path)
            h = f.read(16)
            if len(h) < 16:
                return float('inf')
            s, fr = struct.unpack(e + 'II', h[:8])
            return s + fr / (1e9 if nano else 1e6)
    return sorted(files, key=first_ts)


def read_pcap(paths, max_packets=None, victim=None, chunk_bytes=64 << 20, max_seconds=None):
    """Stream one or more classic PCAP files (optionally .gz) chunk by chunk.
    Keeps IPv4 TCP/UDP packets (only those to `victim` if given: an int IPv4 address or a (network, mask)
    pair) in compact arrays, so memory grows with the kept packets, not with the file size.
    max_seconds: stop once a kept packet lies that many seconds after the first kept one (the chunk is
    finished, so the caller trims to the exact time)."""
    if isinstance(paths, str):
        paths = [paths]
    if victim is None:
        vnet = vmask = None
    elif isinstance(victim, tuple):
        vnet, vmask = victim
    else:
        vnet, vmask = int(victim), 0xFFFFFFFF
    out = {k: [] for k, _ in COLS}
    kept = 0
    t_first = None
    unp_I = struct.Struct('>I').unpack_from
    unp_HH = struct.Struct('>HH').unpack_from
    for path in paths:
        with _open(path) as f:
            e, nano, lt = _header(f, path)
            if lt not in (1, 101, 113):
                raise ValueError(f"{path}: unsupported link type {lt}")
            unp_h = struct.Struct(e + 'IIII').unpack_from
            div = 1e9 if nano else 1e6
            rest = b''
            while True:
                more = f.read(chunk_bytes)
                data = rest + more
                n, off = len(data), 0
                ts, src, dst, port, size, syn, udp = [], [], [], [], [], [], []
                while off + 16 <= n:
                    s, fr, incl, orig = unp_h(data, off)
                    if off + 16 + incl > n:
                        break                                  # record continues in the next chunk
                    p = off + 16; off = p + incl
                    if lt == 1:
                        if incl < 14: continue
                        et = (data[p + 12] << 8) | data[p + 13]; ip = p + 14
                        if et == 0x8100:
                            if incl < 18: continue
                            et = (data[p + 16] << 8) | data[p + 17]; ip = p + 18
                        if et != 0x0800: continue
                    elif lt == 101: ip = p
                    else:
                        if incl < 16 or ((data[p + 14] << 8) | data[p + 15]) != 0x0800: continue
                        ip = p + 16
                    if ip + 20 > off or (data[ip] >> 4) != 4: continue
                    ihl = (data[ip] & 15) * 4; proto = data[ip + 9]
                    if proto not in (6, 17): continue
                    tl = ip + ihl
                    if tl + 8 > off: continue
                    d_ip = unp_I(data, ip + 16)[0]
                    if vmask is not None and (d_ip & vmask) != vnet: continue
                    sp, dp = unp_HH(data, tl)
                    ts.append(s + fr / div); src.append(unp_I(data, ip + 12)[0]); dst.append(d_ip)
                    port.append(dp); size.append(orig)
                    syn.append(proto == 6 and tl + 14 <= off and (data[tl + 13] & 0x02) != 0); udp.append(proto == 17)
                for (k, dt), v in zip(COLS, (ts, src, dst, port, size, syn, udp)):
                    out[k].append(np.array(v, dt))
                kept += len(ts)
                rest = data[off:]
                if ts and t_first is None:
                    t_first = ts[0]
                late = max_seconds is not None and ts and ts[-1] - t_first >= max_seconds
                if not more or (max_packets and kept >= max_packets) or late:
                    break
        print(f"  {os.path.basename(path)}: {kept} packets kept so far", flush=True)
        if (max_packets and kept >= max_packets) or (max_seconds is not None and late):
            break
    P = {k: (np.concatenate(v) if v else np.array([], dt)) for (k, dt), v in zip(COLS, out.values())}
    if max_packets:
        P = {k: v[:max_packets] for k, v in P.items()}
    return P


def load_packets(files, victim_spec, cache=None, max_packets=None):
    """read_pcap with an optional .npz cache of the kept packets. A cache made with a wider victim
    filter is reused and narrowed in memory; a cache made with a narrower one is refused."""
    vnet, vmask = parse_victim(victim_spec) if victim_spec else (0, 0)
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        cnet, cmask = int(z['victim_net']), int(z['victim_mask'])
        if vmask < cmask or (vnet & cmask) != cnet:
            raise SystemExit(f"{cache} was made with a narrower --victim-ip filter; delete it or use another --cache")
        P = {k: z[k] for k, _ in COLS}
        if vmask != cmask:
            keep = (P['dst'] & np.uint32(vmask)) == np.uint32(vnet)
            P = {k: v[keep] for k, v in P.items()}
        print(f"{len(P['ts'])} packets loaded from cache {cache}")
    else:
        P = read_pcap(files, max_packets, victim=(vnet, vmask) if victim_spec else None)
        if cache:
            np.savez(cache, victim_net=np.int64(vnet), victim_mask=np.int64(vmask), **P)
            print(f"cache written: {cache}")
    if max_packets:
        P = {k: v[:max_packets] for k, v in P.items()}
    return P


def make_schedule(rng, start, end, kinds, length=None, gap=None, offset=None):
    """L.make_schedule with adjustable episode length, gap and first offset (inclusive ranges, in windows),
    for traces much shorter than the simulated periods; without arguments it is L.make_schedule."""
    if length is None and gap is None and offset is None:
        return L.make_schedule(rng, start, end, kinds)
    (l0, l1), (g0, g1), (o0, o1) = length or (40, 120), gap or (100, 260), offset or (20, 119)
    eps, t = [], start + int(rng.integers(o0, o1 + 1))
    while True:
        Ln = int(rng.integers(l0, l1 + 1))
        if t + Ln > end:
            break
        kind = kinds[int(rng.integers(0, len(kinds)))]
        inten = float(np.exp(rng.uniform(np.log(0.03), np.log(5.0))))
        eps.append((t, Ln, kind, inten))
        t += Ln + int(rng.integers(g0, g1 + 1))
    return eps


def build_windows(P):
    t0 = P['ts'].min()
    w = np.floor(P['ts'] - t0).astype(np.int64)
    order = np.argsort(w, kind='stable')
    w = w[order]
    ids, inv = np.unique(P['src'][order], return_inverse=True)
    arr = dict(src=inv.astype(np.int64), port=P['port'][order], size=P['size'][order],
               syn=P['syn'][order], udp=P['udp'][order], raw=P['src'][order])
    uw, start = np.unique(w, return_index=True)
    end = np.r_[start[1:], len(w)]
    wins = {int(t): slice(a, b) for t, a, b in zip(uw, start, end)}
    return wins, arr, len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcap', required=True, nargs='+',
                    help='one or more classic PCAP files (.gz allowed) or folders of them; read in time order')
    ap.add_argument('--mode', choices=['labelled', 'inject'], required=True)
    ap.add_argument('--attacker-ips', default='', help='comma-separated source IPs of attack packets (labelled mode)')
    ap.add_argument('--victim-ip', default='',
                    help='keep only packets to this destination IP or prefix (e.g. 192.168.50.0/24)')
    ap.add_argument('--intervals', default='',
                    help='labelled mode: CSV family,start,end of published attack intervals; a window is an attack '
                         'window of that family if it starts inside one, and attack packets are attacker-IP packets '
                         'in attack windows (without it: any window with an attacker packet is an attack window)')
    ap.add_argument('--audit-reference', nargs=2, metavar=('START', 'END'), default=None,
                    help='with --intervals: also label as attack (family of the nearest interval) every window outside '
                         'the intervals in which the attacker IPs sent more packets than in any window of this '
                         'attack-free reference period')
    ap.add_argument('--time-range', nargs=2, metavar=('START', 'END'), default=None,
                    help='evaluate only windows starting in [START, END) (ISO-8601 with UTC offset, or epoch s)')
    ap.add_argument('--after-end', default='',
                    help='also score the windows from END of --time-range to this time with the trained detectors '
                         '(alarm rates written to after_range.csv)')
    ap.add_argument('--cache', default='', help='.npz file holding the kept packets (written on the first run)')
    ap.add_argument('--episode-len', nargs=2, type=int, default=None, metavar=('MIN', 'MAX'),
                    help='inject mode: episode length in windows (default 40 120, as in the simulation)')
    ap.add_argument('--episode-gap', nargs=2, type=int, default=None, metavar=('MIN', 'MAX'),
                    help='inject mode: gap between episodes in windows (default 100 260)')
    ap.add_argument('--episode-offset', nargs=2, type=int, default=None, metavar=('MIN', 'MAX'),
                    help='inject mode: windows from the start of a period to its first episode (default 20 119)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--warmup', type=int, default=300, help='initial windows used only to fill the source history')
    ap.add_argument('--max-packets', type=int, default=None)
    ap.add_argument('--outdir', default='ext_results')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    files = expand_inputs(a.pcap) if not (a.cache and os.path.exists(a.cache)) else []
    if files:
        print(f"{len(files)} capture file(s)")
    P = load_packets(files, a.victim_ip, a.cache or None, a.max_packets)
    t_lo, t_hi, t_after = -np.inf, np.inf, None
    if a.time_range:
        t_lo, t_hi = parse_time(a.time_range[0]), parse_time(a.time_range[1])
        t_after = parse_time(a.after_end) if a.after_end else None
        keep = (P['ts'] >= t_lo) & (P['ts'] < (t_after if t_after else t_hi))
        P = {k: v[keep] for k, v in P.items()}
    print(f"{len(P['ts'])} packets read")
    wins, arr, n_ids = build_windows(P)
    T0 = float(P['ts'].min())
    keys_all = sorted(wins)
    keys = [k for k in keys_all if T0 + k < t_hi]             # evaluation period
    keys_after = [k for k in keys_all if T0 + k >= t_hi]      # optional later period (--after-end)
    print(f"{len(keys)} non-empty one-second windows, {n_ids} distinct sources"
          + (f"; {len(keys_after)} more windows after the evaluation period" if keys_after else ""))
    rng = np.random.default_rng(a.seed)
    att_ips = {ip_to_int(x) for x in a.attacker_ips.split(',') if x}
    intervals = read_intervals(a.intervals) if a.intervals else []
    if intervals and not att_ips:
        raise SystemExit("--intervals needs --attacker-ips (to mark the attack packets for the closed loop)")
    fam_of, audit_n, audited = {}, None, 0
    if intervals:
        is_att = np.isin(arr['raw'], list(att_ips))
        n_att = {k: int(is_att[wins[k]].sum()) for k in keys + keys_after}
        for k in keys + keys_after:
            fam_of[k] = next((f for (f, s0, s1) in intervals if s0 <= T0 + k < s1), None)
        if a.audit_reference:
            r0, r1 = parse_time(a.audit_reference[0]), parse_time(a.audit_reference[1])
            ref = [n_att[k] for k in keys if r0 <= T0 + k < r1 and fam_of[k] is None]
            audit_n = max(ref) if ref else 0
            dist = lambda t, s0, s1: 0.0 if s0 <= t < s1 else min(abs(t - s0), abs(t - s1))
            for k in keys + keys_after:
                if fam_of[k] is None and n_att[k] > audit_n:
                    fam_of[k] = min(intervals, key=lambda iv: dist(T0 + k, iv[1], iv[2]))[0]
                    audited += 1
            print(f"audit: reference maximum {audit_n} attacker packets per window ({len(ref)} reference windows); "
                  f"{audited} windows outside the intervals relabelled as attack")

    # ---- assemble per-window packets (src id, port, size, syn, udp, atk flag)
    n_win = len(keys)
    W0 = a.warmup
    split = W0 + int(0.6 * (n_win - W0))
    g = L.Gen(rng)
    state = SimpleNamespace(last_seen=np.full(n_ids + L.ID_SPACE, -10**6, dtype=np.int32))
    med_pps = float(np.median([wins[k].stop - wins[k].start for k in keys]))
    L.BASE_PPS = med_pps                      # attack intensity is relative to this trace's baseline
    ev = {}
    if a.mode == 'inject':
        # episode schedule over window ordinal positions, train without pulse, test with pulse
        pos = {k: i for i, k in enumerate(keys)}
        sch = dict(length=a.episode_len, gap=a.episode_gap, offset=a.episode_offset)
        tr_eps = make_schedule(rng, W0, split, ['syn', 'udp', 'http'], **sch)
        te_eps = make_schedule(rng, split, n_win, ['syn', 'udp', 'http', 'pulse'], **sch)
        print(f"injected episodes: train {[(k, n) for (_, n, k, _) in tr_eps]}, test {[(k, n) for (_, n, k, _) in te_eps]}")
        for (s, Ln, kind, inten) in tr_eps + te_eps:
            st = g.episode_state(kind)
            for i in range(s, s + Ln):
                ev[i] = (kind, s, inten, st)
    X, y, typ, pks, npk, n_att_ip = [], [], [], [], [], []
    for i, k in enumerate(keys + keys_after):
        sl = wins[k]
        src, port, size, syn, udp = arr['src'][sl], arr['port'][sl], arr['size'][sl], arr['syn'][sl], arr['udp'][sl]
        atk = np.zeros(len(src), bool); label, ty = 0, 'normal'
        if att_ips:
            n_att_ip.append(int(np.isin(arr['raw'][sl], list(att_ips)).sum()))
        if a.mode == 'labelled' and intervals:
            fam = fam_of[k]
            if fam is not None:
                atk = np.isin(arr['raw'][sl], list(att_ips)); label, ty = 1, fam
        elif a.mode == 'labelled' and att_ips:
            atk = np.isin(arr['raw'][sl], list(att_ips))
            if atk.any(): label, ty = 1, 'attack'
        if a.mode == 'inject' and i in ev:
            kind, s0, inten, st = ev[i]
            at = g.attack(kind, i, s0, inten, st)
            if at is not None:
                src = np.concatenate([src, at[0].astype(np.int64) + n_ids]); port = np.concatenate([port, at[1]])
                size = np.concatenate([size, at[2]]); syn = np.concatenate([syn, at[3]]); udp = np.concatenate([udp, at[4]])
                atk = np.concatenate([atk, np.ones(len(at[0]), bool)]); label, ty = 1, kind
        X.append(L.featurize(state, k, (src, port, size, syn, udp)))
        y.append(label); typ.append(ty); npk.append((len(src), int(atk.sum())))
        if i < n_win:
            pks.append((src.astype(np.int32), atk))
    X, y, typ = np.array(X), np.array(y), np.array(typ)
    Xaf, yaf, typ_all = X[n_win:], y[n_win:], typ
    X, y, typ = X[:n_win], y[:n_win], typ[:n_win]
    if a.mode == 'labelled' and y[split - 1] == 1 and y[split] == 1:
        # as in the simulation, an attack episode may not cross the train/test boundary:
        # move the split forward to the first normal window after the episode
        s_old = split
        while split < n_win and y[split] == 1:
            split += 1
        print(f"split moved from window {s_old} to {split} so that no attack episode crosses it")
    Xtr, ytr, Xte, yte, tte = X[W0:split], y[W0:split], X[split:], y[split:], typ[split:]
    print(f"warm-up {W0} windows, train windows {split - W0} (attack {int(ytr.sum())}), test windows {n_win - split} (attack {int(yte.sum())})")
    if ytr.sum() == 0 or yte.sum() == 0:
        raise SystemExit("train or test period without attack windows: cannot evaluate")
    if a.mode == 'labelled':
        # the paper's baseline is legitimate traffic: in a labelled capture the policy parameters are scaled
        # to the median packet rate of the normal training windows, not of all windows
        n_tr = np.array([npk[i][0] for i in range(W0, split)])
        base_pps = float(np.median(n_tr[ytr == 0]))
    else:
        base_pps = med_pps
    fams = [str(f) for f in dict.fromkeys(typ[y == 1])]
    print("attack windows per family: train", {f: int(((typ[W0:split] == f) & (ytr == 1)).sum()) for f in fams},
          "test", {f: int(((tte == f) & (yte == 1)).sum()) for f in fams})

    dets = dict(D1=L.RobustZ().fit(Xtr, ytr), D2=L.IForest(a.seed).fit(Xtr, ytr),
                D3=L.RForest(a.seed).fit(Xtr, ytr), D4=L.AutoEnc(a.seed).fit(Xtr, ytr))
    rows, al = [], {}
    for k, d in dets.items():
        r, alarm = L.detection_row(d, Xte, yte, tte)
        if intervals:
            for f in fams:
                m = (tte == f) & (yte == 1)
                r['rec_' + f] = alarm[m].mean() if m.any() else np.nan
        r['det'] = k; rows.append(r); al[k] = alarm
    pd.DataFrame(rows).to_csv(f"{a.outdir}/e1_external.csv", index=False)
    print(pd.DataFrame(rows)[['det', 'precision', 'recall', 'f1', 'fpr', 'auc']].round(3).to_string(index=False))
    if intervals:
        print(pd.DataFrame(rows)[['det'] + [c for c in rows[0] if c.startswith('rec_') and c[4:] in fams]].round(3).to_string(index=False))

    # ---- per-window record (for plots and checks)
    per = ['warmup'] * W0 + ['train'] * (split - W0) + ['test'] * (n_win - split) + ['after'] * len(keys_after)
    Wd = pd.DataFrame(dict(t=[T0 + k for k in keys + keys_after], period=per,
                           label=np.r_[y, yaf], family=typ_all,
                           packets=[p for p, _ in npk], attack_packets=[q for _, q in npk]))
    if att_ips:
        Wd['attacker_ip_packets'] = n_att_ip
    for k, d in dets.items():
        sc = np.full(len(Wd), np.nan); sc[split:] = (d.score(np.r_[Xte, Xaf] if len(Xaf) else Xte) > d.tau)
        Wd['alarm_' + k] = sc
    Wd.to_csv(f"{a.outdir}/windows_external.csv", index=False)
    np.savez_compressed(f"{a.outdir}/features_external.npz", X=np.r_[X, Xaf] if len(Xaf) else X, y=np.r_[y, yaf],
                        family=np.r_[typ, typ_all[n_win:]].astype(str), warmup=W0, split=split, n_eval=n_win)
    if len(Xaf):
        ra = [dict(det=k, windows=len(Xaf), alarm_rate=float((d.score(Xaf) > d.tau).mean()),
                   alarm_rate_label0=float((d.score(Xaf[yaf == 0]) > d.tau).mean()) if (yaf == 0).any() else np.nan,
                   alarm_rate_label1=float((d.score(Xaf[yaf == 1]) > d.tau).mean()) if (yaf == 1).any() else np.nan)
              for k, d in dets.items()]
        pd.DataFrame(ra).to_csv(f"{a.outdir}/after_range.csv", index=False)
        print("after the evaluation period:\n" + pd.DataFrame(ra).round(4).to_string(index=False))

    # ---- E3 closed loop over the test period
    runs, start = [], None
    for i, v_ in enumerate(yte):
        if v_ == 1 and start is None: start = i
        if v_ == 0 and start is not None: runs.append((split + start, i - start, 'attack', 0.0)); start = None
    if start is not None: runs.append((split + start, len(yte) - start, 'attack', 0.0))
    # known-source history needs the id range of this trace
    L.ID_SPACE = n_ids + 10**6
    L.CAP_C = 1.5 * base_pps                   # policy parameters scale with the trace's baseline rate
    L.BUDGET_B = max(1, int(round(0.05 * base_pps)))
    print(f"policy parameters: C = {L.CAP_C:.0f}, B = {L.BUDGET_B}")
    lc = [np.unique(s_[~a_], return_counts=True)[1] for (s_, a_), yy in zip(pks[W0:split], ytr) if yy == 0 and (~a_).any()]
    Lcap = float(np.ceil(np.quantile(np.concatenate(lc), 0.999)))
    cl = L.closed_loop(a.seed, al, yte, tte, pks[split:], runs, split, Lcap)
    C = pd.DataFrame(cl); C.to_csv(f"{a.outdir}/e3_external.csv", index=False)
    print(C.pivot(index='cfg', columns='policy', values='attack_pass').round(3).to_string())
    print(C.pivot(index='cfg', columns='policy', values='legit_loss_total').round(3).to_string())
    meta = dict(packets=int(len(P['ts'])), windows=n_win, median_pps=med_pps, L_per_source=Lcap, cap_C=L.CAP_C,
                budget_B=L.BUDGET_B)
    if a.mode == 'labelled':
        meta.update(baseline_pps_normal_train=base_pps, t_first=T0, split_time=T0 + keys[split],
                    t_last=T0 + keys[-1], train_attack_windows=int(ytr.sum()), test_attack_windows=int(yte.sum()),
                    train_windows=int(split - W0), test_windows=int(n_win - split), distinct_sources=int(n_ids),
                    after_windows=len(keys_after), victim=a.victim_ip, attacker_ips=a.attacker_ips,
                    intervals=a.intervals, time_range=a.time_range, after_end=a.after_end or None,
                    audit_reference=a.audit_reference, audit_max_attacker_packets=audit_n, audit_relabelled=audited)
    else:
        meta.update(t_first=T0, t_last=T0 + keys[-1], victim=a.victim_ip, distinct_sources=int(n_ids),
                    train_windows=int(split - W0), test_windows=int(n_win - split),
                    train_attack_windows=int(ytr.sum()), test_attack_windows=int(yte.sum()),
                    episodes_train=[[int(s), int(n), k, float(v)] for (s, n, k, v) in tr_eps],
                    episodes_test=[[int(s), int(n), k, float(v)] for (s, n, k, v) in te_eps],
                    episode_len=a.episode_len, episode_gap=a.episode_gap, episode_offset=a.episode_offset)
    json.dump(meta, open(f"{a.outdir}/meta_external.json", 'w'))


if __name__ == '__main__':
    main()
