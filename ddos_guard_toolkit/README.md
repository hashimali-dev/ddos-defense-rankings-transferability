# Practical DDoS defense toolkit (companion to the paper)

Defensive tools built from the paper's findings. Nothing here sends traffic or changes
your firewall on its own: the detector reads captures and writes reports/rule files;
a human loads them.

## Contents
| File | Purpose |
|---|---|
| `ddos_guard.py` | Passive detector for real traffic (pcap / CSV / passive live sniff): learns a baseline, raises alerts, classifies them, and writes mitigation advice and a dry-run nftables file |
| `deploy/nftables-ddos.nft` | Rate-limiting ruleset: invalid-state drop, blocklist, per-source SYN/UDP limits, ICMP limit, optional history-based admission |
| `deploy/nftables-history-arm.nft`, `...-disarm.nft` | Switch history-based admission on/off on demand |
| `deploy/sysctl-ddos-hardening.conf` | Kernel hardening: SYN cookies, reverse-path filtering, ICMP/redirect hygiene |
| `deploy/nginx-ddos.conf` | Application-layer request/connection limits and slow-request timeouts |
| `make_demo_data.py`, `evaluate_demo.py`, `benchmark_guard.py` | Synthetic test data, scoring against ground truth, multi-seed check |
| `test_guard.py` | Unit tests (`python -m unittest -v test_guard`) |
| `ddos_lab.py` | The paper's simulator (needed by `make_demo_data.py`) |

Requirements: Python 3.9+, numpy, pandas. `scapy` only for `live`. `nft`/`nginx` only to load or check the configs.

## 1. Try it on synthetic data (2 minutes)
    python make_demo_data.py --outdir demo_data
    python ddos_guard.py baseline --input demo_data/baseline.csv --model demo_data/model.json
    python ddos_guard.py detect --input demo_data/test.csv --model demo_data/model.json \
        --report demo_data/alerts.json --emit-nft demo_data/rules.nft
    python evaluate_demo.py --alerts demo_data/alerts.json --labels demo_data/labels.json

## 2. Use it on your own traffic
1. **Capture NORMAL traffic** for the baseline, at least a day and including your usual peaks and any
   legitimate surges (otherwise they will look like attacks). Classic pcap works directly
   (`tcpdump -i eth0 -w normal.pcap ip`); for pcapng use `editcap -F pcap in.pcapng out.pcap`.
   Alternatively export CSV with columns `ts,src,dport,size,syn,udp` from your flow collector.
2. **Learn the model:** `python ddos_guard.py baseline --input normal.pcap --model model.json`
   (prints `per_source_limit`: use a small multiple of it for the per-source rates in the nft file).
3. **Score a capture:** `python ddos_guard.py detect --input suspect.pcap --model model.json --report alerts.json --emit-nft rules.nft`
4. **Live (passive):** `sudo python ddos_guard.py live --iface eth0 --model model.json` (needs scapy).

## 3. Playbook: from alert to action
| Alert class hint | What it usually is | Recommended action (paper evidence) |
|---|---|---|
| `syn-flood-like` | Spoofed-source SYN flood | SYN cookies (sysctl file) + arm history admission; per-source blocking is useless (simulation: 100% passed); ask upstream for filtering |
| `reflection-amplification-like` | Large UDP from few reflectors | Load the emitted blocklist entries / per-source UDP limit (simulation: 24% passed); ask upstream to filter the abused protocol |
| `port-spread-or-pulsing-like` | Carpet bombing / pulsing | Per-source limits, consider history admission |
| `new-sources-surge ... needs review` | Botnet HTTP flood **or** legitimate flash crowd | Do not arm history admission blindly (simulation: ~32% of a legitimate surge blocked); use application-layer controls (`nginx-ddos.conf`, bot management, CDN) |
| `unclassified` | Anything else | Inspect the dominant feature and top sources |

## 4. Deploying the rules (always in staging first, with console access)
    sudo cp deploy/sysctl-ddos-hardening.conf /etc/sysctl.d/90-ddos-hardening.conf && sudo sysctl --system
    sudo nft -c -f deploy/nftables-ddos.nft          # syntax check only
    sudo nft -f deploy/nftables-ddos.nft             # load
    sudo nft -f rules.nft                             # review, then load guard-emitted entries
    sudo nft -f deploy/nftables-history-arm.nft      # only for spoofed floods
    sudo nft -f deploy/nftables-history-disarm.nft   # disarm afterwards
    sudo nft delete table inet ddosguard             # remove everything

Populate the allowlist for history admission with `ddos_guard.py detect ... --with-known`.

## 5. What was and was not verified
| Verified in this project | Not verified |
|---|---|
| 7 unit tests pass (pcap parser on hand-built packets, alert logic, end-to-end, nft emission) | Live mode (`scapy` sniffing): code written, not run |
| Benchmark on 12 held-out synthetic seeds (see `benchmark_results.txt`) | Any real production or public-dataset traffic |
| `nft -c` accepts the ruleset, the arm/disarm files, and guard-emitted files; rejects a broken file | Actually loading the rules into a kernel, or their effect under real load |
| `nginx -t` accepts the nginx snippet | pcapng input (rejected with a clear error), IPv6 traffic (ignored by the detector) |
| pcap reader speed ~380,000 packets/s (200k-packet fixture) | Performance on multi-gigabyte captures |

## 6. Known limitations
- **Legitimate flash crowds raise alerts** (8 of 8 in the benchmark). The tool labels them "needs review"; it cannot tell them from a botnet HTTP flood without extra context.
- Thresholds are learned from your baseline: a short or unrepresentative baseline gives a poor model.
- Class hints are heuristics tuned on one synthetic seed and checked on 12 others. On ten REAL anonymised attack captures (github.com/StopDDoS/packet-captures, overlaid on a synthetic background) they matched the attack family in only 12% of cases, so do not rely on them: use the alert, the top sources and your own judgement.
- Detection of real attacks in that hybrid test was easy (100% of episodes) only because the synthetic benign background is very regular; expect more false alarms and misses on real production traffic, and always learn the baseline from your own normal traffic.
- Synthetic data are a simplification (for example the generator sometimes sets a SYN flag on UDP packets).
- IPv4 only. The blocklist suggestions are only for sources that really send many packets; never block spoofed-source floods by address (it can block the victims whose addresses were forged).
