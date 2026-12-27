#!/bin/sh
# Experiment E4 on the CIC-DDoS2019 testing day (PCAP-03-11.zip, 146 capture files, 29 GB, 3 Nov 2018).
# Unzip PCAP-03-11.zip into data/PCAP-03-11 first. Times are local (ADT, UTC-3).
#  intervals_published.csv : attack times of the dataset page (to the minute, both ends inclusive)
#  intervals_audited.csv   : the same, with the SYN interval ended when the SYN flood ends in the capture
#                            (11:37) instead of at 17:35
#  --audit-reference       : also labels as attack every window outside the intervals in which 172.16.0.5 sent
#                            more packets than in any second of the attack-free period 09:18-09:43 (16 packets)
# The first run reads the captures (about 7 min) and writes the packet cache; later runs reuse it.
cd "$(dirname "$0")/.."
COMMON="--pcap data/PCAP-03-11 --mode labelled --attacker-ips 172.16.0.5 --cache data/cic0311_net50.npz
        --time-range 2018-11-03T09:00:00-03:00 2018-11-03T11:48:00-03:00 --after-end 2018-11-03T17:40:00-03:00"
AUDIT="--intervals e4/intervals_audited.csv --audit-reference 2018-11-03T09:00:00-03:00 2018-11-03T09:43:00-03:00"
# main: inbound traffic of the victim network, audited labels, seeds 0-4
for s in 0 1 2 3 4; do
  python ext_validation.py $COMMON --victim-ip 192.168.50.0/24 $AUDIT --seed $s --outdir e4/main/seed$s
done
# published labels (no audit)
python ext_validation.py $COMMON --victim-ip 192.168.50.0/24 --intervals e4/intervals_published.csv --outdir e4/published
# attacked server only
python ext_validation.py $COMMON --victim-ip 192.168.50.4 $AUDIT --outdir e4/server_only
