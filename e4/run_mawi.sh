#!/bin/sh
# Experiment E4, mode (ii): synthetic attacks injected into MAWI backbone traces (samplepoint-F, 2025-01-14/15/16,
# 14:00-14:15 JST, from https://mawi.wide.ad.jp/mawi/samplepoint-F/2025/). Put the .pcap.gz files in data/MAWI.
# For each trace the victim is the IPv4 destination with the most distinct sources in the first 60 seconds
# (e4/mawi_pick_victim.py; this lies inside the 300-window warm-up). Episodes are shortened to fit the 900-second
# traces (length 20-60 windows, gaps 30-90, first episode 10-40 windows into a period); attack types,
# intensities (0.03-5 x the trace's median rate), the pulse family held out of training, the 60/40 split,
# detectors, and policies are those of the simulation. Ten seeds (injection schedules) per trace.
# The first run of a trace reads it once (10-20 min) and writes a packet cache; later runs reuse it.
cd "$(dirname "$0")/.."
for day in 14 15 16; do
  f=data/MAWI/202501${day}1400.pcap.gz
  v=$(python e4/mawi_pick_victim.py "$f" 60 | sed -n 's/^victim: //p')
  echo "trace $day: victim $v"
  for s in 0 1 2 3 4 5 6 7 8 9; do
    python ext_validation.py --pcap "$f" --mode inject --victim-ip "$v" --cache "data/mawi_${day}.npz" \
      --episode-len 20 60 --episode-gap 30 90 --episode-offset 10 40 --seed $s --outdir "e4/mawi/$day/seed$s"
  done
done
