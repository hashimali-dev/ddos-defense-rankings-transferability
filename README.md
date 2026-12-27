# Transferability of DDoS Defense Rankings from Simulation to Real Traffic

Code, results, and supplementary material of the paper
"Transferability of DDoS Defense Rankings from Simulation to Real Traffic: A Closed-Loop Evaluation of Detection and Mitigation".

The laboratory is for defensive research. It sends no traffic on any network: everything runs in memory or reads a capture file.

## Contents

| Path | Purpose |
|---|---|
| `ddos_lab.py` | Simulator, detectors D1-D4, open-loop mitigation (E2), closed loop (E3), feature ablation (A1), class coverage (A2), inference cost (L1) |
| `ddos_lab_ext.py` | Threshold sensitivity and tuning (T1), sequence detectors D5 (LSTM) and D6 (1D-CNN), adaptive attacker (A3) |
| `ext_validation.py` | External validation (E4) on pcap files, modes `labelled` and `inject` |
| `results/` | Per-seed and summary results of the simulation (seeds 0-19) |
| `e4/` | Scripts, attack intervals, and summaries for CIC-DDoS2019 and MAWI; `per_run_outputs.zip` holds the output of every run |
| `tools/` | Statistical tests, summaries, and figures |
| `tests/make_test_pcap.py` | Writes a small synthetic capture for testing `ext_validation.py` |
| `ddos_guard_toolkit/` | Practical detection toolkit with its own README (Supplementary Section S7) |
| `Supplementary_Material.pdf` | Supplementary Material (Sections S1-S7) |

## Simulation

    pip install -r requirements.txt
    python ddos_lab.py --seeds 20 --outdir results
    python ddos_lab.py --a2-only --seeds 20 --outdir results
    python ddos_lab_ext.py --seeds 20 --workers 10 --outdir results
    python tools/summarize_ext.py results
    python tools/stats_v4.py results results/stats_v4.json
    mkdir figures
    python tools/make_figs_ijies.py results figures

These commands overwrite the files in `results/`; use another `--outdir` to keep the published ones.

## External validation

The captures are not redistributed here.

1. **CIC-DDoS2019.** Get the testing-day captures (`PCAP-03-11.zip`) from the
   [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ddos-2019.html), unzip them into
   `data/PCAP-03-11`, and run `sh e4/run_e4.sh`.
2. **MAWI.** Get `202501141400.pcap.gz`, `202501151400.pcap.gz`, and `202501161400.pcap.gz` from
   [samplepoint-F](https://mawi.wide.ad.jp/mawi/samplepoint-F/2025/), put them in `data/MAWI`, and run `sh e4/run_mawi.sh`.

To work from the stored runs instead, unzip `e4/per_run_outputs.zip` inside `e4/`. Then `python e4/summarize_e4.py`
rebuilds `e4/e4_summary.json`. `python e4/summarize_mawi.py` also needs the packet caches `data/mawi_<day>.npz`,
which `run_mawi.sh` writes.

`e4/intervals_published.csv` holds the attack times of the dataset page. `e4/intervals_audited.csv` ends the SYN interval
when the flood ends in the capture (11:37 instead of 17:35).

## Where each result comes from

| Paper | File |
|---|---|
| Tables 6-7, Figure 1 | `results/detection_per_seed.csv` |
| Table 8 | `results/stats_v4.json` |
| Table 9 | `results/a2_class_coverage.csv` |
| Tables 10-11, Figure 2 | `results/e2_per_episode.csv` |
| Tables 12-13 | `results/closed_loop_per_seed.csv` |
| Tables 14-15 | `results/a3_adaptive_per_seed.csv` |
| Tables 16-18 | `e4/e4_summary.json` |
| Tables 19-20 | `e4/mawi_summary.json` |
| Table S1 | `results/tuning_per_seed.csv` |
| Table S2 | `results/threshold_sensitivity.csv` |
| Table S3 | `results/closed_loop_ext_per_seed.csv` |
| Table S4 | `results/ablation_per_seed.csv`, `results/feature_importance.csv` |
| Table S5 | `results/latency_ext.json` |
