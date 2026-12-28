#!/usr/bin/env python3
"""Sensitivity of the MAWI closed loop (Section 5.8) to the initial source history.

Repeats the 30 closed-loop runs with the alarms recorded in e4/per_run_outputs.zip and the packet caches
data/mawi_<day>.npz written by e4/run_mawi.sh. No detector is retrained. Variants:
  published       history empty at the start of the test period; oracle re-armed in every pulse burst
  filled          history filled from the non-attack windows among the 300 before the test period
  episode_oracle  as published, but the oracle stays active over whole scheduled episodes
The published variant must reproduce the recorded e3_external.csv; the script stops otherwise.
Usage: python e4/mawi_history_sensitivity.py [--data data] [--workers 6]
"""
import argparse, contextlib, io, json, os, sys, tempfile, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def run(job):
    day, seed, data = job
    import ddos_lab as L, ext_validation as V
    z = zipfile.ZipFile(os.path.join(HERE, "per_run_outputs.zip")); d = f"mawi/{day}/seed{seed}"
    rec = pd.read_csv(io.BytesIO(z.read(d + "/windows_external.csv"))); rec = rec[rec.period == "test"]
    pub = pd.read_csv(io.BytesIO(z.read(d + "/e3_external.csv")))
    meta = json.loads(z.read(d + "/meta_external.json"))

    class Recorded:                                   # stands in for a trained detector
        tau = 0.5
        def __init__(self, name): self.name = name
        def fit(self, X, y): return self
        def score(self, X): return np.zeros(len(X))
    L.RobustZ = lambda: Recorded("D1"); L.IForest = lambda s: Recorded("D2")
    L.RForest = lambda s: Recorded("D3"); L.AutoEnc = lambda s: Recorded("D4")
    L.detection_row = lambda det, X, y, t: (dict(precision=0, recall=0, f1=0, fpr=0, auc=0),
                                            rec["alarm_" + det.name].values.astype(int))
    loop, empty, out = L.closed_loop, L.Mitigator.__init__, []

    def closed_loop(sd, al, y, typ, pks, bursts, t0, cap):
        f = sys._getframe(1).f_locals                 # packets and schedule of ext_validation.main
        assert (rec.label.values == y).all() and [int(p[1].sum()) for p in pks] == list(rec.attack_packets)

        def filled(self, rng, policy, Lcap):
            empty(self, rng, policy, Lcap)
            for i in range(t0 - 300, t0):
                if f["y"][i] == 0: self.clean[f["pks"][i][0]] = i
        for name, init, eps in (("published", empty, bursts), ("filled", filled, bursts),
                                ("episode_oracle", empty, f["te_eps"])):
            L.Mitigator.__init__ = init
            out.extend(dict(r, day=day, variant=name) for r in loop(sd, al, y, typ, pks, eps, t0, cap))
        return out[:len(pub)]
    L.closed_loop = closed_loop
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        sys.argv = ["ext_validation.py", "--pcap", "none", "--mode", "inject", "--victim-ip", meta["victim"],
                    "--cache", os.path.join(data, f"mawi_{day}.npz"), "--episode-len", "20", "60",
                    "--episode-gap", "30", "90", "--episode-offset", "10", "40", "--seed", str(seed), "--outdir", tmp]
        V.main()
    m = pd.DataFrame(out[:len(pub)]).merge(pub, on=["seed", "policy", "cfg"], suffixes=("", "_rec"))
    for c in ("attack_pass", "legit_loss_total"):
        assert len(m) == len(pub) and np.allclose(m[c], m[c + "_rec"], atol=1e-9), f"{d}: {c} not reproduced"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for day in (14, 15, 16):
        if not os.path.exists(os.path.join(a.data, f"mawi_{day}.npz")):
            raise SystemExit(f"missing cache mawi_{day}.npz in {a.data}: run e4/run_mawi.sh first")
    jobs = [(day, s, os.path.abspath(a.data)) for day in (14, 15, 16) for s in range(10)]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        R = pd.DataFrame([r for rows in ex.map(run, jobs) for r in rows])
    R.to_csv(os.path.join(HERE, "mawi_history_sensitivity.csv"), index=False)
    H = R[R.policy == "history"]
    print((100 * H.groupby(["cfg", "variant"])[["attack_pass", "legit_loss_total"]].mean()).round(1).to_string())
    print((100 * H[H.variant == "filled"].groupby(["cfg", "day"]).legit_loss_total.mean()).unstack().round(1).to_string())
