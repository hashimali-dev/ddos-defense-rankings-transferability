#!/usr/bin/env python3
"""Aggregate the E4 runs on CIC-DDoS2019 (e4/run_e4.sh) into e4/e4_summary.json.
Also evaluates, on the stored window features, a robust z-score whose scale falls back to the mean absolute
deviation when the MAD is zero (sensitivity check for D1; Iglewicz and Hoaglin's modified z-score)."""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ddos_lab as L

E1 = ["precision", "recall", "f1", "fpr", "auc", "rec_UDP-Lag", "rec_SYN"]
POL = ["global_cap", "per_source", "history", "history+per_source"]
CFG = ["oracle_d3", "D1", "D2", "D3", "D4"]
ms = lambda v: [float(np.mean(v)), float(np.std(v))]


def run(d):
    e1 = pd.read_csv(f"{d}/e1_external.csv").set_index("det")
    e3 = pd.read_csv(f"{d}/e3_external.csv")
    af = pd.read_csv(f"{d}/after_range.csv").set_index("det") if os.path.exists(f"{d}/after_range.csv") else None
    meta = json.load(open(f"{d}/meta_external.json"))
    return e1, e3, af, meta


def summarize(dirs):
    R = [run(d) for d in dirs]
    out = dict(e1={}, after={}, e3={}, meta=R[0][3], seeds=len(dirs))
    for det in ["D1", "D2", "D3", "D4"]:
        out["e1"][det] = {m: ms([r[0].loc[det, m] for r in R]) for m in E1 if m in R[0][0].columns}
        if R[0][2] is not None:
            out["after"][det] = {m: ms([r[2].loc[det, m] for r in R]) for m in ("alarm_rate", "alarm_rate_label0")}
    for p in POL:
        for c in CFG:
            rows = [r[1][(r[1].policy == p) & (r[1].cfg == c)].iloc[0] for r in R]
            out["e3"][f"{p}|{c}"] = {m: ms([x[m] for x in rows]) for m in
                                     ("attack_pass", "legit_loss_total", "legit_loss_normal", "false_active_frac",
                                      "ep_mitigated", "e2e_delay_median")}
    return out


class RobustZMeanAD(L.RobustZ):
    """D1 with the scale of a feature taken as 1.2533 x mean absolute deviation where its MAD is zero."""
    def fit(self, X, y):
        Xn = X[y == 0][:, [L.FEATS.index(f) for f in L.D1_FEATS]]
        self.m = np.median(Xn, 0)
        mad = np.median(np.abs(Xn - self.m), 0)
        meanad = np.mean(np.abs(Xn - self.m), 0)
        self.s = np.where(mad > 0, 1.4826 * mad, 1.2533 * meanad) + 1e-9
        self.tau = np.quantile(self.score(X[y == 0]), 0.99)
        return self


def d1_check(d):
    z = np.load(f"{d}/features_external.npz")
    X, y, fam, W0, sp, ne = z["X"], z["y"], z["family"], int(z["warmup"]), int(z["split"]), int(z["n_eval"])
    Xtr, ytr, Xte, yte, fte = X[W0:sp], y[W0:sp], X[sp:ne], y[sp:ne], fam[sp:ne]
    res = {}
    for name, det in (("D1", L.RobustZ()), ("D1_meanad", RobustZMeanAD())):
        det.fit(Xtr, ytr)
        r, a = L.detection_row(det, Xte, yte, fte)
        r = {k: float(v) for k, v in r.items() if not (isinstance(v, float) and np.isnan(v))}
        for f in ("UDP-Lag", "SYN"):
            m = (fte == f) & (yte == 1)
            r["rec_" + f] = float(a[m].mean())
        Xa, ya = X[ne:], y[ne:]
        r["after_alarm_rate_label0"] = float((det.score(Xa[ya == 0]) > det.tau).mean())
        Xn = Xtr[ytr == 0][:, [L.FEATS.index(f) for f in L.D1_FEATS]]
        r["zero_mad_features"] = [f for f, v in zip(L.D1_FEATS, np.median(np.abs(Xn - np.median(Xn, 0)), 0)) if v == 0]
        r["tau"] = float(det.tau)
        res[name] = r
    return res


def data_facts(d):
    W = pd.read_csv(f"{d}/windows_external.csv")
    ev = W[W.period != "after"]
    te = W[W.period == "test"]
    legit = te.packets - te.attack_packets
    out = dict(
        eval_packets=int(ev.packets.sum()),
        eval_attacker_packets=int(ev.attacker_ip_packets.sum()),
        eval_attack_packets=int(ev.attack_packets.sum()),
        attacker_packets_in_normal_windows=int(ev.attacker_ip_packets[ev.label == 0].sum()),
        normal_window_pps_median=float(ev.packets[ev.label == 0].median()),
        attack_window_pps_median=float(ev.packets[ev.label == 1].median()),
        flood_pps_max=int(ev.packets.max()),
        test_legit_packets=int(legit.sum()),
        test_legit_share_in_attack_windows=float(legit[te.label == 1].sum() / legit.sum()),
        after_windows=int((W.period == "after").sum()),
        after_attacker_packets_per_window_median=float(W.attacker_ip_packets[W.period == "after"].median()),
        windows_by_family={p: W[(W.period == p) & (W.label == 1)].family.value_counts().to_dict() for p in ("train", "test")},
    )
    t = pd.to_datetime(W.t, unit="s") - pd.Timedelta(hours=3)
    for p in ("warmup", "train", "test", "after"):
        out[f"{p}_from"] = str(t[W.period == p].min())[11:19]; out[f"{p}_to"] = str(t[W.period == p].max())[11:19]
    hm = t.dt.strftime("%H:%M:%S")
    seg = {"pre_attack": (hm < "09:43:00"), "PortMap": (hm >= "09:43:00") & (hm < "09:52:00"),
           "UDP-Lag": (hm >= "11:14:00") & (hm < "11:25:00"), "after": (W.period == "after")}
    out["attacker_pps"] = {k: dict(zip(("p50", "p90", "max"), np.percentile(W.attacker_ip_packets[m], [50, 90, 100]).tolist()))
                           for k, m in seg.items()}
    syn = (hm >= "11:28:00") & (hm < "11:38:00") & (W.attacker_ip_packets > 1000)
    out["syn_flood_from"], out["syn_flood_to"] = hm[syn].min(), hm[syn].max()
    iv = pd.read_csv(f"{HERE}/intervals_published.csv")
    ts = lambda s: pd.Timestamp(s).timestamp()
    inside = np.zeros(len(W), bool)
    for _, r in iv.iterrows():
        inside |= (W.t >= ts(r.start)) & (W.t < ts(r.end) if r.family != "SYN" else W.t < ts("2018-11-03T11:38:00-03:00"))
    ex = (W.period != "after") & ~inside & (W.attacker_ip_packets > out["attacker_pps"]["pre_attack"]["max"])
    out["audited_eval_windows"] = int(ex.sum())
    out["audited_after_windows"] = int(((W.period == "after") & (W.label == 1)).sum())
    big = (W.period != "after") & ~inside & (W.attacker_ip_packets > 1000)
    out["outside_published_over_1000pps"] = dict(windows=int(big.sum()), max_pps=int(W.attacker_ip_packets[big].max()))
    return out


if __name__ == "__main__":
    S = dict(main=summarize([f"{HERE}/main/seed{s}" for s in range(5)]),
             published=summarize([f"{HERE}/published"]),
             server_only=summarize([f"{HERE}/server_only"]),
             d1_check=dict(main=d1_check(f"{HERE}/main/seed0"), server_only=d1_check(f"{HERE}/server_only")),
             facts=dict(main=data_facts(f"{HERE}/main/seed0"), server_only=data_facts(f"{HERE}/server_only")))
    json.dump(S, open(f"{HERE}/e4_summary.json", "w"), indent=1, default=float)
    print(json.dumps(dict(d1_check=S["d1_check"], facts=S["facts"]), indent=1, default=float))
    for k in ("main", "published", "server_only"):
        print(f"\n== {k} (seeds: {S[k]['seeds']})")
        print(pd.DataFrame({d: {m: f"{v[0]:.3f}±{v[1]:.3f}" for m, v in S[k]['e1'][d].items()} for d in S[k]['e1']}).T.to_string())
        print(pd.DataFrame({d: {m: f"{v[0]:.4f}" for m, v in S[k]['after'][d].items()} for d in S[k]['after']}).T.to_string())
        for m in ("attack_pass", "legit_loss_total"):
            print(m); print(pd.DataFrame({p: {c: f"{S[k]['e3'][f'{p}|{c}'][m][0]:.3f}±{S[k]['e3'][f'{p}|{c}'][m][1]:.3f}" for c in CFG} for p in POL}).to_string())
