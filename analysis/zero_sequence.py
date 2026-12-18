"""Post hoc decomposition of the healthy measured DC into zero-sequence and differential parts, and the
index D0 with the zero-sequence part of the phase averages removed. Uses the stored windows only
(C0 = per-phase average over K whole periods, saved for every window); no new simulation.

With three sensors and a three-phase Park transform the controller cannot see the zero-sequence part
of the sensor offsets e0 = (e_a + e_b + e_c)/3, so it passes into every measured phase unattenuated;
the differential part is regulated by the current loop. The true currents sum to zero (isolated
neutral), so mean_x C0_x estimates e0 in every window, healthy or faulty.

D0 = max_x |C0_x - mean_x C0_x|, thresholded exactly like D (split-conformal rank on the same healthy
nominal-load calibration windows, alpha = 1 % and 0.1 %).

Run: python analysis/zero_sequence.py   (writes results/zero_sequence.json)
"""
import json
import os

import numpy as np

from paths import MAIN, RESULTS, SUPP
import metrics as M  # noqa: E402
LIGHT = [0.2, 0.3, 0.5, 0.75]
OFFS = [0, 0.1, 0.25, 0.5, 0.75, 1]


def load(path):
    return dict(np.load(path)) if os.path.exists(path) else None


def strata(w):
    tq = w["torque"]
    return {"light": np.isin(tq, LIGHT), "light_0.2-0.3": np.isin(tq, [0.2, 0.3]),
            "nominal": tq >= 1, "t0.1": tq == 0.1}


def d0_score(w):
    c = w["C0"]
    return np.abs(c - c.mean(1, keepdims=True)).max(1)


def decomposition(w, sigma):
    h = w["fault"] == 0
    c = w["C0"][h]
    z = c.mean(1)
    diff = c - z[:, None]
    tq, sp = w["torque"][h], w["speed"][h]
    out = {}
    for lab, m in (("light", np.isin(tq, LIGHT)), ("nominal", tq >= 1)):
        out[lab] = {"sd_zero_seq_A": float(z[m].std()), "rms_diff_A": float(np.sqrt((diff[m] ** 2).mean())),
                    "n": int(m.sum())}
        out[lab]["per_speed_rms_diff_A"] = {f"{s:g}": float(np.sqrt((diff[m & (sp == s)] ** 2).mean()))
                                            for s in np.unique(sp)}
    out["open_loop_sd_zero_seq_A"] = sigma / np.sqrt(3)
    out["open_loop_rms_diff_A"] = sigma * np.sqrt(2 / 3)
    return out


def evaluate(cA, te, sigma):
    res = {"decomposition": decomposition(te, sigma)}
    healthy = te["fault"] == 0
    st = strata(te)
    for alpha in (0.01, 0.001):
        th = M.fit_thresholds(cA, alpha, sigma_off=sigma)
        thr_d0 = M.conformal_quantile(d0_score(cA), alpha)
        al_d = M.dc_score(te) > th["D"]
        al_d0 = d0_score(te) > thr_d0
        r = {"thr_D_A": th["D"], "thr_D0_A": thr_d0}
        for name, al in (("D", al_d), ("D0", al_d0)):
            r[name] = {k: M.rates(al, healthy, m) for k, m in st.items()}
        res[f"alpha{alpha:g}"] = r
    return res


def main():
    out = {"note": "post hoc; stored C0 windows; no new simulation", "E1": {}, "E3": {}, "S1": {}}
    for r in OFFS:
        cA, te = load(f"{MAIN}/grid_calA_off{r:g}_dt1.npz"), load(f"{MAIN}/grid_test_off{r:g}_dt1.npz")
        out["E1"][f"{r:g}"] = evaluate(cA, te, r / 10.0)
    for r in (0, 0.5, 1):
        for dt in (0, 2):
            cA, te = load(f"{MAIN}/grid_calA_off{r:g}_dt{dt}.npz"), load(f"{MAIN}/grid_test_off{r:g}_dt{dt}.npz")
            if cA is not None and te is not None:
                out["E3"][f"{r:g}_dt{dt}"] = evaluate(cA, te, r / 10.0)
    pooled = {"D": [0, 0, 0, 0], "D0": [0, 0, 0, 0]}  # healthy alarms, n_h, faulty alarms, n_f (light, alpha 1 %)
    for n in range(4):
        d = MAIN if n == 0 else f"{SUPP}/rep{n}"
        cA, te = load(f"{d}/grid_calA_off1_dt1.npz"), load(f"{d}/grid_test_off1_dt1.npz")
        ev = evaluate(cA, te, 0.1)
        out["S1"][f"rep{n}"] = {k: ev[k] for k in ("alpha0.01",)}
        for name in ("D", "D0"):
            lt = ev["alpha0.01"][name]["light"]
            nh, nf = lt["n_h"], lt["n_f"]
            pooled[name][0] += round(lt["FPR"][0] * nh / 100)
            pooled[name][1] += nh
            pooled[name][2] += round(lt["TPR"][0] * nf / 100)
            pooled[name][3] += nf
    out["S1"]["pooled_light_alpha0.01"] = {k: {"FPR": M.wilson(v[0], v[1]), "TPR": M.wilson(v[2], v[3]),
                                               "counts": v} for k, v in pooled.items()}
    with open(os.path.join(RESULTS, "zero_sequence.json"), "w") as f:
        json.dump(out, f, indent=1)
    # console summary
    for r in OFFS:
        e = out["E1"][f"{r:g}"]
        a = e["alpha0.01"]
        dc = e["decomposition"]
        print(f"r={r:<4} thr D {a['thr_D_A']:.4f} D0 {a['thr_D0_A']:.4f} | light D {a['D']['light']['FPR'][0]:.1f}/{a['D']['light']['TPR'][0]:.1f}"
              f"  D0 {a['D0']['light']['FPR'][0]:.1f}/{a['D0']['light']['TPR'][0]:.1f} | 0.2-0.3 D0 {a['D0']['light_0.2-0.3']['FPR'][0]:.1f}/{a['D0']['light_0.2-0.3']['TPR'][0]:.1f}"
              f" | t0.1 D0 {a['D0']['t0.1']['FPR'][0]:.1f}/{a['D0']['t0.1']['TPR'][0]:.1f} | zs {dc['nominal']['sd_zero_seq_A']:.4f}/{dc['open_loop_sd_zero_seq_A']:.4f}"
              f" diff nom {dc['nominal']['rms_diff_A']:.4f} light {dc['light']['rms_diff_A']:.4f} / {dc['open_loop_rms_diff_A']:.4f}")
    for k, e in out["E3"].items():
        a = e["alpha0.01"]
        print(f"E3 {k}: D {a['D']['light']['FPR'][0]:.1f}/{a['D']['light']['TPR'][0]:.1f}  D0 {a['D0']['light']['FPR'][0]:.1f}/{a['D0']['light']['TPR'][0]:.1f}")
    print("S1 pooled", {k: (round(v["FPR"][0], 2), round(v["FPR"][2], 2), round(v["TPR"][0], 2), round(v["TPR"][1], 2)) for k, v in out["S1"]["pooled_light_alpha0.01"].items()})


if __name__ == "__main__":
    main()
