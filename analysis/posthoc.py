"""Further post hoc analyses on the stored main-experiment windows (no new simulation).

M4  B0 with the period-synchronous NAC (stored field NAC_sync = max_x|C0_x| / A over K whole periods),
    fixed threshold = 99th percentile of the healthy nominal-load calibration windows, as T0 is for B0
    (metrics.fit_thresholds uses np.quantile for T0); light/nominal FPR and TPR for every offset.
M1  TPR at matched light-load FPR (oracle thresholds on the healthy light-load test windows, as in
    analysis.py A9) for D0 = max_x|C0_x - mean_x C0_x| and for synchronous B0, next to D.
M6  D's light-load FPR per speed (alpha = 1 %), main configuration.
M5  Offset sd estimated from the calibration windows alone: sqrt(3) x sd of the zero-sequence
    mean_x C0_x over the healthy nominal-load calibration windows, against the true sigma.

Run: python analysis/posthoc.py   (writes results/posthoc.json)
"""
import json
import os

import numpy as np

from paths import MAIN, RESULTS
import metrics as M  # noqa: E402
LIGHT = [0.2, 0.3, 0.5, 0.75]
CELLS = [(0, 1), (0.1, 1), (0.25, 1), (0.5, 1), (0.75, 1), (1, 1), (1, 2)]


def load(name):
    return dict(np.load(f"{MAIN}/{name}.npz"))


def d0_score(w):
    c = w["C0"]
    return np.abs(c - c.mean(1, keepdims=True)).max(1)


def main():
    out = {"note": "post hoc; stored windows; no new simulation"}
    for r, dt in CELLS:
        cA, te = load(f"grid_calA_off{r:g}_dt{dt}"), load(f"grid_test_off{r:g}_dt{dt}")
        healthy = te["fault"] == 0
        light = np.isin(te["torque"], LIGHT)
        nominal = te["torque"] >= 1
        th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0)
        q_sync = float(np.quantile(cA["NAC_sync"], 0.99))
        al_sync = te["NAC_sync"] > q_sync
        al_d = M.dc_score(te) > th["D"]
        row = {"thr_B0_sync": q_sync,
               "B0_sync": {"light": M.rates(al_sync, healthy, light), "nominal": M.rates(al_sync, healthy, nominal)}}
        scores = {"D": M.dc_score(te), "D0": d0_score(te), "B0_sync": te["NAC_sync"], "B0": te["NAC"]}
        mf = {}
        for k, sc in scores.items():
            h, f = sc[healthy & light], sc[~healthy & light]
            mf[k] = {f"FPR{q:g}": M.wilson(int((f > np.quantile(h, 1 - q / 100)).sum()), len(f)) for q in (1, 5)}
        row["matched_FPR_TPR"] = mf
        sp = te["speed"]
        row["D_light_FPR_per_speed"] = {f"{s:g}": M.rates(al_d, healthy, light & (sp == s))["FPR"]
                                        for s in np.unique(sp)}
        z = cA["C0"].mean(1)
        row["sigma_hat_from_cal_zero_seq_A"] = float(np.sqrt(3) * z.std())
        row["sigma_true_A"] = r / 10.0
        out[f"r{r:g}_dt{dt}"] = row
    with open(os.path.join(RESULTS, "posthoc.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        if k == "note":
            continue
        b = v["B0_sync"]
        m = v["matched_FPR_TPR"]
        print(f"{k}: B0sync thr {v['thr_B0_sync']:.4f} light {b['light']['FPR'][0]:.1f}/{b['light']['TPR'][0]:.1f}"
              f" nom FPR {b['nominal']['FPR'][0]:.1f} | matched TPR@1/5: "
              + " ".join(f"{d} {m[d]['FPR1'][0]:.1f}/{m[d]['FPR5'][0]:.1f}" for d in m)
              + f" | sigma_hat {v['sigma_hat_from_cal_zero_seq_A']:.4f} vs {v['sigma_true_A']:.3f}")
        print("   D light FPR per speed:", {s: round(x[0], 1) for s, x in v["D_light_FPR_per_speed"].items()})


if __name__ == "__main__":
    main()
