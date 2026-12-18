"""Further analyses of the stored main-experiment windows (runs/main); writes results/analysis_results.json.

A5  analytic overlay: healthy 99th percentiles of NAC and D per torque (Figure 1), fault-DC ratio
A7  operating envelope: lowest torque from which every grid torque meets FPR <= 5 % and TPR >= 95 %
Post hoc analyses (reported as such in the paper):
A1  synchronous-NAC ablation: B0 with the period-synchronous window (separates normalization from
    window synchronisation); A2 per-speed rates and medians at r = 0
A3  blanking of detection after healthy torque steps (E4)
A4  B6 with a misspecified offset specification (x0.5, x2)
A8  detection delay over runs with no alarm before fault onset, and the pre-onset alarm rate
    (metrics.detection_delay alone would credit an alarm already active at onset)
A9  B6 offset-specification multiplier sweep, and TPR at matched light-load FPR (oracle thresholds set
    on the healthy light-load test windows: descriptive only, not a deployable rule)
A10 E5 unit-level Wilson intervals and nominal/light alarm overlap per unit
A11 E4 share of all faulty runs detected within 200 ms (runs with a pre-onset alarm count as misses)
"""
import json
import os

import numpy as np

from paths import MAIN, RESULTS
import metrics as M  # noqa: E402

RUNS = MAIN
LIGHT = [0.2, 0.3, 0.5, 0.75]


def L(n):
    return dict(np.load(os.path.join(RUNS, n + ".npz")))


def auroc(h, f):
    x = np.concatenate([h, f])
    rk = x.argsort().argsort() + 1.0
    return float((rk[len(h):].sum() - len(f) * (len(f) + 1) / 2) / (len(h) * len(f)))


def fr(al, te, mask):
    return M.rates(al, te["fault"] == 0, mask)


out = {}
# A1 + A2 ---------------------------------------------------------------------
a1 = {}
for r, dt in [(0, 0), (0, 1), (0, 2), (0.25, 1), (0.5, 0), (0.5, 1), (0.5, 2), (1, 0), (1, 1), (1, 2), (0.1, 1), (0.75, 1)]:
    cA, te = L(f"grid_calA_off{r:g}_dt{dt}"), L(f"grid_test_off{r:g}_dt{dt}")
    light = np.isin(te["torque"], LIGHT)
    healthy = te["fault"] == 0
    row = {}
    for name, sc_c, sc_t in [("NAC_full_fixed", cA["NAC"], te["NAC"]), ("NAC_sync_fixed", cA["NAC_sync"], te["NAC_sync"])]:
        q = float(np.quantile(sc_c, 0.99))
        row[name] = fr(sc_t > q, te, light)
    # synchronous NAC with the error-budget form (true offset spec), same rule as B6
    q0 = float(np.quantile(cA["NAC_sync"], 0.99))
    row["NAC_sync_errbudget"] = fr(te["NAC_sync"] > q0 + M.Z_MAX3_99 * (r / 10.0) / te["A"], te, light)
    row["D"] = fr(M.dc_score(te) > M.conformal_quantile(M.dc_score(cA), 0.01), te, light)
    # A2: per-speed healthy light FPR, full vs sync NAC, and median healthy light NAC
    qf, qs = float(np.quantile(cA["NAC"], 0.99)), float(np.quantile(cA["NAC_sync"], 0.99))
    row["per_speed_light_FPR"] = {f"{s:g}": [round(100 * float((te["NAC"][healthy & light & (te["speed"] == s)] > qf).mean()), 1),
                                            round(100 * float((te["NAC_sync"][healthy & light & (te["speed"] == s)] > qs).mean()), 1)]
                                  for s in np.unique(te["speed"])}
    row["median_healthy_light"] = dict(NAC=float(np.median(te["NAC"][healthy & light])),
                                       NAC_sync=float(np.median(te["NAC_sync"][healthy & light])),
                                       D_A=float(np.median(M.dc_score(te)[healthy & light])))
    a1[f"r{r:g}_dt{dt}"] = row
out["A1_A2_sync_ablation"] = a1

# A3 transient blanking ---------------------------------------------------------
a3 = {}
for r in (0.5, 1):
    d, cA = L(f"delay_off{r:g}_dt1"), L(f"grid_calA_off{r:g}_dt1")
    qD = M.conformal_quantile(M.dc_score(cA), 0.01)
    meta, t_end = d["meta"], d["t_end"]
    h = meta[:, 2] == 0
    ts = d["torque_step"][h, 0]
    res = {}
    for blank_ms in (0, 51.2, 61.2, 71.2):
        # a window is used only if it starts at least blank_ms - 51.2 ms after the step, i.e. ends >= step + blank
        use = t_end[None, :] >= ts[:, None] + blank_ms / 1e3
        if blank_ms == 0:
            use = t_end[None, :] >= ts[:, None]
        fa = ((d["D"][h] > qD) & use).any(1)
        res[f"blank_{blank_ms:g}ms"] = {f"from_{t0:g}": M.wilson(int(fa[meta[h, 1] == t0].sum()), int((meta[h, 1] == t0).sum()))
                                        for t0 in (0.2, 3.0)}
    a3[f"r{r:g}"] = res
out["A3_transient_blanking"] = a3

# A4 B6 misspecified -------------------------------------------------------------
a4 = {}
for r in (0.25, 0.5, 1):
    cA, te = L(f"grid_calA_off{r:g}_dt1"), L(f"grid_test_off{r:g}_dt1")
    light = np.isin(te["torque"], LIGHT)
    T0 = float(np.quantile(cA["NAC"], 0.99))
    a4[f"r{r:g}"] = {f"x{m:g}": fr(te["NAC"] > T0 + M.Z_MAX3_99 * m * (r / 10.0) / te["A_full"], te, light) for m in (0.5, 1, 2)}
out["A4_B6_misspecified"] = a4

# A5 analytic overlay ------------------------------------------------------------
a5 = {}
for r in (0, 0.25, 0.5, 1):
    te = L(f"grid_test_off{r:g}_dt1")
    cA = L(f"grid_calA_off{r:g}_dt1")
    healthy = te["fault"] == 0
    D = M.dc_score(te)
    nom_f = (~healthy) & (te["torque"] >= 1)
    kf = D[nom_f] / te["A"][nom_f]
    qD = M.conformal_quantile(M.dc_score(cA), 0.01)
    k05 = float(np.quantile(kf, 0.05))
    a5[f"r{r:g}"] = dict(k_f_median=float(np.median(kf)), k_f_p05=k05, threshold_D_A=qD,
                         A_min_pred_A=qD / k05, offset_sigma_A=r / 10.0,
                         theory_D_h_p99_A=M.Z_MAX3_99 * r / 10.0,
                         # two forms of the minimum detectable amplitude: offset quantile / k_f (median),
                         # and A_min_pred_A above (threshold / k_f p05)
                         A_min_pred_prespecified_A=M.Z_MAX3_99 * r / 10.0 / float(np.median(kf)),
                         per_torque={f"{t:g}": dict(A=float(te["A"][healthy & (te["torque"] == t)].mean()),
                                                    D_f_p05=float(np.quantile(D[~healthy & (te["torque"] == t)], 0.05)),
                                                    D_h_p99=float(np.quantile(D[healthy & (te["torque"] == t)], 0.99)),
                                                    NAC_h_p99=float(np.quantile(te["NAC"][healthy & (te["torque"] == t)], 0.99)))
                                     for t in np.unique(te["torque"])})
out["A5_overlay"] = a5

# A7 operating envelope ------------------------------------------------------------
# lowest torque t such that every grid torque >= t has TPR >= 95% and FPR <= 5% (alpha = 1%),
# plus the per-torque pass list. Thresholds as in evaluate_main.py (metrics.fit_thresholds).
a7 = {}
for r, dt in [(0, 1), (0.1, 1), (0.25, 1), (0.5, 1), (0.75, 1), (1, 1), (0, 0), (0.5, 0), (1, 0), (0, 2), (0.5, 2), (1, 2)]:
    cA, cB, te = (L(f"grid_{p}_off{r:g}_dt{dt}") for p in ("calA", "calB", "test"))
    th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0, calB=cB)
    al = M.alarms(th, te)
    healthy = te["fault"] == 0
    tq = np.unique(te["torque"])
    row = {}
    for k in ("B0", "B1_1A", "B2", "B5", "B6", "D"):
        if k not in al:
            continue
        ok = []
        for t in tq:
            rt = M.rates(al[k], healthy, te["torque"] == t)
            ok.append(rt["TPR"][0] >= 95 and rt["FPR"][0] <= 5)
        env = None
        for i in range(len(tq)):
            if all(ok[i:]):
                env = float(tq[i])
                break
        row[k] = dict(envelope_min_torque_Nm=env, per_torque_pass={f"{t:g}": bool(o) for t, o in zip(tq, ok)})
    a7[f"r{r:g}_dt{dt}"] = row
out["A7_operating_envelope"] = a7

# A8 detection delay without pre-onset alarms (post hoc) ---------------------------
a8 = {}
for r in (0.5, 1):
    d, cA = L(f"delay_off{r:g}_dt1"), L(f"grid_calA_off{r:g}_dt1")
    th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0)
    meta, t_end, tf = d["meta"], d["t_end"], d["t_fault"]
    faulty = meta[:, 2] > 0
    fe = meta[:, 0] / 60.0 * 4
    res = {}
    for k, (s, q) in {"D": (d["D"], th["D"]), "B0": (d["NAC"], th["T0"])}.items():
        pre = ((s > q) & (t_end[None, :] < tf[:, None])).any(1)  # alarm in a window ending before onset
        dl = M.detection_delay(s, t_end, q, tf)
        rr = {}
        for t in np.unique(meta[faulty, 1]):
            m = faulty & (meta[:, 1] == t)
            c = m & ~pre
            x = dl[c]
            rr[f"{t:g}"] = dict(n=int(m.sum()), pre_onset_alarm=M.wilson(int(pre[m].sum()), int(m.sum())),
                                n_clean=int(c.sum()),
                                detected_200ms_clean=float(np.mean(np.nan_to_num(x, nan=9) <= 0.2)) if c.any() else None,
                                median_ms_clean=float(np.nanmedian(x) * 1e3) if np.isfinite(x).any() else None,
                                p90_ms_clean=float(np.nanquantile(x, 0.9) * 1e3) if np.isfinite(x).any() else None,
                                median_periods_clean=float(np.nanmedian(x * fe[c])) if np.isfinite(x).any() else None)
        res[k] = rr
    a8[f"r{r:g}"] = res
out["A8_delay_clean"] = a8

# A9 B6 multiplier sweep + matched-FPR TPR (post hoc) -------------------------------
a9 = {}
for r, dt in [(0, 1), (0.1, 1), (0.25, 1), (0.5, 1), (0.75, 1), (1, 1), (0, 0), (0.5, 0), (1, 0), (0, 2), (0.5, 2), (1, 2)]:
    cA, te = L(f"grid_calA_off{r:g}_dt{dt}"), L(f"grid_test_off{r:g}_dt{dt}")
    th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0)
    light = np.isin(te["torque"], LIGHT)
    healthy = te["fault"] == 0
    T0, A = th["T0"], te["A_full"]
    row = {"B6_sweep": {f"x{m:g}": fr(te["NAC"] > T0 + M.Z_MAX3_99 * m * (r / 10.0) / A, te, light)
                        for m in (0.25, 0.5, 0.75, 1, 1.5, 2)}}
    p = th["B2"]
    scores_ = {"D": M.dc_score(te), "B0": te["NAC"], "B2": te["NAC"] / (p["a"] + p["b"] / A),
               "B6": (te["NAC"] - T0) * A}  # B6 alarms iff this exceeds z*m*sigma: one-parameter family
    mf = {}
    for k, sc in scores_.items():
        h, f = sc[healthy & light], sc[~healthy & light]
        mf[k] = {f"FPR{q:g}": M.wilson(int((f > np.quantile(h, 1 - q / 100)).sum()), len(f)) for q in (1, 5)}
    row["matched_FPR_TPR"] = mf
    a9[f"r{r:g}_dt{dt}"] = row
out["A9_B6_sweep_matched_FPR"] = a9

# A10 E5 unit level (post hoc) -------------------------------------------------------
a10 = {}
for r in (0.5, 1):
    for delta in (0, 0.25):
        te, cA = L(f"units_test_off{r:g}_dt1_d{delta:g}"), L(f"grid_calA_off{r:g}_dt1")
        th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0)
        al = M.alarms(th, te)
        healthy = te["fault"] == 0
        light, nominal = np.isin(te["torque"], LIGHT), te["torque"] >= 1
        units = np.unique(te["unit"])
        row = {}
        for k in ("B0", "B2", "B6", "D"):
            any_l = np.array([al[k][(te["unit"] == u) & light & healthy].any() for u in units])
            any_n = np.array([al[k][(te["unit"] == u) & nominal & healthy].any() for u in units])
            row[k] = dict(units_light_alarm=M.wilson(int(any_l.sum()), len(units)),
                          units_nominal_alarm=M.wilson(int(any_n.sum()), len(units)),
                          light_alarm_and_nominal_alarm=int((any_l & any_n).sum()),
                          light_alarm_quiet_nominal=M.wilson(int((any_l & ~any_n).sum()), int((~any_n).sum())))
        a10[f"r{r:g}_d{delta:g}"] = row
out["A10_E5_unit_level"] = a10

# A11 E4 detected within 200 ms over all runs (post hoc) -------------------------------
a11 = {}
for r in (0.5, 1):
    d, cA = L(f"delay_off{r:g}_dt1"), L(f"grid_calA_off{r:g}_dt1")
    th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0)
    meta = d["meta"]
    faulty = meta[:, 2] > 0
    dl, pre = M.detection_delay(d["D"], d["t_end"], th["D"], d["t_fault"], return_pre=True)
    ok = (np.nan_to_num(dl, nan=9) <= 0.2) & ~pre  # conservative: a run with a pre-onset alarm counts as a miss
    a11[f"r{r:g}"] = {f"{t:g}": M.wilson(int(ok[faulty & (meta[:, 1] == t)].sum()), int((faulty & (meta[:, 1] == t)).sum()))
                      for t in np.unique(meta[faulty, 1])}
out["A11_delay_all_runs"] = a11

json.dump(out, open(os.path.join(RESULTS, "analysis_results.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "A5_overlay"}, indent=0)[:6000])
for k, v in a5.items():
    print("A5", k, {x: (round(y, 3) if isinstance(y, float) else "") for x, y in v.items() if x != "per_torque"})
