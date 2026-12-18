"""Evaluation of the main experiments (E1, E3, E4, E5): applies the rules in src/metrics.py to the
raw runs in runs/main and writes results/results_main.json."""
import json
import os

import numpy as np

from paths import MAIN, RESULTS
import metrics as M  # noqa: E402

RUNS = MAIN
OUT = RESULTS
LIGHT = [0.2, 0.3, 0.5, 0.75]
CAL_SPEEDS = np.array([600, 1200, 1800, 2400], float)


def L(name):
    p = os.path.join(RUNS, name + ".npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def strata(w):
    tq = w["torque"]
    return {"light": np.isin(tq, LIGHT), "light_0.2-0.3": np.isin(tq, [0.2, 0.3]),
            "nominal": tq >= 1, "t0.1": tq == 0.1}


def grid_eval(r, dt):
    cA, cB, te = (L(f"grid_{p}_off{r:g}_dt{dt}") for p in ("calA", "calB", "test"))
    if te is None or cA is None or cB is None:
        return None
    sigma = r / 100.0 * 10.0
    res = {}
    for alpha in (0.01, 0.001):
        th = M.fit_thresholds(cA, alpha, sigma_off=sigma, calB=cB)
        al = M.alarms(th, te)
        if not np.isfinite(th["B2"]["q"]):  # conformal rank > n: threshold undefined, B2 not reported
            al.pop("B2")
        healthy = te["fault"] == 0
        st = strata(te)
        rr = {"thresholds": th, "strata": {}, "per_torque": {}, "per_speed_light": {}, "per_fault_light_TPR": {}}
        for k, a in al.items():
            rr["strata"][k] = {n: M.rates(a, healthy, m) for n, m in st.items()}
            rr["per_torque"][k] = {f"{t:g}": M.rates(a, healthy, te["torque"] == t) for t in np.unique(te["torque"])}
            rr["per_speed_light"][k] = {f"{s:g}": M.rates(a, healthy, (te["speed"] == s) & st["light"])
                                        for s in np.unique(te["speed"])}
            rr["per_fault_light_TPR"][k] = {str(f): M.wilson(int(a[(te["fault"] == f) & st["light"]].sum()),
                                                             int(((te["fault"] == f) & st["light"]).sum()))
                                            for f in range(1, 7)}
        if alpha == 0.01:
            # localisation of the faulty switch on faulty windows flagged by D
            f = ~healthy & al["D"]
            c0 = te["C0"][f]
            leg = np.abs(c0).argmax(1)
            sw = 2 * leg + np.where(c0[np.arange(len(leg)), leg] < 0, 1, 2)
            true = te["fault"][f].astype(int)
            rr["E7_localisation"] = dict(n=int(f.sum()), switch_acc=M.wilson(int((sw == true).sum()), int(f.sum())),
                                         leg_acc=M.wilson(int((leg == (true - 1) // 2).sum()), int(f.sum())),
                                         switch_acc_light=M.wilson(int(((sw == true) & np.isin(te["torque"][f], LIGHT)).sum()),
                                                                   int(np.isin(te["torque"][f], LIGHT).sum())))
            # descriptive score statistics per torque (healthy and faulty), for the analytic overlay
            D = M.dc_score(te)
            rr["score_stats"] = {f"{t:g}": dict(
                A_mean=float(te["A"][healthy & (te["torque"] == t)].mean()),
                NAC_h_p50=float(np.median(te["NAC"][healthy & (te["torque"] == t)])),
                NAC_h_p99=float(np.quantile(te["NAC"][healthy & (te["torque"] == t)], 0.99)),
                NAC_f_p05=float(np.quantile(te["NAC"][~healthy & (te["torque"] == t)], 0.05)),
                D_h_p50=float(np.median(D[healthy & (te["torque"] == t)])),
                D_h_p99=float(np.quantile(D[healthy & (te["torque"] == t)], 0.99)),
                D_f_p05=float(np.quantile(D[~healthy & (te["torque"] == t)], 0.05)),
                D_f_p50=float(np.median(D[~healthy & (te["torque"] == t)])))
                for t in np.unique(te["torque"])}
        res[f"alpha{alpha:g}"] = rr
    return res


def units_eval(r, delta):
    cal, te = L(f"units_cal_off{r:g}_dt1_d{delta:g}"), L(f"units_test_off{r:g}_dt1_d{delta:g}")
    cA = L(f"grid_calA_off{r:g}_dt1")
    if cal is None or te is None or cA is None:
        return None
    th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0)  # population thresholds from E1 calibration
    al = M.alarms(th, te)
    # P: per-unit baseline (rep 1, per calibration speed, interpolated) + absolute residual, conformal on rep 2
    U = int(cal["unit"].max()) + 1
    base = np.zeros((U, len(CAL_SPEEDS), 3))
    for u in range(U):
        for k, s in enumerate(CAL_SPEEDS):
            sel = (cal["unit"] == u) & (cal["speed"] == s) & (cal["rep"] == 1)
            base[u, k] = cal["C0"][sel].mean(0)

    def resid(w):
        b = np.stack([[np.interp(s, CAL_SPEEDS, base[u, :, x]) for x in range(3)]
                      for u, s in zip(w["unit"], w["speed"])])
        return np.abs(w["C0"] - b).max(1)

    qP = M.conformal_quantile(resid(cal)[cal["rep"] == 2], 0.01)
    al["P"] = resid(te) > qP
    healthy = te["fault"] == 0
    st = strata(te)
    out = {"thr_P": qP, "strata": {}, "persistence": {}}
    for k in ("B0", "B2", "B6", "D", "P"):
        out["strata"][k] = {n: M.rates(al[k], healthy, m) for n, m in st.items()}
        out["persistence"][k] = M.unit_persistence(al[k], te["unit"], st["light"], st["nominal"], healthy)
    return out


def delay_eval(r):
    d = L(f"delay_off{r:g}_dt1")
    cA = L(f"grid_calA_off{r:g}_dt1")
    if d is None or cA is None:
        return None
    th = M.fit_thresholds(cA, 0.01, sigma_off=r / 10.0)
    meta, t_end = d["meta"], d["t_end"]
    faulty = meta[:, 2] > 0
    fe = meta[:, 0] / 60.0 * 4  # electrical frequency (Hz)
    sc = {"D": (d["D"], th["D"]), "B0": (d["NAC"], th["T0"])}
    out = {}
    for k, (s, q) in sc.items():
        dl, pre = M.detection_delay(s, t_end, q, d["t_fault"], return_pre=True)
        dl = np.where(pre, np.nan, dl)  # pre-onset alarms: excluded (counted separately below)
        rr = {}
        for t in np.unique(meta[faulty, 1]):
            m_all = faulty & (meta[:, 1] == t)
            m = m_all & ~pre  # runs with no pre-onset alarm
            x = dl[m]
            per = x * fe[m]
            rr[f"{t:g}"] = dict(n_all=int(m_all.sum()), pre_onset_alarm=M.wilson(int(pre[m_all].sum()), int(m_all.sum())),
                                n=int(m.sum()), detected_200ms=float(np.mean(np.nan_to_num(x, nan=9) <= 0.2)),
                                detected_200ms_all=float(np.mean(np.nan_to_num(dl[m_all], nan=9) <= 0.2)),
                                median_ms=float(np.nanmedian(x) * 1e3) if np.isfinite(x).any() else None,
                                p90_ms=float(np.nanquantile(x, 0.9) * 1e3) if np.isfinite(x).any() else None,
                                median_periods=float(np.nanmedian(per)) if np.isfinite(per).any() else None)
        # transient false alarms on healthy torque steps: any alarm in windows ending after the step
        h = ~faulty
        ts = d["torque_step"][h, 0]
        after = t_end[None, :] >= ts[:, None]
        any_fa = ((s[h] > q) & after).any(1)
        steps = {}
        for t0 in (0.2, 3.0):
            m = meta[h, 1] == t0
            steps[f"from_{t0:g}"] = M.wilson(int(any_fa[m].sum()), int(m.sum()))
        out[k] = {"delay_by_torque": rr, "transient_any_alarm": steps}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    allr = {"E1": {}, "E3": {}, "E4": {}, "E5": {}}
    for r in (0, 0.1, 0.25, 0.5, 0.75, 1):
        allr["E1"][f"{r:g}"] = grid_eval(r, 1)
    for dt in (0, 2):
        for r in (0, 0.5, 1):
            allr["E3"][f"{r:g}_dt{dt}"] = grid_eval(r, dt)
    for r in (0.5, 1):
        allr["E4"][f"{r:g}"] = delay_eval(r)
        for dl in (0, 0.25):
            allr["E5"][f"{r:g}_d{dl:g}"] = units_eval(r, dl)
    json.dump(allr, open(os.path.join(OUT, "results_main.json"), "w"), indent=1, default=float)
    # compact console table
    for r, v in allr["E1"].items():
        if v is None:
            continue
        s = v["alpha0.01"]["strata"]
        print(f"E1 r={r}%: " + " | ".join(
            f"{k} L {s[k]['light']['FPR'][0]:.1f}/{s[k]['light']['TPR'][0]:.1f}" for k in ("B0", "B1_1A", "B2", "B5", "B6", "D")))


if __name__ == "__main__":
    main()
