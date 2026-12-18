"""Evaluation of the supplementary experiments S1 (replicates of r = 1 %, k = 1) and S2 (zero-offset
ablation). Applies the rules in src/metrics.py and writes results/results_supp.json."""
import json
import os

import numpy as np

from paths import MAIN, RESULTS, SUPP
import metrics as M  # noqa: E402

OUT = RESULTS
LIGHT = [0.2, 0.3, 0.5, 0.75]
DETS = ("B0", "B1_0.5A", "B1_1A", "B2", "B5", "B6", "D", "D-B")
CONDS = ("base", "noise0", "gain0", "rl0", "settle", "all0", "all0_sub80")


def L(path):
    return dict(np.load(path)) if os.path.exists(path) else None


def main_seeds():
    """Every seed the main experiments can use (grid/units/delay over the full design)."""
    from experiments import PARTS, seed_for
    return {seed_for(p, r, dt) for p in PARTS for r in (0, 0.1, 0.25, 0.5, 0.75, 1) for dt in (0, 1, 2)}


def counts(a, healthy, m):
    h, f = m & healthy, m & ~healthy
    return [int(a[h].sum()), int(h.sum()), int(a[f].sum()), int(f.sum())]


def s1():
    seeds = main_seeds()
    reps = {}
    for n in range(4):
        d = MAIN if n == 0 else os.path.join(SUPP, f"rep{n}")
        cA, cB, te = (L(os.path.join(d, f"grid_{p}_off1_dt1.npz")) for p in ("calA", "calB", "test"))
        if te is None or cA is None or cB is None:
            return None
        if n > 0:
            for w in (cA, cB, te):
                assert int(w["seed"]) not in seeds, "replicate reuses a main-experiment seed"
        healthy, light = te["fault"] == 0, np.isin(te["torque"], LIGHT)
        reps[n] = {}
        for alpha in (0.01, 0.001):
            th = M.fit_thresholds(cA, alpha, sigma_off=0.1, calB=cB)
            al = M.alarms(th, te)
            if not np.isfinite(th["B2"]["q"]):
                al.pop("B2")
            reps[n][f"alpha{alpha:g}"] = {k: counts(al[k], healthy, light) for k in DETS if k in al}
            reps[n][f"alpha{alpha:g}"]["thr_D"] = th["D"]
            reps[n][f"alpha{alpha:g}"]["thr_T0"] = th["T0"]
    out = {"per_rep": {}, "pooled": {}, "range": {}}
    for akey in ("alpha0.01", "alpha0.001"):
        out["per_rep"][akey], out["pooled"][akey], out["range"][akey] = {}, {}, {}
        for k in DETS:
            cs = [reps[n][akey][k] for n in range(4) if k in reps[n][akey]]
            if len(cs) < 4:
                continue
            per = [dict(FPR=M.wilson(c[0], c[1]), TPR=M.wilson(c[2], c[3]), n_h=c[1], n_f=c[3]) for c in cs]
            out["per_rep"][akey][k] = per
            t = np.sum(cs, 0)
            out["pooled"][akey][k] = dict(FPR=M.wilson(int(t[0]), int(t[1])), TPR=M.wilson(int(t[2]), int(t[3])),
                                          n_h=int(t[1]), n_f=int(t[3]))
            f = [p["FPR"][0] for p in per]
            hw = np.mean([(p["FPR"][2] - p["FPR"][1]) / 2 for p in per])
            tp = [p["TPR"][0] for p in per]
            out["range"][akey][k] = dict(FPR_min=min(f), FPR_max=max(f), FPR_mean_halfwidth=float(hw),
                                         material_seed_variability=bool(max(f) - min(f) > 2 * hw),
                                         TPR_min=min(tp), TPR_max=max(tp))
        out["per_rep"][akey]["thr_D"] = [reps[n][akey]["thr_D"] for n in range(4)]
        out["per_rep"][akey]["thr_T0"] = [reps[n][akey]["thr_T0"] for n in range(4)]
    p = out["pooled"]["alpha0.01"]
    up, lo = p["D"]["FPR"][2], p["D"]["FPR"][1]
    out["R1a"] = "established" if up <= 5.0 else ("contradicted" if lo > 5.0 else "not established")
    out["R1b"] = "established" if p["D"]["TPR"][1] >= 95.0 else "not established"
    pr = out["per_rep"]["alpha0.01"]
    out["R1d_B6_lower_FPR_and_TPR_than_D_all_reps"] = bool(all(
        pr["B6"][n]["FPR"][0] < pr["D"][n]["FPR"][0] and pr["B6"][n]["TPR"][0] < pr["D"][n]["TPR"][0] for n in range(4)))
    return out


def stats(x):
    return dict(median=float(np.median(x)), p90=float(np.quantile(x, 0.9)), p99=float(np.quantile(x, 0.99)))


def s2():
    out = {}
    for dt in (0, 1, 2):
        ref = L(os.path.join(MAIN, f"grid_test_off0_dt{dt}.npz"))
        cA = L(os.path.join(MAIN, f"grid_calA_off0_dt{dt}.npz"))
        th = M.fit_thresholds(cA, 0.01)
        for c in CONDS:
            w = L(os.path.join(SUPP, "ablate", f"ablate_{c}_off0_dt{dt}.npz"))
            if w is None:
                continue
            if c == "base":
                dmax = float(np.abs(w["C0"] - ref["C0"]).max())
                assert np.array_equal(w["meta"], ref["meta"]) and dmax < 1e-9, f"base does not reproduce the main run (dt={dt})"
            h = w["fault"] == 0
            lt, nm = h & np.isin(w["torque"], LIGHT), h & (w["torque"] >= 1)
            Dm, Dt = M.dc_score(w), np.abs(w["C0_true"]).max(1)
            al = M.alarms(th, w)
            out[f"{c}_dt{dt}"] = dict(
                D_meas_light=stats(Dm[lt]), D_meas_nominal=stats(Dm[nm]),
                D_true_light=stats(Dt[lt]), D_true_nominal=stats(Dt[nm]),
                B0_light_FPR_fixed_thr=M.wilson(int(al["B0"][lt].sum()), int(lt.sum())),
                D_light_FPR_fixed_thr=M.wilson(int(al["D"][lt].sum()), int(lt.sum())),
                n_light=int(lt.sum()), n_nominal=int(nm.sum()))
    b = out.get("base_dt1")
    if b:
        mb = b["D_meas_light"]["median"]
        red = {c: 1 - out[f"{c}_dt1"]["D_meas_light"]["median"] / mb for c in CONDS[1:] if f"{c}_dt1" in out}
        out["R2a_reduction_vs_base_dt1"] = {c: dict(reduction=float(r), contributes=bool(r >= 0.25), dominant=bool(r >= 0.5))
                                            for c, r in red.items()}
        if "all0_dt1" in out:
            keep = out["all0_dt1"]["D_meas_light"]["median"] / mb
            out["R2b_all0_keeps_fraction"] = float(keep)
            out["R2b_mainly_deterministic"] = bool(keep >= 0.5)
            if "all0_sub80_dt1" in out:
                r80 = 1 - out["all0_sub80_dt1"]["D_meas_light"]["median"] / out["all0_dt1"]["D_meas_light"]["median"]
                out["R2b_sub80_reduction_vs_all0"] = float(r80)
                out["R2b_integration_artefact"] = bool(r80 >= 0.25)
        rt = b["D_true_light"]["median"] / mb
        out["R2c_Dtrue_over_Dmeas_base"] = float(rt)
        out["R2c_mainly_plant_side"] = bool(rt >= 0.5)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"S1": s1(), "S2": s2()}
    json.dump(res, open(os.path.join(OUT, "results_supp.json"), "w"), indent=1, default=float)
    if res["S1"]:
        p = res["S1"]["pooled"]["alpha0.01"]
        for k in DETS:
            if k in p:
                r = res["S1"]["range"]["alpha0.01"][k]
                print(f"S1 {k:8s} pooled FPR {p[k]['FPR'][0]:.2f} [{p[k]['FPR'][1]:.2f},{p[k]['FPR'][2]:.2f}] "
                      f"TPR {p[k]['TPR'][0]:.2f} [{p[k]['TPR'][1]:.2f}] | FPR range {r['FPR_min']:.2f}-{r['FPR_max']:.2f} "
                      f"(2hw {2 * r['FPR_mean_halfwidth']:.2f}) TPR range {r['TPR_min']:.1f}-{r['TPR_max']:.1f}")
        print("R1a", res["S1"]["R1a"], "| R1b", res["S1"]["R1b"], "| R1d", res["S1"]["R1d_B6_lower_FPR_and_TPR_than_D_all_reps"])
    for k, v in res["S2"].items():
        if isinstance(v, dict) and "D_meas_light" in v:
            print(f"S2 {k:16s} Dmeas L med {v['D_meas_light']['median']*1e3:6.2f} mA p99 {v['D_meas_light']['p99']*1e3:6.2f} | "
                  f"Dtrue L med {v['D_true_light']['median']*1e3:6.2f} | Dmeas N med {v['D_meas_nominal']['median']*1e3:6.2f} | "
                  f"B0 L FPR {v['B0_light_FPR_fixed_thr'][0]:5.1f} | D L FPR {v['D_light_FPR_fixed_thr'][0]:4.1f}")
    for k in ("R2a_reduction_vs_base_dt1", "R2b_all0_keeps_fraction", "R2b_sub80_reduction_vs_all0", "R2c_Dtrue_over_Dmeas_base"):
        print(k, res["S2"].get(k))


if __name__ == "__main__":
    main()
