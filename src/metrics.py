"""Threshold rules and metrics.

All thresholds are set on healthy calibration windows only. A window is a dict
of numpy arrays with keys produced by scores.py plus metadata:
  NAC      full-window normalized average current
  A_full   full-window mean |i_alphabeta| (A)
  A        angle-synchronous mean |i_alphabeta| (A)
  C0       (n, 3) angle-synchronous per-phase DC (A)
  torque   torque command (N m), available to the drive
Detectors (alpha = target false-alarm rate per window):
  B0      NAC > (1-alpha) empirical quantile of calibration NAC
  B1      B0 and A_full >= A_min (minimum-current gating)
  B2      NAC > q * (a + b / A_full); a, b >= 0 least squares on a random half,
          q = split-conformal quantile of NAC / sigma on the other half
  B4      NAC > per-torque-bin (1-alpha) quantile, nearest calibrated torque
          (B5 = the same rule fitted on regime-B calibration incl. light torques)
  B6      NAC > T0 + z * sigma_off / A_full: error-budget threshold, sigma_off =
          offset spec in A (per phase), z = 2.935 (99% quantile of the max of
          three independent half-normals); T0 = B0 threshold
  D       max_x |C0_x| > split-conformal quantile of the same score on calibration
"""
import math

import numpy as np
from scipy.optimize import nnls

Z_MAX3_99 = 2.935  # P(max_x |N(0,1)| > z) = 0.01 for three independent phases


def wilson(k, n, z=1.959964):
    """Wilson score interval, returned in percent: [point, low, high]."""
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)]


def conformal_quantile(scores, alpha):
    """ceil((1-alpha)(n+1))-th smallest score; +inf if that rank exceeds n."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((1 - alpha) * (n + 1))
    return float("inf") if k > n else float(s[k - 1])


def dc_score(w):
    return np.abs(w["C0"]).max(1)


def fit_thresholds(cal, alpha, sigma_off=None, calB=None, a_min=(0.25, 0.5, 1.0, 1.5), split_seed=0,
                   cal_torques=None):
    """Fit every detector on healthy calibration windows (dict of arrays)."""
    th = {"alpha": alpha}
    nac = cal["NAC"]
    th["T0"] = float(np.quantile(nac, 1 - alpha))
    th["a_min"] = list(a_min)
    idx = np.random.default_rng(split_seed).permutation(len(nac))
    h1, h2 = idx[: len(idx) // 2], idx[len(idx) // 2:]
    X = np.stack([np.ones(len(h1)), 1.0 / cal["A_full"][h1]], 1)
    (a, b), _ = nnls(X, nac[h1])
    th["B2"] = dict(a=float(a), b=float(b),
                    q=conformal_quantile(nac[h2] / (a + b / cal["A_full"][h2]), alpha))
    tq = cal["torque"]
    th["B4"] = {f"{t:g}": float(np.quantile(nac[tq == t], 1 - alpha)) for t in np.unique(tq)}
    if calB is not None:
        nb, tb = np.concatenate([nac, calB["NAC"]]), np.concatenate([tq, calB["torque"]])
        th["B5"] = {f"{t:g}": float(np.quantile(nb[tb == t], 1 - alpha)) for t in np.unique(tb)}
        th["DB"] = conformal_quantile(np.concatenate([dc_score(cal), dc_score(calB)]), alpha)
    th["sigma_off"] = sigma_off
    th["D"] = conformal_quantile(dc_score(cal), alpha)
    return th


def _bin_threshold(table, torque):
    keys = np.array([float(k) for k in table])
    vals = np.array(list(table.values()))
    return vals[np.abs(torque[:, None] - keys[None, :]).argmin(1)]


def alarms(th, w):
    """Boolean alarm per window for every detector."""
    nac, A = w["NAC"], w["A_full"]
    out = {"B0": nac > th["T0"]}
    for m in th["a_min"]:
        out[f"B1_{m:g}A"] = (nac > th["T0"]) & (A >= m)
    p = th["B2"]
    out["B2"] = nac > p["q"] * (p["a"] + p["b"] / A)
    out["B4"] = nac > _bin_threshold(th["B4"], w["torque"])
    if "B5" in th:
        out["B5"] = nac > _bin_threshold(th["B5"], w["torque"])
        out["D-B"] = dc_score(w) > th["DB"]
    if th.get("sigma_off") is not None:
        out["B6"] = nac > th["T0"] + Z_MAX3_99 * th["sigma_off"] / A
    out["D"] = dc_score(w) > th["D"]
    return out


def rates(alarm, healthy, mask):
    """FPR on healthy and TPR on faulty windows inside mask, Wilson intervals (%)."""
    h, f = mask & healthy, mask & ~healthy
    return dict(FPR=wilson(int(alarm[h].sum()), int(h.sum())), TPR=wilson(int(alarm[f].sum()), int(f.sum())),
                n_h=int(h.sum()), n_f=int(f.sum()))


def unit_persistence(alarm, unit, light, nominal, healthy):
    """Per-unit view on healthy windows: share of units with any light-load alarm,
    and P(any light-load alarm | no nominal-load alarm)."""
    units = np.unique(unit)
    any_l = np.array([alarm[(unit == u) & light & healthy].any() for u in units])
    any_n = np.array([alarm[(unit == u) & nominal & healthy].any() for u in units])
    quiet = ~any_n
    return dict(n_units=int(len(units)), share_units_light_alarm=float(any_l.mean()),
                share_units_nominal_alarm=float(any_n.mean()),
                p_light_alarm_given_quiet_nominal=float(any_l[quiet].mean()) if quiet.any() else float("nan"))


def detection_delay(score_t, t_end, threshold, t_fault, return_pre=False):
    """First window end time >= t_fault whose score exceeds threshold, minus t_fault.
    score_t: (B, W) sliding-window scores; t_end: (W,) window end times. NaN if never.
    Runs with an alarm in a window ending before t_fault are flagged (pre); their delay is not a
    detection delay and must be excluded (an alarm already active at onset would otherwise count)."""
    after = t_end[None, :] >= t_fault[:, None]
    hit = (score_t > threshold) & after
    pre = ((score_t > threshold) & ~after).any(1)
    first = np.where(hit.any(1), hit.argmax(1), -1)
    d = np.where(first >= 0, t_end[np.maximum(first, 0)] - t_fault, np.nan)
    return (d, pre) if return_pre else d
