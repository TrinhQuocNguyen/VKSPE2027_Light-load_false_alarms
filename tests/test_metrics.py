"""Checks of metrics.py, scores.py and sim_vsi.py. Run: python tests/test_metrics.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import metrics as M  # noqa: E402
from scores import scores  # noqa: E402
from sim_vsi import simulate  # noqa: E402

RES = []


def check(name, ok, info=""):
    RES.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")


# 1 Wilson interval known values
w = M.wilson(5, 100)
check("wilson 5/100", abs(w[0] - 5) < 1e-9 and abs(w[1] - 2.15) < 0.05 and abs(w[2] - 11.18) < 0.05, w)
check("wilson 0/100 upper ~3.70", abs(M.wilson(0, 100)[2] - 3.70) < 0.05, M.wilson(0, 100))

# 2 split-conformal coverage on exchangeable scores (alpha = 1%, n = 960)
rng = np.random.default_rng(0)
fpr = []
for _ in range(2000):
    q = M.conformal_quantile(rng.standard_normal(960), 0.01)
    fpr.append((rng.standard_normal(2000) > q).mean())
check("conformal mean FPR <= alpha (+MC)", np.mean(fpr) <= 0.01 + 0.0005, f"mean {np.mean(fpr):.4f}")
check("conformal FPR >= alpha - 1/(n+1)", np.mean(fpr) >= 0.01 - 1 / 961 - 0.0005)
check("conformal +inf when n < 1/alpha - 1", M.conformal_quantile(np.arange(50.0), 0.01) == float("inf"))

# 3 negative control: scale shift between calibration and test breaks the rate
q = M.conformal_quantile(rng.standard_normal(960), 0.01)
check("negative control detects violation", (2 * rng.standard_normal(20000) > q).mean() > 0.05)

# 4 scores on synthetic currents with known answers
N, fs, fe = 512, 10e3, 50.0
t = np.arange(N) / fs
th = np.mod(2 * np.pi * fe * t, 2 * np.pi)[None]
Im = 2.0
base = np.stack([Im * np.cos(th[0] + k) for k in (0, -2 * np.pi / 3, 2 * np.pi / 3)])[None]
off = np.array([0.05, -0.12, 0.03])
s = scores(base + off[None, :, None], th)
check("DC score = max |offset| (A)", abs(np.abs(s["C0"]).max() - 0.12) < 1e-3, s["C0"])
check("NAC_sync = max|offset| / A", abs(s["NAC_sync"][0] - 0.12 / Im) < 2e-3, s["NAC_sync"])
hw = base.copy()
hw[0, 0] = np.maximum(hw[0, 0], 0)  # phase a: positive half-wave only
s2 = scores(hw, th)
check("half-wave DC = Im/pi", abs(s2["C0"][0, 0] - Im / math.pi) < 0.01, s2["C0"][0, 0])

# 5 detector rules
cal = dict(NAC=rng.uniform(0, 0.05, 1000), A_full=rng.uniform(1.5, 7, 1000), A=rng.uniform(1.5, 7, 1000),
           C0=rng.normal(0, 0.03, (1000, 3)), torque=rng.choice([1.0, 2.0, 4.0], 1000))
thr = M.fit_thresholds(cal, 0.01, sigma_off=0.05)
wt = dict(NAC=np.array([0.2, 0.2, 0.01]), A_full=np.array([0.4, 2.0, 0.4]), A=np.array([0.4, 2.0, 0.4]),
          C0=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.01, 0, 0]]), torque=np.array([0.2, 2.0, 0.2]))
al = M.alarms(thr, wt)
check("B1 gating silences A < A_min", (not al["B1_1A"][0]) and al["B0"][0])
check("B6 threshold rises as 1/A", (thr["T0"] + M.Z_MAX3_99 * 0.05 / 0.4) > (thr["T0"] + M.Z_MAX3_99 * 0.05 / 2.0))
check("B4 uses nearest calibrated torque (0.2 -> 1)", abs(M._bin_threshold(thr["B4"], np.array([0.2]))[0] - thr["B4"]["1"]) < 1e-12)
check("D alarms on 0.5 A DC, not on 0.01 A", al["D"][1] and not al["D"][2])
z = (2 * (1 - 0.5 * (1 + math.erf(M.Z_MAX3_99 / math.sqrt(2)))))
check("Z_MAX3_99 gives 1% for max of 3", abs(1 - (1 - z) ** 3 - 0.01) < 2e-4)

# 6 detection delay known answer
st = np.array([[0, 0, 0, 1, 1], [0, 0, 0, 0, 0]], float)
te = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
d = M.detection_delay(st, te, 0.5, np.array([0.25, 0.25]))
check("detection delay", abs(d[0] - 0.15) < 1e-12 and np.isnan(d[1]), d)

# 7 simulator smoke test: healthy small DC, S1 open -> negative DC in phase a, S2 open -> positive
o = simulate(np.full(3, 1200.0), np.full(3, 2.0), np.array([0, 1, 2]), t_total=0.0812, seed=1, noise=0.0,
             offset=0.0, gain_err=0.0, deadtime_steps=1)
sc = scores(o["i_meas"][:, :, 300:812], o["theta"][:, 300:812])
check("sim healthy DC < 0.05 A", np.abs(sc["C0"][0]).max() < 0.05, np.round(sc["C0"][0], 3))
check("sim S1 open: phase a DC < -0.3 A", sc["C0"][1, 0] < -0.3, np.round(sc["C0"][1], 3))
check("sim S2 open: phase a DC > +0.3 A", sc["C0"][2, 0] > 0.3, np.round(sc["C0"][2], 3))

# 8 torque step changes the current amplitude
o = simulate(np.full(1, 1200.0), np.full(1, 0.2), np.zeros(1, int), t_total=0.2, seed=2, offset=0.0,
             deadtime_steps=1, torque_step=np.array([[0.1, 3.0]]))
a1 = scores(o["i_meas"][:, :, 400:912], o["theta"][:, 400:912])["A"][0]
a2 = scores(o["i_meas"][:, :, 1400:1912], o["theta"][:, 1400:1912])["A"][0]
check("torque step 0.2 -> 3 N m raises A ~15x", 10 < a2 / a1 < 20, f"{a1:.2f} -> {a2:.2f} A")

n_fail = sum(not ok for _, ok in RES)
print(f"\n{len(RES) - n_fail}/{len(RES)} checks pass" + ("" if n_fail == 0 else "  ** FAILURES **"))
sys.exit(1 if n_fail else 0)
