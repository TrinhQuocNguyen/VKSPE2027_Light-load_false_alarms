"""Figure 3: sliding-window D around (a) fault onset (all faulty runs at 0.3 N·m: 3 speeds x 6 switches x 4
replicates = 72, including runs with a pre-onset alarm), (b) healthy 0.2 -> 3 N·m and (c) 3 -> 0.2 N·m torque
steps (3 speeds x 16 = 48 runs each); r = 1 %, k = 1. Shading in (b), (c): the 61.2 ms blanking interval.
Lines: pointwise median over runs; band: 10th-90th percentile. All runs of each condition are used."""
from plot_style import *  # noqa: F401,F403
import os

import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

import metrics as M  # noqa: E402

d = np.load(os.path.join(RUNS, "delay_off1_dt1.npz"))
cA = dict(np.load(os.path.join(RUNS, "grid_calA_off1_dt1.npz")))
thr = M.conformal_quantile(M.dc_score(cA), 0.01)
assert abs(thr - load(RM)["E1"]["1"]["alpha0.01"]["thresholds"]["D"]) < 1e-12
meta, t = d["meta"], d["t_end"] * 1e3
sel_a = (meta[:, 1] == 0.3) & (meta[:, 2] > 0)
sel_b = (meta[:, 1] == 0.2) & (meta[:, 2] == 0)
sel_c = (meta[:, 1] == 3.0) & (meta[:, 2] == 0)
fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=True)
for a, sel, ev, lab, tag in ((ax[0], sel_a, 150.0, "fault", "(a)"), (ax[1], sel_b, 150.0, "0.2→3 N·m", "(b)"),
                             (ax[2], sel_c, 150.0, "3→0.2 N·m", "(c)")):
    if tag != "(a)":
        a.axvspan(ev, ev + 61.2, color="0.93", zorder=0)
    X = d["D"][sel]
    a.fill_between(t, np.percentile(X, 10, 0), np.percentile(X, 90, 0), color="0.85", lw=0)
    a.plot(t, np.median(X, 0), color="k")
    a.axhline(thr, color="0.4", ls="--", lw=0.8)
    a.axvline(ev, color="0.4", ls=":", lw=0.8)
    a.text(ev + 3, 0.97, lab, transform=a.get_xaxis_transform(), va="top", fontsize=FS - 1)
    a.text(0.02, 0.03, f"{tag} n = {int(sel.sum())}", transform=a.transAxes, va="bottom", fontsize=FS - 1)
    a.set_xlabel("Window end (ms)")
    a.set_xticks([100, 200, 300])
    a.set_yscale("log")
    a.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1.0]))
    a.yaxis.set_major_formatter(FixedFormatter(["0.02", "0.05", "0.1", "0.2", "0.5", "1"]))
    a.yaxis.set_minor_formatter(NullFormatter())
ax[0].set_ylabel("$D$ (A)")
ax[0].set_ylim(0.015, 1.3)
fig.tight_layout()
save(fig, "fig3_time_traces")
print("threshold", thr, "n_a", int(sel_a.sum()), "n_b", int(sel_b.sum()), "n_c", int(sel_c.sum()), "t_fault unique", np.unique(d["t_fault"][sel_a]), "step unique", np.unique(d["torque_step"][sel_b, 0]))
