"""Figure 1: healthy 99th percentile of NAC and of D versus mean current amplitude, with the nominal-load
thresholds (k = 1, alpha = 1 %). Each point: 192 healthy windows (8 speeds x 24)."""
from plot_style import *  # noqa: F401,F403
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

an, rm = load(AN)["A5_overlay"], load(RM)["E1"]
OFF = [("0", "r = 0", ":", "o"), ("0.25", "r = 0.25%", "-.", "s"), ("0.5", "r = 0.5%", "--", "^"), ("1", "r = 1%", "-", "D")]
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6))
pt0 = an["r1"]["per_torque"]
lo, hi = pt0["0.2"]["A"], pt0["0.75"]["A"]  # light-load span from the data (0.2 and 0.75 N·m)
for key, lab, ls, mk in OFF:
    pt = an["r" + key]["per_torque"]
    t = sorted(pt, key=float)
    A = np.array([pt[x]["A"] for x in t])
    th = rm[key]["alpha0.01"]["thresholds"]
    for j, (q, thr) in enumerate((("NAC_h_p99", th["T0"]), ("D_h_p99", th["D"]))):
        ax[j].plot(A, [pt[x][q] for x in t], ls=ls, color="k", marker=mk, ms=3.2, mfc="white", label=lab)
        ax[j].axhline(thr, color="0.55", lw=0.9, zorder=1)
        ax[j].text(1.01, thr, f"{lab.split('= ')[1]}", transform=ax[j].get_yaxis_transform(), va="center",
                   fontsize=FS - 2, color="0.35")
for a in ax:
    a.set_xscale("log"); a.set_yscale("log")
    a.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 5]))
    a.xaxis.set_major_formatter(FixedFormatter(["0.3", "0.5", "1", "2", "5"]))
    a.xaxis.set_minor_formatter(NullFormatter()); a.yaxis.set_minor_formatter(NullFormatter())
    a.axvspan(lo / 1.06, hi * 1.06, color="0.92", zorder=-1)
    a.set_xlabel("Mean current amplitude $A$ (A)")
ax[0].yaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.5]))
ax[0].yaxis.set_major_formatter(FixedFormatter(["0.03", "0.05", "0.1", "0.2", "0.5"]))
ax[1].yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2]))
ax[1].yaxis.set_major_formatter(FixedFormatter(["0.02", "0.05", "0.1", "0.2"]))
ax[0].set_ylabel("Healthy NAC, 99th percentile (–)")
ax[1].set_ylabel("Healthy $D$, 99th percentile (A)")
ax[0].text(np.sqrt(lo * hi), 0.97, "light load", transform=ax[0].get_xaxis_transform(), ha="center", va="top", fontsize=FS - 1)
h, l = ax[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=4, handlelength=3.2, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(w_pad=2.5)
panel_labels(ax)
fig.tight_layout()
save(fig, "fig1_mechanism")
