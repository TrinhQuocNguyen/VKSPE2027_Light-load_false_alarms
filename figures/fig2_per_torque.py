"""Figure 2: FPR and TPR per load torque at r = 1 %, k = 1, alpha = 1 % (B0, B2, B6, D). FPR axis capped at 25 %;
off-scale B0 values are printed and quoted in the caption."""
from plot_style import *  # noqa: F401,F403
import numpy as np

pt = load(RM)["E1"]["1"]["alpha0.01"]["per_torque"]
T = sorted(pt["D"], key=float)
x = np.array([float(t) for t in T])
CAP = 25
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6))
for k in ("B0", "B2", "B6", "D"):
    for j, m in enumerate(("FPR", "TPR")):
        v = np.array([pt[k][t][m] for t in T])
        st = dict(STY[k]); lab = st.pop("label")
        if j == 0:
            off = v[:, 0] > CAP
            ok = ~off
            ax[0].plot(np.where(ok, x, np.nan), np.where(ok, v[:, 0], np.nan), ls=st["ls"], color=st["color"], lw=1.1)
            ax[0].errorbar(x[ok], v[ok, 0], yerr=[v[ok, 0] - v[ok, 1], v[ok, 2] - v[ok, 0]], capsize=2, elinewidth=0.6,
                           ls="none", label=None, **{q: w for q, w in st.items() if q != "ls"})
            ax[0].plot([], [], label=lab, **st)
            if off.any():  # off-scale values are printed here and given in the caption
                print(f"{k} off scale at", [f"{xi:g}" for xi in x[off]], "N·m:", [f"{yi:.0f}" for yi in v[off, 0]])
        else:
            ax[1].errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=2, elinewidth=0.6, **st)
ax[0].axhline(5, color="0.6", lw=0.8, zorder=1); ax[1].axhline(95, color="0.6", lw=0.8, zorder=1)
ax[0].set_ylim(-1, CAP)
for a in ax:
    a.set_xscale("log"); a.set_xlabel("Load torque (N·m)")
    a.set_xticks([0.1, 0.2, 0.5, 1, 2, 4]); a.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "4"])
    a.axvspan(0.18, 0.85, color="0.92", zorder=-1)
ax[0].set_ylabel("False-alarm rate (%)"); ax[1].set_ylabel("Detection rate (%)")
fig.legend(frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
panel_labels(ax)
fig.tight_layout()
save(fig, "fig2_per_torque")
