"""Shared style for the figures (single column, legible in grayscale). Figures are written to figures/output."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
FIG_DIR = os.path.join(HERE, "output")
RM = os.path.join(ROOT, "results", "results_main.json")
AN = os.path.join(ROOT, "results", "analysis_results.json")
RUNS = os.path.join(os.environ.get("VSI_RUNS", os.path.join(ROOT, "runs")), "main")
FS = 9
matplotlib.rcParams.update({
    "font.size": FS, "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "axes.labelsize": FS, "xtick.labelsize": FS - 1, "ytick.labelsize": FS - 1, "legend.fontsize": FS - 1,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "stix",
    "lines.linewidth": 1.1, "lines.markersize": 4.5, "pdf.fonttype": 42,
})
# grayscale-distinguishable: gray level + marker + line style per method
STY = {
    "B0": dict(color="0.55", marker="s", ls="--", label="B0 fixed NAC"),
    "B1_1A": dict(color="0.72", marker="v", ls=":", label="B1 NAC, gate 1 A"),
    "B2": dict(color="0.35", marker="^", ls="-.", label="B2 NAC, σ(A) conformal"),
    "B5": dict(color="0.35", marker="D", ls=":", label="B5 NAC, per-torque bins"),
    "B6": dict(color="0.2", marker="o", ls="--", mfc="white", label="B6 NAC, error budget (true spec)"),
    "D": dict(color="0.0", marker="o", ls="-", label="D absolute DC (this work)"),
}


def load(p):
    with open(p) as f:
        return json.load(f)


def panel_labels(axes):
    """(a), (b), ... at the top left of each panel, outside the plot area."""
    for i, a in enumerate(axes):
        a.set_title(f"({chr(97 + i)})", loc="left", fontsize=FS, pad=3)


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"))
    print("saved", name)
