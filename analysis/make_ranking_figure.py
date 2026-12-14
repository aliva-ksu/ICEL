
"""
Plot-level ranking figure (Figure: ranking). 
Aggregates per-image predictions to plot level (the breeder's selection unit), plots
predicted vs. true plot-mean counts with true top-20% highlighted, and prints
Spearman rho and top-20% overlap for the caption.

Reference (Spearman): Spearman, Am. J. Psychol., 1904.

Usage (edit the CSV path at the top, or pass as argv if supported):
python analysis/make_ranking_figure.py predictions.csv

"""


import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# ----------------------- CONFIG -----------------------
CSV_PATH   = "/mnt/user-data/uploads/predictions__1_.csv"
OUT_PATH   = "ranking_scatter.png"
COL_PRED   = "pred"          # predicted count
COL_GT     = "gt"            # ground-truth count
COL_SOURCE = "source"        # trial/group id
COL_NAME   = "image_name"    # used to derive the plot id
TOP_FRAC   = 0.20            # selection intensity to highlight
# ------------------------------------------------------


def plot_id(name):
    """Token immediately before P<digit>: handles 101-P1, 1101-P1, 301_P1."""
    m = re.search(r"[-_](\d+)[-_]P\d", str(name))
    return m.group(1) if m else "NA"


# --- load and aggregate to plot level ---
df = pd.read_csv(CSV_PATH)
df["plot_key"] = df[COL_SOURCE].astype(str) + "__" + df[COL_NAME].map(plot_id)
plot = (df.groupby("plot_key")
          .agg(gt=(COL_GT, "mean"), pred=(COL_PRED, "mean"))
          .reset_index())

n = len(plot)
gt, pred = plot["gt"].values, plot["pred"].values

# --- stats for the caption ---
rho = spearmanr(gt, pred).correlation
k = max(1, int(round(TOP_FRAC * n)))
true_top = set(np.argsort(gt)[::-1][:k])
pred_top = set(np.argsort(pred)[::-1][:k])
overlap = len(true_top & pred_top) / k
is_top = np.array([i in true_top for i in range(n)])
print(f"plots={n}  Spearman rho={rho:.3f}  "
      f"top-{int(TOP_FRAC*100)}% overlap={overlap:.3f} (k={k})")

# --- figure ---
fig, ax = plt.subplots(figsize=(5.2, 5))
lim = max(gt.max(), pred.max()) * 1.05
ax.plot([0, lim], [0, lim], "--", color="0.5", lw=1, zorder=1, label="identity")
ax.scatter(gt[~is_top], pred[~is_top], s=26, c="#3b6fb0", alpha=0.70,
           label="other plots", zorder=2)
ax.scatter(gt[is_top], pred[is_top], s=42, c="#d1495b", alpha=0.85,
           edgecolor="white", linewidth=0.5,
           label=f"true top-{int(TOP_FRAC*100)}% (selected)", zorder=3)
ax.set_xlabel("True plot-mean seed count")
ax.set_ylabel("Predicted plot-mean seed count")
ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.set_title(f"Plot-level ranking (Spearman rho = {rho:.3f})", fontsize=11)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=300)
plt.savefig(OUT_PATH.replace(".png", ".pdf"))   # vector copy for camera-ready
print(f"saved {OUT_PATH} and PDF")
