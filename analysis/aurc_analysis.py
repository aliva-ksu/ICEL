"""

Risk-coverage / AURC analysis (evaluation only)
Ranks by uncertainty, sweeps retention, integrates the risk-coverage curve;
compares uncertainty vs size, random, and oracle. Produces the AURC numbers and
SI risk-coverage figure.

Reference: El-Yaniv & Wiener, "On the Foundations of Noise-free Selective
Classification," JMLR 2010 (selective risk / risk-coverage).

Usage:
  PYTHONPATH=. python analysis/aurc_analysis.py --pred_csv predictions.csv \
      --out_prefix aurc

"""

import argparse
import numpy as np


# ── CONFIG: map to your column names ──────────────────────────────────────────
COL = {"y_true": "gt", "y_pred": "pred",
       "unc": "aleatoric_unc", "size": None}   # size=None -> use y_true as proxy
RETENTION_GRID = np.linspace(1.0, 0.05, 96)     # 100% down to 5%
OPERATING_POINT = 0.50                           # your reported HITL retention
ERROR = "mae"                                   # "mape" (relative) or "mae"


def load_table(args):
    if args.pred_npz:
        d = np.load(args.pred_npz, allow_pickle=True)
        get = lambda k: np.asarray(d[k], dtype=float)
        cols = {k: get(v) for k, v in COL.items() if v is not None}
    else:
        import csv
        rows = list(csv.DictReader(open(args.pred_csv)))
        get = lambda v: np.array([float(r[v]) for r in rows])
        cols = {k: get(v) for k, v in COL.items() if v is not None}
    y_true = cols["y_true"]; y_pred = cols["y_pred"]; unc = cols["unc"]
    size = cols["size"] if COL["size"] else y_true.copy()
    return y_true, y_pred, unc, size


def pointwise_error(y_true, y_pred, kind):
    if kind == "mape":
        return np.abs(y_pred - y_true) / np.clip(np.abs(y_true), 1e-6, None) * 100.0
    return np.abs(y_pred - y_true)   # mae


def risk_coverage(err, score, grid, ascending=True):
    """Rank by `score` (ascending=keep-lowest-score first); return risk per coverage.
    For uncertainty: ascending=True keeps most-confident first (correct)."""
    order = np.argsort(score if ascending else -score)
    err_sorted = err[order]
    n = len(err)
    risks = []
    for cov in grid:
        k = max(1, int(round(cov * n)))
        risks.append(err_sorted[:k].mean())
    return np.array(risks)


def aurc(grid, risks):
    """Area under risk-coverage curve. grid is descending coverage; integrate
    over coverage in [min,1]. Lower AURC = uncertainty ranks hard examples well."""
    x = grid[::-1]              # ascending coverage
    y = risks[::-1]
    trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trap(y, x) / (x[-1] - x[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv")
    ap.add_argument("--pred_npz")
    ap.add_argument("--out_prefix", default="aurc")
    args = ap.parse_args()
    assert args.pred_csv or args.pred_npz, "give --pred_csv or --pred_npz"

    y_true, y_pred, unc, size = load_table(args)
    err = pointwise_error(y_true, y_pred, ERROR)
    rng = np.random.default_rng(0)

    curves = {
        "uncertainty": risk_coverage(err, unc,  RETENTION_GRID, ascending=True),
        "size":        risk_coverage(err, size, RETENTION_GRID, ascending=True),
        "random":      risk_coverage(err, rng.random(len(err)), RETENTION_GRID, ascending=True),
        "oracle":      risk_coverage(err, err,  RETENTION_GRID, ascending=True),
    }
    aurcs = {k: aurc(RETENTION_GRID, v) for k, v in curves.items()}

    # operating-point risk (nearest grid coverage to OPERATING_POINT)
    j = int(np.argmin(np.abs(RETENTION_GRID - OPERATING_POINT)))
    op = {k: v[j] for k, v in curves.items()}
    full_risk = curves["uncertainty"][0]   # coverage=1.0

    unit = "%" if ERROR == "mape" else "seeds"
    lines = [
        f"Error metric: {ERROR.upper()}   (n={len(err)})",
        f"Full-retention risk (100%): {full_risk:.2f} {unit}",
        "",
        "AURC (lower is better):",
        *[f"  {k:12s} {aurcs[k]:.3f}" for k in ("uncertainty", "size", "random", "oracle")],
        "",
        f"Risk at {OPERATING_POINT:.0%} retention:",
        *[f"  {k:12s} {op[k]:.2f} {unit}" for k in ("uncertainty", "size", "random", "oracle")],
        "",
        f"Uncertainty ranking reduces {ERROR.upper()} from {full_risk:.1f} "
        f"to {op['uncertainty']:.1f} {unit} at {OPERATING_POINT:.0%} retention "
        f"(random stays ~{op['random']:.1f}).",
    ]
    report = "\n".join(lines)
    print(report)
    open(f"{args.out_prefix}_summary.txt", "w").write(report + "\n")

    import csv as _csv
    with open(f"{args.out_prefix}_risk_coverage.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["coverage", *curves.keys()])
        for i, cov in enumerate(RETENTION_GRID):
            w.writerow([f"{cov:.4f}", *[f"{curves[k][i]:.4f}" for k in curves]])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        style = {"uncertainty": ("C0", "-"), "size": ("C3", "-"),
                 "random": ("0.6", "-"), "oracle": ("k", "-")}
        for k, (c, ls) in style.items():
            plt.plot(RETENTION_GRID * 100, curves[k], ls, color=c,
                     label=f"{k} (AURC {aurcs[k]:.2f})")
        plt.gca().invert_xaxis()
        plt.xlabel("Retention (%)"); plt.ylabel(f"{ERROR.upper()} ({unit})")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"{args.out_prefix}_risk_coverage.png", dpi=150)
        print(f"\nWrote {args.out_prefix}_risk_coverage.png")
    except Exception as e:
        print(f"(plot skipped: {e})")


if __name__ == "__main__":
    main()
