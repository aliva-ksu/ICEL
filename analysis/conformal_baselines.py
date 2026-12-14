"""
Non-learned post-hoc baselines from (pred,gt) CSVs on
val/test: split conformal (distribution-free, val-calibrated, constant width),
post-hoc Gaussian (one sigma from val residuals), and conformalized sigma
scaling. Reports PICP/MPIW/interval score at 95%. Produces the constant-width
rows of "Comparison to Post-hoc Calibration."

References: Vovk, Gammerman & Shafer, "Algorithmic Learning in a Random World,"
2005; Lei et al., "Distribution-Free Predictive Inference for Regression," JASA
2018. Interval score: Gneiting & Raftery, JASA 2007.

Usage
----------------------------------------------------------------------
    python conformal_baselines.py \
        --val_csv  /path/to/val_predictions.csv \
        --test_csv /path/to/predictions.csv \
        --coverage 0.95
Both CSVs need columns: pred, gt   (sigma optional, for method 3).
"""
import argparse
import numpy as np
import pandas as pd


def interval_score(lo, hi, y, alpha):
    """Lower is better. Winkler/interval score at level (1-alpha)."""
    w = hi - lo
    penalty = (2/alpha) * (lo - y) * (y < lo) + (2/alpha) * (y - hi) * (y > hi)
    return float(np.mean(w + penalty))


def metrics(lo, hi, y, alpha, name):
    picp = float(np.mean((y >= lo) & (y <= hi)))
    mpiw = float(np.mean(hi - lo))
    isc  = interval_score(lo, hi, y, alpha)
    print(f"  {name:<34} PICP={picp:.3f}  MPIW={mpiw:7.1f}  IntervalScore={isc:8.1f}")
    return {"method": name, "picp": picp, "mpiw": mpiw, "interval_score": isc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--coverage", type=float, default=0.95)
    args = ap.parse_args()
    alpha = 1 - args.coverage

    val  = pd.read_csv(args.val_csv)
    test = pd.read_csv(args.test_csv)
    pv, yv = val["pred"].to_numpy(float), val["gt"].to_numpy(float)
    pt, yt = test["pred"].to_numpy(float), test["gt"].to_numpy(float)

    print(f"val n={len(val)}  test n={len(test)}  nominal coverage={args.coverage}")
    print("=" * 70)
    rows = []

    # -- 1. SPLIT CONFORMAL on absolute residuals (constant-width) --------
    # q = (ceil((n+1)(1-alpha))/n)-quantile of |val residual|; interval = pred +- q
    res = np.abs(yv - pv)
    n = len(res)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(k, n)  # guard
    q = np.sort(res)[k - 1]
    lo, hi = pt - q, pt + q
    rows.append(metrics(np.clip(lo, 0, None), np.clip(hi, 0, None), yt, alpha,
                        "Split Conformal (MSE)"))

    # -- 2. POST-HOC GAUSSIAN scaling ------------------------------------
    # fit sigma = std of val residuals; interval = pred +- z*sigma
    from scipy.stats import norm
    sigma = (yv - pv).std()
    z = norm.ppf(1 - alpha / 2)
    lo, hi = pt - z * sigma, pt + z * sigma
    rows.append(metrics(np.clip(lo, 0, None), np.clip(hi, 0, None), yt, alpha,
                        "Post-hoc Gaussian (const sigma)"))

    # -- 3. CONFORMALIZED per-sample sigma (only if sigma present) --------
    if "sigma" in val.columns and "sigma" in test.columns:
        sv = val["sigma"].to_numpy(float).clip(1e-6)
        st = test["sigma"].to_numpy(float).clip(1e-6)
        # normalized residual scores; calibrate a multiplier so coverage hits nominal
        scores = np.abs(yv - pv) / sv
        k = min(int(np.ceil((len(scores) + 1) * (1 - alpha))), len(scores))
        qn = np.sort(scores)[k - 1]
        lo, hi = pt - qn * st, pt + qn * st
        rows.append(metrics(np.clip(lo, 0, None), np.clip(hi, 0, None), yt, alpha,
                            "Conformalized sigma (scaled)"))
    else:
        print("  (skip conformalized-sigma: no 'sigma' column in the CSVs)")

    pd.DataFrame(rows).to_csv("conformal_baselines_results.csv", index=False)
    print("=" * 70)
    print("saved conformal_baselines_results.csv")
    print("\nPut these rows in your main table next to ICEL. The argument you need:")
    print("  ICEL should win on ADAPTIVE width (per-sample intervals that are")
    print("  narrow on easy panicles, wide on hard ones) and on shift robustness,")
    print("  even if a constant-width conformal interval matches average coverage.")
    print("  Compare interval SCORE (adaptivity-sensitive), not just MPIW.")


if __name__ == "__main__":
    main()
