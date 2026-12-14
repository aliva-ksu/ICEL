"""
Paired-bootstrap significance test (ICEL vs the rebuilt post-hoc conformal baselines) 
on the SAME test images. Rebuilds split-conformal,
post-hoc Gaussian, and conformalized-sigma intervals from val/test pred columns,
then bootstraps the interval-score DIFFERENCE (B=2000). 
Produces the \delta IS [95% CI] for the constant-width rows.

References: Efron & Tibshirani, "An Introduction to the Bootstrap," 1993;
interval score — Gneiting & Raftery, JASA 2007.

Usage:
python analysis/paired_bootstrap.py --val_csv VAL.csv \
      --test_csv TEST.csv --coverage 0.95


Both CSVs need: pred, gt (and sigma for the conformalized-sigma method).
The test CSV also needs ci_lower/ci_upper (ICEL's own intervals).

"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm


def iscore(lo, hi, y, alpha):
    w = hi - lo
    pen = (2.0/alpha)*(lo - y)*(y < lo) + (2.0/alpha)*(y - hi)*(y > hi)
    return w + pen


def build_intervals(val, test, alpha):
    """Return dict: method -> (lo, hi) arrays on the TEST set."""
    pv, yv = val["pred"].to_numpy(float), val["gt"].to_numpy(float)
    pt     = test["pred"].to_numpy(float)
    out = {}

    # ICEL (its own intervals, already in the CSV)
    out["ICEL (ours)"] = (test["ci_lower"].to_numpy(float),
                          test["ci_upper"].to_numpy(float))

    # Split conformal (constant width from val abs-residual quantile)
    res = np.abs(yv - pv); n = len(res)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    q = np.sort(res)[k - 1]
    out["Split conformal"] = (np.clip(pt - q, 0, None), np.clip(pt + q, 0, None))

    # Post-hoc Gaussian (constant sigma from val residual std)
    s = (yv - pv).std(); z = norm.ppf(1 - alpha/2)
    out["Post-hoc Gaussian"] = (np.clip(pt - z*s, 0, None), np.clip(pt + z*s, 0, None))

    # Conformalized per-sample sigma (adaptive, needs sigma in both CSVs)
    if "sigma" in val.columns and "sigma" in test.columns:
        sv = val["sigma"].to_numpy(float).clip(1e-6)
        st = test["sigma"].to_numpy(float).clip(1e-6)
        sc = np.abs(yv - pv) / sv
        k = min(int(np.ceil((len(sc) + 1) * (1 - alpha))), len(sc))
        qn = np.sort(sc)[k - 1]
        out["Conformalized sigma"] = (np.clip(pt - qn*st, 0, None),
                                      np.clip(pt + qn*st, 0, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--coverage", type=float, default=0.95)
    args = ap.parse_args()
    alpha = 1 - args.coverage

    val, test = pd.read_csv(args.val_csv), pd.read_csv(args.test_csv)
    y = test["gt"].to_numpy(float)
    methods = build_intervals(val, test, alpha)
    n = len(y)

    print("=" * 72)
    print(f"Point estimates (n={n})")
    print("=" * 72)
    print(f"  {'method':<24}{'PICP':>8}{'MPIW':>10}{'IntScore':>11}")
    pts = {}
    for m, (lo, hi) in methods.items():
        picp = np.mean((y >= lo) & (y <= hi))
        mpiw = np.mean(hi - lo)
        isc  = np.mean(iscore(lo, hi, y, alpha))
        pts[m] = (picp, mpiw, isc)
        print(f"  {m:<24}{picp:>8.3f}{mpiw:>10.1f}{isc:>11.1f}")

    # ---- paired bootstrap: same resample for every method ----
    rng = np.random.default_rng(0)
    ref = "ICEL (ours)"
    diffs = {m: {"mpiw": [], "is": []} for m in methods if m != ref}
    for _ in range(args.B):
        idx = rng.choice(n, n, replace=True)
        yi = y[idx]
        base_lo, base_hi = methods[ref][0][idx], methods[ref][1][idx]
        b_mpiw = np.mean(base_hi - base_lo)
        b_is   = np.mean(iscore(base_lo, base_hi, yi, alpha))
        for m, (lo, hi) in methods.items():
            if m == ref: continue
            diffs[m]["mpiw"].append(b_mpiw - np.mean(hi[idx] - lo[idx]))
            diffs[m]["is"].append(b_is - np.mean(iscore(lo[idx], hi[idx], yi, alpha)))

    print("\n" + "=" * 72)
    print(f"PAIRED differences: {ref} minus baseline  (negative = ICEL better)")
    print("=" * 72)
    for m in diffs:
        for key, lab in [("mpiw", "MPIW"), ("is", "IntervalScore")]:
            d = np.array(diffs[m][key])
            lo_, hi_ = np.percentile(d, [2.5, 97.5])
            win = float(np.mean(d < 0)) * 100
            sig = "SIGNIFICANT" if (lo_ < 0 and hi_ < 0) else "not significant"
            print(f"  vs {m:<22}{lab:<14} diff={d.mean():+8.1f}  "
                  f"95% CI [{lo_:+.1f}, {hi_:+.1f}]  ICEL wins {win:.0f}%  {sig}")
    print("\nNote: paired bootstrap resamples IMAGES once and scores all methods on")
    print("the same resample, so shared sampling variance cancels. This is the")
    print("correct comparison -- do NOT read overlapping marginal CIs as 'no")
    print("difference'.")


if __name__ == "__main__":
    main()
