"""
Paired interval-score bootstrap (ICEL vs a baseline whose intervals are ALREADY in its CSV: Gaussian-NLL, quantile). 
Reads pre-formed ci_lower/ci_upper from both CSVs and paired-bootstraps the
interval-score difference on identical test images (B=2000, seed 0; matches
paired_bootstrap.py). Produces \delta IS [95% CI] for the learned-uncertainty rows.
References: Efron & Tibshirani, 1993; Gneiting & Raftery, JASA 2007.

Usage:
ython analysis/paired_bootstrap_preformed.py --icel_csv ICEL.csv \
      --baseline_csv BASE.csv --name "Gaussian NLL" --coverage 0.95
"""
import argparse
import numpy as np
import pandas as pd


def iscore(lo, hi, y, alpha):
    w = hi - lo
    pen = (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)
    return w + pen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icel_csv", required=True)
    ap.add_argument("--baseline_csv", required=True)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--coverage", type=float, default=0.95)
    args = ap.parse_args()
    alpha = 1 - args.coverage

    icel = pd.read_csv(args.icel_csv)
    base = pd.read_csv(args.baseline_csv)

    # align by image_name so rows correspond to the same panicle
    key = "image_name"
    if key in icel.columns and key in base.columns:
        m = icel[[key, "gt", "ci_lower", "ci_upper"]].merge(
            base[[key, "gt", "ci_lower", "ci_upper"]],
            on=key, suffixes=("_i", "_b"))
        if len(m) != len(icel) or len(m) != len(base):
            print(f"[warn] merged {len(m)} rows; icel={len(icel)} base={len(base)} "
                  f"-- non-matching image_names dropped")
        # sanity: gt must agree after merge
        if not np.allclose(m["gt_i"].to_numpy(float), m["gt_b"].to_numpy(float)):
            raise SystemExit("gt mismatch after image_name merge -- files disagree on ground truth.")
        y  = m["gt_i"].to_numpy(float)
        li, ui = m["ci_lower_i"].to_numpy(float), m["ci_upper_i"].to_numpy(float)
        lb, ub = m["ci_lower_b"].to_numpy(float), m["ci_upper_b"].to_numpy(float)
    else:
        # fall back to positional alignment
        if len(icel) != len(base):
            raise SystemExit("no image_name column and row counts differ -- cannot align.")
        y  = icel["gt"].to_numpy(float)
        li, ui = icel["ci_lower"].to_numpy(float), icel["ci_upper"].to_numpy(float)
        lb, ub = base["ci_lower"].to_numpy(float), base["ci_upper"].to_numpy(float)

    n = len(y)

    # point estimates
    def summ(lo, hi):
        picp = np.mean((y >= lo) & (y <= hi))
        mpiw = np.mean(hi - lo)
        isc  = np.mean(iscore(lo, hi, y, alpha))
        return picp, mpiw, isc

    pi, mi, si = summ(li, ui)
    pb, mb, sb = summ(lb, ub)
    print("=" * 72)
    print(f"Point estimates (n={n}, nominal={args.coverage})")
    print("=" * 72)
    print(f"  {'method':<20}{'PICP':>8}{'MPIW':>10}{'IntScore':>11}")
    print(f"  {'ICEL (ours)':<20}{pi:>8.3f}{mi:>10.1f}{si:>11.1f}")
    print(f"  {args.name:<20}{pb:>8.3f}{mb:>10.1f}{sb:>11.1f}")

    # paired bootstrap: ICEL - baseline  (negative = ICEL better)
    rng = np.random.default_rng(0)
    d_is, d_mpiw = [], []
    for _ in range(args.B):
        idx = rng.choice(n, n, replace=True)
        yi = y[idx]
        d_is.append(np.mean(iscore(li[idx], ui[idx], yi, alpha)) -
                    np.mean(iscore(lb[idx], ub[idx], yi, alpha)))
        d_mpiw.append(np.mean(ui[idx] - li[idx]) - np.mean(ub[idx] - lb[idx]))

    d_is = np.array(d_is); d_mpiw = np.array(d_mpiw)
    lo_, hi_ = np.percentile(d_is, [2.5, 97.5])
    win = float(np.mean(d_is < 0)) * 100
    sig = "SIGNIFICANT" if (lo_ < 0 and hi_ < 0) else "not significant"
    print("\n" + "=" * 72)
    print(f"PAIRED  ICEL (ours) minus {args.name}   (negative = ICEL better)")
    print("=" * 72)
    print(f"  dIS   = {d_is.mean():+8.1f}   95% CI [{lo_:+.1f}, {hi_:+.1f}]   "
          f"ICEL wins {win:.0f}%   {sig}")
    lo2, hi2 = np.percentile(d_mpiw, [2.5, 97.5])
    print(f"  dMPIW = {d_mpiw.mean():+8.1f}   95% CI [{lo2:+.1f}, {hi2:+.1f}]")
    print(f"\nTable cell (dIS): {d_is.mean():+.1f} [{lo_:+.1f}, {hi_:+.1f}]")


if __name__ == "__main__":
    main()
