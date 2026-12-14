"""
PICP, MPIW, and interval (Winkler) score from any predictions CSV with ci_lower/ci_upper, s
o ICEL is compared to baselines on the same metric. 
Optional bootstrap CIs.

Reference: Gneiting & Raftery, "Strictly Proper Scoring Rules, Prediction, and
Estimation," JASA 2007 (interval/Winkler score
Usage:
    python interval_score.py --csv eval_outputs/v2_FIXED/predictions.csv
    python interval_score.py --csv --coverage 0.95 --bootstrap 2000      # adds 95% CIs
"""
import argparse
import numpy as np
import pandas as pd


def interval_score(lo, hi, y, alpha):
    w = hi - lo
    pen = (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)
    return w + pen                      # per-sample; mean it for the summary


def summarize(lo, hi, y, alpha):
    picp = float(np.mean((y >= lo) & (y <= hi)))
    mpiw = float(np.mean(hi - lo))
    isc  = float(np.mean(interval_score(lo, hi, y, alpha)))
    return picp, mpiw, isc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="n bootstrap resamples for 95%% CIs (0 = skip)")
    ap.add_argument("--group_col", default=None,
                    help="optional column (e.g. 'source') for grouped bootstrap")
    args = ap.parse_args()
    alpha = 1 - args.coverage

    d = pd.read_csv(args.csv)
    need = {"gt", "ci_lower", "ci_upper"}
    if not need.issubset(d.columns):
        raise SystemExit(f"CSV needs {need}; has {list(d.columns)}.\n"
                         "Re-run eval_fixed_patched.py to get the interval columns.")
    y  = d["gt"].to_numpy(float)
    lo = d["ci_lower"].to_numpy(float)
    hi = d["ci_upper"].to_numpy(float)

    picp, mpiw, isc = summarize(lo, hi, y, alpha)
    print("=" * 58)
    print(f"{args.csv}   n={len(y)}   nominal={args.coverage}")
    print("=" * 58)
    print(f"  PICP           = {picp:.3f}")
    print(f"  MPIW           = {mpiw:.1f}")
    print(f"  Interval Score = {isc:.1f}   (lower is better)")

    if args.bootstrap:
        rng = np.random.default_rng(0)
        n = len(y)
        stats = {"picp": [], "mpiw": [], "is": []}
        if args.group_col and args.group_col in d.columns:
            # cluster bootstrap: resample GROUPS, not rows (accounts for
            # within-trial/genotype correlation, as the reviewer asked)
            groups = d[args.group_col].to_numpy()
            uniq = np.unique(groups)
            for _ in range(args.bootstrap):
                pick = rng.choice(uniq, len(uniq), replace=True)
                idx = np.concatenate([np.where(groups == g)[0] for g in pick])
                p, m, s = summarize(lo[idx], hi[idx], y[idx], alpha)
                stats["picp"].append(p); stats["mpiw"].append(m); stats["is"].append(s)
            mode = f"cluster bootstrap by '{args.group_col}' ({len(uniq)} groups)"
        else:
            for _ in range(args.bootstrap):
                idx = rng.choice(n, n, replace=True)
                p, m, s = summarize(lo[idx], hi[idx], y[idx], alpha)
                stats["picp"].append(p); stats["mpiw"].append(m); stats["is"].append(s)
            mode = "row bootstrap"
        print(f"\n  95% CIs ({mode}, B={args.bootstrap}):")
        for k, lab in [("picp", "PICP"), ("mpiw", "MPIW"), ("is", "IntervalScore")]:
            loq, hiq = np.percentile(stats[k], [2.5, 97.5])
            print(f"    {lab:<14} [{loq:.3f}, {hiq:.3f}]" if k == "picp"
                  else f"    {lab:<14} [{loq:.1f}, {hiq:.1f}]")

    print("\nCompare against conformal_baselines_results.csv on the SAME metrics.")


if __name__ == "__main__":
    main()
