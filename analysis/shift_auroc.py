"""
shift_auroc.py — Zero-shot distribution-shift detection (Table: shift). 
Reports raw and count-matched AUROC of separating a group using total predictive uncertainty;
count-matching bins by ground-truth quartile to remove the panicle-size confound. Threshold-free (AUROC), no shift labels.
Reference (AUROC): Hanley & McNeil, Radiology 1982.

Usage:
--------------------------------------------------------------------
    python shift_auroc.py preds.csv                       # one_vs_rest
    python shift_auroc.py preds.csv --mode in_vs_shift \
        --in-dist B_2023_rep3 B_2022_rep1 \
        --shift   A_2023-Stress \
        --unc total_unc
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats


def auroc(score, label):
    r = stats.rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def count_matched(score, label, gt, nbins=4):
    gtbin = pd.qcut(gt, nbins, labels=False, duplicates="drop")
    vals, ws = [], []
    for b in np.unique(gtbin):
        m = gtbin == b
        if label[m].sum() > 3 and (~label[m]).sum() > 3:
            vals.append(auroc(score[m], label[m]))
            ws.append(m.sum())
    return (np.average(vals, weights=ws) if vals else np.nan), len(vals)


def bootstrap_ci(score, label, gt, matched, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(score))
    out = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        a = (count_matched(score[s], label[s], gt[s])[0] if matched
             else auroc(score[s], label[s]))
        if not np.isnan(a):
            out.append(a)
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--mode", choices=["one_vs_rest", "in_vs_shift"], default="one_vs_rest")
    ap.add_argument("--unc", default="epistemic_unc",
                    help="uncertainty column (epistemic_unc / total_unc / aleatoric_unc)")
    ap.add_argument("--in-dist", nargs="*", default=None)
    ap.add_argument("--shift", nargs="*", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.unc not in df.columns:
        raise SystemExit(f"'{args.unc}' not in {list(df.columns)}")
    y = df["gt"].to_numpy(float)
    u = df[args.unc].to_numpy(float)
    src = df["source"].to_numpy()

    print("=" * 66)
    print(f"file: {args.csv}   uncertainty: {args.unc}   n={len(df)}")
    print("=" * 66)

    if args.mode == "one_vs_rest":
        print(f"\n{'group':<24}{'raw':>8}{'matched':>10}{'95% CI (matched)':>22}{'n':>6}")
        for s in pd.unique(src):
            lab = src == s
            raw = auroc(u, lab)
            cm, nb = count_matched(u, lab, y)
            lo, hi = bootstrap_ci(u, lab, y, matched=True)
            print(f"{s:<24}{raw:>8.3f}{cm:>10.3f}   [{lo:.3f}, {hi:.3f}]  {lab.sum():>6}")
        print("\nInterpret: matched >> raw or matched ~ raw and high => genuine shift.")
        print("matched << raw => the raw score was mostly a panicle-size artefact.")
        print("AUROC << 0.5 => that group is MORE confident (in-distribution).")

    else:
        if not args.in_dist or not args.shift:
            raise SystemExit("in_vs_shift needs --in-dist and --shift source lists")
        keep = np.isin(src, args.in_dist + args.shift)
        u2, y2, src2 = u[keep], y[keep], src[keep]
        lab = np.isin(src2, args.shift)
        raw = auroc(u2, lab)
        cm, nb = count_matched(u2, lab, y2)
        lo, hi = bootstrap_ci(u2, lab, y2, matched=True)
        print(f"\nin-dist : {args.in_dist}  (n={(~lab).sum()})")
        print(f"shift   : {args.shift}  (n={lab.sum()})")
        print(f"\nraw AUROC            = {raw:.3f}")
        print(f"count-matched AUROC  = {cm:.3f}   95% CI [{lo:.3f}, {hi:.3f}]  ({nb} bins)")
        print("\nThis is the number to report: does uncertainty separate the")
        print("held-out shifted group from in-distribution data, controlling for size.")


if __name__ == "__main__":
    main()
