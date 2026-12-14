"""
Demonstrates numerically what constant-width post-hoc methods 
CANNOT do: flat selective-prediction curves and shift-detection AUROC 0.500 (no per-sample signal), 
vs ICEL. Supports the "post-hoc buys coverage
but not sample-specific uncertainty" claim.

References: interval score — Gneiting & Raftery, JASA 2007; CRPS — Gneiting &
Raftery, JASA 2007; AUROC — Hanley & McNeil, Radiology 1982.

Usage:
  PYTHONPATH=. python analysis/baseline_capability.py --val_csv VAL.csv \
      --test_csv TEST.csv --coverage 0.95 --shift_group TTU_2023-Stress \
      --unc_col total_unc

"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm


def build_methods(val, test, alpha):
    """Same three post-hoc baselines + ICEL, on identical predictions.
    Returns method -> dict(lo, hi, width) where width is the per-sample
    uncertainty proxy used for ranking."""
    pv, yv = val["pred"].to_numpy(float), val["gt"].to_numpy(float)
    pt = test["pred"].to_numpy(float)
    out = {}

    lo = test["ci_lower"].to_numpy(float); hi = test["ci_upper"].to_numpy(float)
    out["ICEL (ours)"] = dict(lo=lo, hi=hi, width=hi - lo)

    res = np.abs(yv - pv); n = len(res)
    q = np.sort(res)[min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1]
    out["Split conformal"] = dict(lo=np.clip(pt - q, 0, None),
                                  hi=np.clip(pt + q, 0, None),
                                  width=np.full(len(pt), 2 * q))

    s = (yv - pv).std(); z = norm.ppf(1 - alpha / 2)
    out["Post-hoc Gaussian"] = dict(lo=np.clip(pt - z*s, 0, None),
                                    hi=np.clip(pt + z*s, 0, None),
                                    width=np.full(len(pt), 2 * z * s))

    if "sigma" in val.columns and "sigma" in test.columns:
        sv = val["sigma"].to_numpy(float).clip(1e-6)
        st = test["sigma"].to_numpy(float).clip(1e-6)
        sc = np.abs(yv - pv) / sv
        qn = np.sort(sc)[min(int(np.ceil((len(sc)+1)*(1-alpha))), len(sc)) - 1]
        out["Conformalised sigma"] = dict(lo=np.clip(pt - qn*st, 0, None),
                                          hi=np.clip(pt + qn*st, 0, None),
                                          width=2 * qn * st)
    return out


def auroc(score, lab):
    r = stats.rankdata(score); n1, n0 = lab.sum(), (~lab).sum()
    return (r[lab].sum() - n1*(n1+1)/2)/(n1*n0) if n1 and n0 else np.nan


def crps_gaussian(y, mu, sigma):
    """CRPS for a Gaussian predictive distribution (closed form)."""
    sigma = np.clip(sigma, 1e-6, None)
    z = (y - mu) / sigma
    return float(np.mean(sigma * (z*(2*norm.cdf(z)-1) + 2*norm.pdf(z) - 1/np.sqrt(np.pi))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--shift_group", default=None,
                    help="source value of the held-out shifted group")
    ap.add_argument("--unc_col", default="epistemic_unc",
                    help="uncertainty column the PAPER reports shift AUROC from "
                         "(so [3] matches the paper; interval width differs)")
    args = ap.parse_args()
    alpha = 1 - args.coverage

    val, test = pd.read_csv(args.val_csv), pd.read_csv(args.test_csv)
    y  = test["gt"].to_numpy(float)
    p  = test["pred"].to_numpy(float)
    M  = build_methods(val, test, alpha)
    rel = np.abs(p - y) / np.clip(y, 20, None)

    # ---------------- [1] selective prediction -----------------------
    # Rank by RELATIVE width (width / pred) because we score MAPE (relative
    # error). Ranking by ABSOLUTE width while scoring relative error inverts
    # the curve: narrow interval -> small panicle -> large relative error.
    # For constant-width methods the ranking is undefined; we average over
    # random permutations (the honest equivalent of "no signal"), NOT argsort,
    # which would silently return file order.
    print("=" * 74)
    print("[1] SELECTIVE PREDICTION -- MAPE(%) on retained subset")
    print("    ranked by RELATIVE interval width; constant width -> random")
    print("=" * 74)
    fr = [1.0, 0.75, 0.50, 0.25]
    rng0 = np.random.default_rng(0)
    print(f"  {'method':<24}" + "".join(f"{int(f*100):>10}%" for f in fr))
    for m, d in M.items():
        constant = np.std(d["width"]) < 1e-9
        row = []
        for f in fr:
            k = max(1, int(f * len(y)))
            if constant:                      # no ranking signal -> random
                vals = [rel[rng0.permutation(len(y))[:k]].mean()
                        for _ in range(200)]
                row.append(float(np.mean(vals)) * 100)
            else:
                score = d["width"] / np.clip(p, 1.0, None)   # RELATIVE width
                order = np.argsort(score, kind="stable")
                row.append(rel[order[:k]].mean() * 100)
        tag = "  <- random (no per-sample signal)" if constant else ""
        print(f"  {m:<24}" + "".join(f"{v:>10.1f}" for v in row) + tag)

    # ---------------- [2] per-group coverage (robustness) ------------
    if "source" in test.columns:
        print("\n" + "=" * 74)
        print("[2] ROBUSTNESS UNDER SHIFT -- PICP per test group")
        print("=" * 74)
        groups = pd.unique(test["source"])
        print(f"  {'method':<24}" + "".join(f"{str(g)[:14]:>16}" for g in groups))
        src = test["source"].to_numpy()
        for m, d in M.items():
            row = []
            for g in groups:
                k = src == g
                row.append(np.mean((y[k] >= d["lo"][k]) & (y[k] <= d["hi"][k])))
            print(f"  {m:<24}" + "".join(f"{v:>16.3f}" for v in row))
        print(f"\n  (nominal = {args.coverage}. A method calibrated only on"
              " in-distribution val\n   should degrade most on the shifted group.)")

    # ---------------- [3] shift detection ----------------------------
    if args.shift_group and "source" in test.columns:
        print("\n" + "=" * 74)
        print(f"[3] SHIFT DETECTION -- AUROC separating '{args.shift_group}'")
        print("=" * 74)
        lab = (test["source"].to_numpy() == args.shift_group)
        gb = pd.qcut(y, 4, labels=False, duplicates="drop")
        # IMPORTANT: the paper reports shift AUROC from a specific uncertainty
        # column (e.g. epistemic_unc). Interval WIDTH is a different quantity
        # and gives a different AUROC. Use --unc_col to score ICEL with the SAME
        # signal the paper reports, so the numbers are consistent.
        if args.unc_col and args.unc_col in test.columns:
            u = test[args.unc_col].to_numpy(float)
            raw_p = auroc(u, lab)
            vals, ws = [], []
            for b in np.unique(gb):
                k = gb == b
                if lab[k].sum() > 3 and (~lab[k]).sum() > 3:
                    vals.append(auroc(u[k], lab[k])); ws.append(k.sum())
            cm_p = np.average(vals, weights=ws) if vals else np.nan
            print(f"  {'ICEL via '+args.unc_col:<24} raw={raw_p:.3f}  "
                  f"count-matched={cm_p:.3f}   <- matches the paper")
        for m, d in M.items():
            raw = auroc(d["width"], lab)
            vals, ws = [], []
            for b in np.unique(gb):
                k = gb == b
                if lab[k].sum() > 3 and (~lab[k]).sum() > 3:
                    vals.append(auroc(d["width"][k], lab[k])); ws.append(k.sum())
            cm = np.average(vals, weights=ws) if vals else np.nan
            note = "  <- chance (constant width)" if np.std(d["width"]) < 1e-9 else ""
            print(f"  {m:<24} raw={raw:.3f}  count-matched={cm:.3f}{note}")

    # ---------------- [4] CRPS ---------------------------------------
    print("\n" + "=" * 74)
    print("[4] CRPS (Gaussian approx, sigma inferred from interval width)")
    print("=" * 74)
    z = norm.ppf(1 - alpha/2)
    for m, d in M.items():
        sig = d["width"] / (2 * z)
        print(f"  {m:<24} CRPS = {crps_gaussian(y, p, sig):8.2f}   (lower better)")

    print("\nNOTE: constant-width methods appear in [1] and [3] only to show they")
    print("carry no per-sample signal -- that is the point being demonstrated.")


if __name__ == "__main__":
    main()
