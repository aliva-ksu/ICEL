"""
Evaluation metrics for uncertainty-aware seed counting.

Regression   : MAE, RMSE, R²
Calibration  : ECE, AUCE, NLL, PICP, MPIW
HITL         : optimal flag rate, MAE on retained predictions
"""

import numpy as np
import torch
from typing import Dict, Optional


def compute_metrics(
    pred:        torch.Tensor,
    target:      torch.Tensor,
    uncertainty: torch.Tensor,
    lo:          Optional[torch.Tensor] = None,
    hi:          Optional[torch.Tensor] = None,
    sigma:       Optional[torch.Tensor] = None,
    df:          Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    sigma : per-sample predictive SD in COUNT units. If given, ECE/AUCE/NLL are
            computed with the SAME distribution as the intervals (Student-t when
            df is given, else Gaussian) instead of the old
            'total_unc as Gaussian sd' approximation, which described a
            distribution the model does not emit.
    df    : per-sample Student-t degrees of freedom (2*alpha). If None, Gaussian.
    """

    p = pred.numpy().astype(float)
    t = target.numpy().astype(float)
    u = uncertainty.numpy().astype(float).clip(min=1e-6)

    errors = np.abs(p - t)
    mae    = float(errors.mean())
    rmse   = float(np.sqrt(((p - t) ** 2).mean()))
    ss_res = ((t - p) ** 2).sum()
    ss_tot = ((t - t.mean()) ** 2).sum()
    r2     = float(1.0 - ss_res / max(ss_tot, 1e-8))

    # ── Calibration ───────────────────────────────────────────────────────────
    from scipy import stats
    # Use the true predictive sigma if provided, else fall back to total_unc.
    s = sigma.numpy().astype(float).clip(min=1e-6) if sigma is not None else u
    dof = df.numpy().astype(float) if df is not None else None

    levels    = np.linspace(0.05, 0.95, 19)
    empirical = []
    for lv in levels:
        tail = (1.0 - lv) / 2.0
        if dof is not None:
            lo_c = p + stats.t.ppf(tail,       df=dof) * s
            hi_c = p + stats.t.ppf(1.0 - tail, df=dof) * s
        else:
            lo_c = p + stats.norm.ppf(tail)       * s
            hi_c = p + stats.norm.ppf(1.0 - tail) * s
        empirical.append(float(np.mean((t >= lo_c) & (t <= hi_c))))

    ece  = float(np.mean(np.abs(np.array(empirical) - levels)))
    auce = float(np.trapezoid(
        np.abs(np.array(empirical) - levels), levels))

    nll = float(np.mean(
        0.5 * np.log(2 * np.pi * s ** 2)
        + (p - t) ** 2 / (2 * s ** 2)))

    # PICP / MPIW from explicit CI bounds if provided
    if lo is not None and hi is not None:
        lo_n = lo.numpy()
        hi_n = hi.numpy()
        picp = float(np.mean((t >= lo_n) & (t <= hi_n)))
        mpiw = float(np.mean(hi_n - lo_n))
    else:
        picp = float("nan")
        mpiw = float("nan")

    # ── HITL ─────────────────────────────────────────────────────────────────
    fracs   = np.linspace(0.0, 0.5, 51)
    hitl_maes = []
    for frac in fracs:
        if frac == 0:
            hitl_maes.append(mae)
        else:
            thresh = np.quantile(u, 1.0 - frac)
            keep   = u < thresh
            hitl_maes.append(
                float(errors[keep].mean()) if keep.any() else float("nan"))

    best_frac_idx = int(np.nanargmin(hitl_maes))
    flag_rate     = float(fracs[best_frac_idx])
    unc_threshold = float(np.quantile(u, 1.0 - flag_rate)
                          if flag_rate > 0 else float("nan"))
    mae_nonflagged = float(hitl_maes[best_frac_idx])

    return {
        "mae":            mae,
        "rmse":           rmse,
        "r2":             r2,
        "ece":            ece,
        "auce":           auce,
        "nll":            nll,
        "picp":           picp,
        "mpiw":           mpiw,
        "picp_gap":       abs(0.95 - picp) if not np.isnan(picp) else float("nan"),
        "hitl_flag_rate": flag_rate,
        "hitl_threshold": unc_threshold,
        "hitl_mae_all":   mae,
        "hitl_mae_retained": mae_nonflagged,
        "hitl_improvement":  (mae - mae_nonflagged) / max(mae, 1e-6),
    }


def print_metrics(metrics: Dict[str, float], title: str = "Metrics"):
    w = 48
    print(f"\n{'─'*w}")
    print(f"  {title}")
    print(f"{'─'*w}")
    print(f"\n  [Regression]")
    print(f"    MAE          {metrics['mae']:>12.4f}")
    print(f"    RMSE         {metrics['rmse']:>12.4f}")
    print(f"    R²           {metrics['r2']:>12.4f}")
    print(f"\n  [Calibration]")
    print(f"    ECE          {metrics['ece']:>12.4f}")
    print(f"    AUCE         {metrics['auce']:>12.4f}")
    print(f"    NLL          {metrics['nll']:>12.4f}")
    print(f"    PICP         {metrics['picp']:>12.4f}")
    print(f"    MPIW         {metrics['mpiw']:>12.4f}")
    print(f"    PICP gap     {metrics['picp_gap']:>12.4f}")
    print(f"\n  [Human-in-the-Loop]")
    print(f"    Flag rate    {metrics['hitl_flag_rate']:>12.4f}")
    print(f"    MAE (all)    {metrics['hitl_mae_all']:>12.4f}")
    print(f"    MAE (retained) {metrics['hitl_mae_retained']:>10.4f}")
    print(f"    Improvement  {metrics['hitl_improvement']:>12.4f}")
    print(f"{'─'*w}\n")
