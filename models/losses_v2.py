"""
Interval-Calibrated Evidential Loss (ICEL) — OUR method.

Interval Score (IS) loss directly optimizes PICP and MPIW jointly.
Penalizes intervals too narrow (miss target) AND too wide (wasteful).
This is the proper scoring rule for predictive intervals.
Stronger calibration weight (default 0.3 vs 0.15 before).
Beta minimum enforced at loss level to avoid constant-beta problem.

The interval score for a (1-alpha) prediction interval [lo, hi] is:
  IS = (hi - lo) + (2/alpha)(lo - y)*1[y < lo] + (2/alpha)(y - hi)*1[y > hi]

Minimizing IS encourages intervals to be:
  - Wide enough to contain the target (PICP -> 1-alpha)
  - No wider than necessary (MPIW minimized)




Extends the standard evidential loss (Amini et al., NeurIPS 2020) with:
a calibration penalty (stop-gradient on predictive variance),
an interval-score term  [Gneiting & Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation," JASA 2007],
an annealed MSE anchor.

Paired with the beta floor in the NIG head. Paper Sec.: ICEL.


"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class EvidentialLossV2(nn.Module):
    """
    Parameters
    ----------
    lam               : evidence regularizer weight (default 0.2)
    count_mse         : whether to include MSE anchor term
    anneal_epochs     : epochs to anneal MSE to zero
    calibration_weight: weight for soft calibration penalty (default 0.3)
    interval_weight   : weight for interval score loss (default 0.5)
    alpha_interval    : target miscoverage rate (default 0.05 = 95% CI)
    """

    def __init__(
        self,
        lam:                float = 0.2,
        count_mse:          bool  = True,
        anneal_epochs:      int   = 200,
        calibration_weight: float = 0.3,
        interval_weight:    float = 0.5,
        alpha_interval:     float = 0.05,
    ):
        super().__init__()
        self.lam                = lam
        self.count_mse          = count_mse
        self.anneal_epochs      = anneal_epochs
        self.calibration_weight = calibration_weight
        self.interval_weight    = interval_weight
        self.alpha_interval     = alpha_interval
        # z-score for (1 - alpha/2) quantile, e.g. 1.96 for alpha=0.05
        self.register_buffer("z_score", torch.tensor(
            float(torch.distributions.Normal(0, 1).icdf(
                torch.tensor(1.0 - alpha_interval / 2.0)).item())))

    def forward(
        self,
        out:    Dict[str, torch.Tensor],
        target: torch.Tensor,
        epoch:  int = 1,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        gamma = out["gamma"]
        nu    = out["nu"]
        alpha = out["alpha"]
        beta  = out["beta"]

        # Clamp to prevent instability
        nu    = nu.clamp(min=1e-4, max=1e4)
        alpha = alpha.clamp(min=1.0 + 1e-4, max=1e4)
        beta  = beta.clamp(min=1e-3, max=1e6)

        # ── NIG negative log-likelihood ───────────────────────────
        two_beta = 2.0 * beta * (1.0 + nu)
        nll = (
            0.5 * torch.log(torch.tensor(torch.pi, device=gamma.device) / nu)
            - alpha * torch.log(two_beta)
            + (alpha + 0.5) * torch.log(
                nu * (target - gamma) ** 2 + two_beta)
            + torch.lgamma(alpha)
            - torch.lgamma(alpha + 0.5)
        )

        # ── Evidence regularizer ──────────────────────────────────
        error = (target - gamma).abs()
        reg   = error * (2.0 * nu + alpha)

        # ── MSE anchor (annealed) ─────────────────────────────────
        mse_weight = (
            max(0.0, 1.0 - epoch / self.anneal_epochs)
            if self.count_mse else 0.0
        )
        mse = (F.mse_loss(gamma, target)
               if mse_weight > 0
               else torch.tensor(0.0, device=gamma.device))

        # ── Soft calibration penalty ──────────────────────────────
        pred_var  = (beta / (alpha - 1.0)).clamp(min=1e-6)
        actual_sq = (target - gamma) ** 2
        overconf  = F.relu(actual_sq / pred_var.detach() - 1.0)
        calib_pen = overconf.mean()

        # ── Interval Score loss ───────────────────────────────────
        # Gaussian approximation to Student-t interval (differentiable)
        scale = torch.sqrt(beta * (nu + 1.0) / (nu * alpha))
        z     = self.z_score
        lo    = gamma - z * scale
        hi    = gamma + z * scale

        width         = hi - lo
        undercover_lo = F.relu(lo - target) * (2.0 / self.alpha_interval)
        undercover_hi = F.relu(target - hi) * (2.0 / self.alpha_interval)
        interval_score = (width + undercover_lo + undercover_hi).mean()

        # ── Total loss ────────────────────────────────────────────
        loss = (
            (nll + self.lam * reg).mean()
            + mse_weight * mse
            + self.calibration_weight * calib_pen
            + self.interval_weight * interval_score
        )

        breakdown = {
            "nll":            nll.mean().item(),
            "reg":            reg.mean().item(),
            "mse":            mse.item() if mse_weight > 0 else 0.0,
            "calib_pen":      calib_pen.item(),
            "interval_score": interval_score.item(),
            "mse_weight":     mse_weight,
        }
        return loss, breakdown
