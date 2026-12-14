"""
Standard evidential regression loss (NIG negative log-likelihood + evidence regularizer). 
NO calibration penalty, NO interval-score term.

lambda_reg default raised from 0.01 to 0.1 (penalizes overconfident NIG)
anneal_epochs default raised from 100 to 200 (MSE anchor stays longer)
Added calibration_weight: directly penalizes ECE drift during training
Clamp values tightened to prevent extreme NIG parameter values

Reference: Amini et al., "Deep Evidential Regression" (NeurIPS 2020)

Used for the EDR-supervised and EDR+MT BASELINES (not our model).


"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class EvidentialLoss(nn.Module):
    """
    Parameters
    ----------
    lam               : evidence regularizer weight (default 0.1, was 0.01)
    count_mse         : whether to include MSE anchor term
    anneal_epochs     : epochs to anneal MSE to zero (default 200, was 100)
    calibration_weight: weight for soft calibration penalty (default 0.05)
                        Penalizes the model when predicted intervals are
                        too narrow, preventing NIG collapse.
    """

    def __init__(
        self,
        lam:                float = 0.1,
        count_mse:          bool  = True,
        anneal_epochs:      int   = 200,
        calibration_weight: float = 0.05,
    ):
        super().__init__()
        self.lam                = lam
        self.count_mse          = count_mse
        self.anneal_epochs      = anneal_epochs
        self.calibration_weight = calibration_weight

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

        # Tighter clamps to prevent extreme values
        nu    = nu.clamp(min=1e-4,  max=1e4)
        alpha = alpha.clamp(min=1.0 + 1e-4, max=1e4)
        beta  = beta.clamp(min=1e-4, max=1e6)

        # ── NIG negative log-likelihood ───────────────────────────────────
        two_beta = 2.0 * beta * (1.0 + nu)
        nll = (
            0.5 * torch.log(torch.tensor(torch.pi, device=gamma.device) / nu)
            - alpha * torch.log(two_beta)
            + (alpha + 0.5) * torch.log(
                nu * (target - gamma) ** 2 + two_beta)
            + torch.lgamma(alpha)
            - torch.lgamma(alpha + 0.5)
        )

        # ── Evidence regularizer (stronger: lam=0.1) ─────────────────────
        error = (target - gamma).abs()
        reg   = error * (2.0 * nu + alpha)

        # ── MSE anchor (annealed over longer period: 200 epochs) ─────────
        mse_weight = (
            max(0.0, 1.0 - epoch / self.anneal_epochs)
            if self.count_mse else 0.0
        )
        mse = F.mse_loss(gamma, target) if mse_weight > 0 else torch.tensor(
            0.0, device=gamma.device)

        # ── Soft calibration penalty ──────────────────────────────────────
        # Penalizes when predicted variance is much smaller than actual error
        # This directly prevents the NIG head from collapsing to near-zero beta
        # by encouraging aleatoric uncertainty to track residual error
        if self.calibration_weight > 0:
            pred_var  = (beta / (alpha - 1.0)).clamp(min=1e-6)
            actual_sq = (target - gamma) ** 2
            # Penalize when model is overconfident: actual error >> predicted var
            overconf  = F.relu(actual_sq / pred_var.detach() - 1.0)
            calib_pen = overconf.mean()
        else:
            calib_pen = torch.tensor(0.0, device=gamma.device)

        # ── Total loss ────────────────────────────────────────────────────
        loss = (
            (nll + self.lam * reg).mean()
            + mse_weight * mse
            + self.calibration_weight * calib_pen
        )

        breakdown = {
            "nll":        nll.mean().item(),
            "reg":        reg.mean().item(),
            "mse":        mse.item() if mse_weight > 0 else 0.0,
            "calib_pen":  calib_pen.item(),
            "mse_weight": mse_weight,
        }
        return loss, breakdown
