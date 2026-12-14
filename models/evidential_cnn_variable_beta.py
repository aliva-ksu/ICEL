"""
Variant of evidential_cnn.py with a configurable NIG beta floor.

  The NIG head's beta floor is now a constructor argument (`beta_floor`,
  default 0.5) instead of being hardcoded as `+ 0.5`. This is the ONLY
  change from the reported model: with beta_floor=0.5 the behaviour is
  identical to the model in the paper. The argument exists so the beta-floor
  sensitivity sweep can vary a single value across otherwise-identical runs.

  beta = softplus(out) + beta_floor

  A positive floor eliminates the near-zero-scale (beta -> 0) solution that
  collapsed the predictive intervals (PICP = 0) during training. It does not
  mathematically cap the upper regime; empirically it stabilizes the joint
  optimization of beta and alpha (see the ablation / floor sweep).

Supported backbones: resnet50 | resnet101 | efficientnet_b3 | convnext_small
For 448x448 input: TTA scales (384, 448, 512).



Base method: Amini et al., "Deep Evidential Regression," NeurIPS 2020.
The beta_floor argument is our contribution, used for the beta-floor
sensitivity sweep (paper SI: Sensitivity to the beta Floor).

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Tuple


class NIGHead(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 256,
                 beta_floor: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 4)
        # Beta floor is now configurable (was hardcoded 0.5). Default preserves
        # the reported model exactly. Sweep varies ONLY this value.
        self.beta_floor = beta_floor

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x     = F.relu(self.fc1(x))
        out   = self.fc2(x)
        gamma = out[:, 0]
        nu    = F.softplus(out[:, 1]) + 1e-4
        alpha = F.softplus(out[:, 2]) + 1.0 + 1e-4
        # ── CONFIGURABLE BETA FLOOR ───────────────────────────────────
        # Reported model: beta_floor = 0.5
        # Sweep values:   {1e-4 (no-floor / A8), 0.1, 0.25, 0.5, 1.0}
        # ──────────────────────────────────────────────────────────────
        beta  = F.softplus(out[:, 3]) + self.beta_floor
        return gamma, nu, alpha, beta


class EvidentialSeedCounter(nn.Module):

    BACKBONE_OUT_DIM = {
        "resnet50":        2048,
        "resnet101":       2048,
        "efficientnet_b3": 1536,
        "convnext_small":  768,
    }

    def __init__(
        self,
        backbone:   str   = "convnext_small",
        pretrained: bool  = True,
        hidden_dim: int   = 256,
        dropout_p:  float = 0.3,
        beta_floor: float = 0.5,
    ):
        super().__init__()

        if backbone not in self.BACKBONE_OUT_DIM:
            raise ValueError(
                f"backbone must be one of {list(self.BACKBONE_OUT_DIM)}, "
                f"got '{backbone}'")

        if backbone == "resnet50":
            base = models.resnet50(
                weights="IMAGENET1K_V2" if pretrained else None)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-1])
        elif backbone == "resnet101":
            base = models.resnet101(
                weights="IMAGENET1K_V2" if pretrained else None)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-1])
        elif backbone == "efficientnet_b3":
            base = models.efficientnet_b3(
                weights="IMAGENET1K_V1" if pretrained else None)
            self.feature_extractor = nn.Sequential(
                base.features, nn.AdaptiveAvgPool2d(1))
        elif backbone == "convnext_small":
            base = models.convnext_small(
                weights="IMAGENET1K_V1" if pretrained else None)
            self.feature_extractor = nn.Sequential(
                base.features, nn.AdaptiveAvgPool2d(1))

        in_feat       = self.BACKBONE_OUT_DIM[backbone]
        self.dropout  = nn.Dropout(p=dropout_p)
        self.beta_floor = beta_floor
        self.nig_head = NIGHead(in_feat, hidden_dim, beta_floor=beta_floor)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.feature_extractor(x).flatten(1)
        feat = self.dropout(feat)
        gamma, nu, alpha, beta = self.nig_head(feat)
        aleatoric = beta / (alpha - 1.0)
        epistemic = beta / (nu * (alpha - 1.0))
        return {
            "gamma":             gamma,
            "nu":                nu,
            "alpha":             alpha,
            "beta":              beta,
            "aleatoric":         aleatoric,
            "epistemic":         epistemic,
            "total_uncertainty": aleatoric + epistemic,
        }

    @torch.no_grad()
    def predict_interval(
        self,
        x:           torch.Tensor,
        coverage:    float = 0.95,
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Predictive credible interval via Student-t.
        temperature > 1.0 widens intervals for post-hoc calibration.
        """
        from scipy import stats as sp
        out   = self.forward(x)
        gamma = out["gamma"]
        nu    = out["nu"]
        alpha = out["alpha"]
        beta  = out["beta"] * temperature   # temperature scaling applied once
        df    = (2.0 * alpha).detach().cpu().numpy()
        scale = torch.sqrt(
            beta * (nu + 1.0) / (nu * alpha)).detach().cpu().numpy()
        loc   = gamma.detach().cpu().numpy()
        tail  = (1.0 - coverage) / 2.0
        lo    = torch.tensor(
            sp.t.ppf(tail,       df=df, loc=loc, scale=scale),
            dtype=torch.float32, device=x.device)
        hi    = torch.tensor(
            sp.t.ppf(1.0 - tail, df=df, loc=loc, scale=scale),
            dtype=torch.float32, device=x.device)
        return {**out,
                "ci_lower": torch.clamp(lo, min=0.0),
                "ci_upper": hi,
                "coverage": coverage}

    @torch.no_grad()
    def predict_tta(
        self,
        x:      torch.Tensor,
        scales: Tuple[int, ...] = (384, 448, 512), 
        flips:  bool = True,
    ) -> Dict[str, torch.Tensor]:
        native = x.shape[-1]
        views  = []
        for s in scales:
            v = F.interpolate(x, size=(s, s), mode="bilinear",
                              align_corners=False)
            if s != native:
                v = F.interpolate(v, size=(native, native), mode="bilinear",
                                  align_corners=False)
            views.append(v)
            if flips:
                views.append(torch.flip(v, dims=[-1]))
        gammas, ales, epis = [], [], []
        for v in views:
            out = self.forward(v)
            gammas.append(out["gamma"])
            ales.append(out["aleatoric"])
            epis.append(out["epistemic"])
        g = torch.stack(gammas).mean(0)
        a = torch.stack(ales).mean(0)
        e = torch.stack(epis).mean(0)
        return {"gamma": g, "aleatoric": a, "epistemic": e,
                "total_uncertainty": a + e, "n_views": len(views)}
