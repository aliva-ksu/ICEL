"""
Plain regression baseline: ConvNeXt-Small + MSE loss, deterministic point
estimate, no uncertainty. Serves as the no-uncertainty reference.

No uncertainty, no NIG, just a single scalar output trained with MSE loss.
Used as the weakest baseline to show what you lose without uncertainty.

Output dict matches EvidentialSeedCounter interface so evaluate_baselines.py
works without any changes:
  out["gamma"]            — point prediction (same as pred)
  out["aleatoric"]        — zeros (no uncertainty)
  out["epistemic"]        — zeros (no uncertainty)
  out["total_uncertainty"]— zeros (no uncertainty)



"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict


class PlainRegressionCounter(nn.Module):
    """
    ConvNeXt-Small backbone + single linear head.
    Trained with MSE loss. No uncertainty output.
    """

    def __init__(
        self,
        backbone:   str  = "convnext_small",
        pretrained: bool = True,
        hidden_dim: int  = 256,
        dropout_p:  float = 0.3,
    ):
        super().__init__()
        self.backbone_name = backbone

        if backbone == "convnext_small":
            base = models.convnext_small(
                weights="IMAGENET1K_V1" if pretrained else None)
            self.feature_extractor = nn.Sequential(
                base.features, nn.AdaptiveAvgPool2d(1))
            feat_dim = 768

        elif backbone == "resnet50":
            base = models.resnet50(
                weights="IMAGENET1K_V2" if pretrained else None)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-1])
            feat_dim = 2048

        elif backbone == "resnet101":
            base = models.resnet101(
                weights="IMAGENET1K_V2" if pretrained else None)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-1])
            feat_dim = 2048

        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.dropout = nn.Dropout(p=dropout_p)
        self.head    = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.feature_extractor(x)
        if feat.dim() == 4:
            feat = feat.flatten(1)
        feat  = self.dropout(feat)
        gamma = self.head(feat).squeeze(-1)

        zeros = torch.zeros_like(gamma)
        return {
            "gamma":             gamma,
            "aleatoric":         zeros,
            "epistemic":         zeros,
            "total_uncertainty": zeros,
            # NIG params set to safe defaults so nothing crashes downstream
            "nu":    torch.ones_like(gamma),
            "alpha": torch.ones_like(gamma) * 2.0,
            "beta":  torch.zeros_like(gamma),
        }

    @torch.no_grad()
    def predict_tta(
        self,
        x:      torch.Tensor,
        scales: tuple = (192, 224, 256),
        flips:  bool  = True,
    ) -> Dict[str, torch.Tensor]:
        """TTA for plain regression — averages gamma across views."""
        native = x.shape[-1]
        views  = []
        for s in scales:
            v = F.interpolate(x, size=(s, s), mode="bilinear",
                              align_corners=False)
            if s != native:
                v = F.interpolate(v, size=(native, native),
                                  mode="bilinear", align_corners=False)
            views.append(v)
            if flips:
                views.append(torch.flip(v, dims=[-1]))

        gammas = []
        for v in views:
            out = self.forward(v)
            gammas.append(out["gamma"])

        g = torch.stack(gammas).mean(0)
        z = torch.zeros_like(g)
        return {
            "gamma":             g,
            "aleatoric":         z,
            "epistemic":         z,
            "total_uncertainty": z,
            "n_views":           len(views),
        }
