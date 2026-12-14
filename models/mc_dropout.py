"""

MC Dropout baseline: ConvNeXt-Small + persistent dropout; 
uncertainty via T stochastic forward passes at inference.

Reference: Gal & Ghahramani, "Dropout as a Bayesian Approximation" (ICML 2016)

At inference, dropout is kept active and the model is run T times.
The mean of the T predictions is the point estimate; the standard
deviation is the uncertainty proxy (cannot decompose into aleatoric
vs. epistemic unlike the evidential model).

Reference: Gal & Ghahramani. "Dropout as a Bayesian Approximation:
Representing Model Uncertainty in Deep Learning," ICML 2016.


"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict


class MCDropoutSeedCounter(nn.Module):
    """
    ConvNeXt-Small backbone + regression head with persistent dropout.

    Dropout is active during BOTH training and inference; call
    model.train() before any forward pass (including at test time).
    """

    def __init__(
        self,
        backbone:   str   = "convnext_small",
        pretrained: bool  = True,
        hidden_dim: int   = 256,
        dropout_p:  float = 0.3,
    ):
        super().__init__()

        if backbone == "convnext_small":
            base = models.convnext_small(
                weights="IMAGENET1K_V1" if pretrained else None)
            self.feature_extractor = nn.Sequential(
                base.features, nn.AdaptiveAvgPool2d(1))
            in_feat = 768
        elif backbone == "resnet50":
            base = models.resnet50(
                weights="IMAGENET1K_V2" if pretrained else None)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-1])
            in_feat = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.dropout = nn.Dropout(p=dropout_p)
        self.fc1     = nn.Linear(in_feat, hidden_dim)
        self.fc2     = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.feature_extractor(x).flatten(1)
        feat = self.dropout(feat)
        feat = F.relu(self.fc1(feat))
        feat = self.dropout(feat)
        pred = self.fc2(feat).squeeze(1)
        return {"gamma": pred, "total_uncertainty": torch.zeros_like(pred)}

    @torch.no_grad()
    def predict_mc(
        self,
        x: torch.Tensor,
        T: int = 50,
        coverage: float = 0.95,
    ) -> Dict[str, torch.Tensor]:
        """
        Run T stochastic forward passes with dropout active.

        Returns
        -------
        mean, std, ci_lower, ci_upper  — all in normalized space
        """
        self.train()   # activate dropout at inference
        preds = torch.stack([self.forward(x)["gamma"] for _ in range(T)], dim=0)
        self.eval()

        mean = preds.mean(0)
        std  = preds.std(0)

        from scipy import stats as scipy_stats
        import numpy as np
        tail   = (1.0 - coverage) / 2.0
        z      = scipy_stats.norm.ppf(1.0 - tail)
        lo     = torch.clamp(mean - z * std, min=0.0)
        hi     = mean + z * std

        return {"mean": mean, "std": std, "ci_lower": lo, "ci_upper": hi}
