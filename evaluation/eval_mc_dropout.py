"""
Evaluate MC Dropout baseline checkpoint.

Runs T=50 stochastic forward passes per image.
Mean = prediction, Std = uncertainty estimate.
Produces the MC Dropout row.
Method: Gal & Ghahramani, "Dropout as a Bayesian Approximation," ICML 2016.


Usage
-----
!python evaluation/eval_mc_dropout.py \
    --checkpoint /path/to/best_model.pth \
    --root_dir   /path/to/labeled_all_data \
    --annotation /path/to/annotation.csv \
    --output_dir /path/to//output/directory \
    --mc_samples 50
"""

import sys, os, json, argparse, logging
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from models.mc_dropout  import MCDropoutSeedCounter
from utils.dataset       import PanicleSeedDataset, PanicleAugmentation
from evaluation.metrics  import compute_metrics, print_metrics

logger = logging.getLogger(__name__)

COLORS = {"primary": "#2563EB", "secondary": "#16A34A",
          "accent": "#DC2626", "unc": "#F59E0B"}


def infer_mc(model, loader, device, count_mean, count_std, mc_samples):
    """Run MC Dropout inference — model.train() keeps dropout active."""
    model.train()   # keep dropout active
    preds, targets, stds = [], [], []
    with torch.no_grad():
        for imgs, counts, _ in loader:
            imgs = imgs.to(device)
            samples = []
            for _ in range(mc_samples):
                out = model(imgs)
                samples.append(out["gamma"].cpu())
            stack = torch.stack(samples, dim=0)   # [T, B]
            mean  = stack.mean(0)
            std   = stack.std(0)
            preds.append(mean  * count_std + count_mean)
            stds.append(std    * count_std)
            targets.append(counts)
    model.eval()
    pred = torch.cat(preds)
    std  = torch.cat(stds)
    # Gaussian 95% interval from MC std, clamped at 0 counts (both ends).
    z = 1.959963985
    lo = (pred - z * std).clamp(min=0.0)
    hi = (pred + z * std).clamp(min=0.0)
    return {
        "pred":      pred,
        "target":    torch.cat(targets),
        "total_unc": std,          # MC std = uncertainty proxy
        "sigma":     std,          # same thing, named for compute_metrics
        "ci_lower":  lo,
        "ci_upper":  hi,
    }


def plot_pred_vs_gt(data, path):
    p, t = data["pred"].numpy(), data["target"].numpy()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(t, p, alpha=0.3, s=8, color=COLORS["primary"], edgecolors="none")
    lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5)
    mae = float(np.abs(p - t).mean())
    ax.set(xlabel="Ground truth", ylabel="Prediction",
           title=f"MC Dropout — MAE={mae:.1f}")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_hitl_curve(data, path):
    pred, target, unc = data["pred"], data["target"], data["total_unc"]
    fracs = np.linspace(0.0, 0.5, 51)
    maes  = []
    for f in fracs:
        if f == 0:
            maes.append((pred - target).abs().mean().item())
        else:
            keep = unc < torch.quantile(unc, 1 - f)
            maes.append((pred[keep] - target[keep]).abs().mean().item()
                        if keep.any() else float("nan"))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fracs * 100, maes, "-o", color=COLORS["primary"], lw=2, ms=4)
    ax.axhline(maes[0], ls="--", color=COLORS["accent"], lw=1.5,
               label=f"Baseline MAE={maes[0]:.1f}")
    ax.set(xlabel="Fraction flagged (%)", ylabel="MAE on retained",
           title="MC Dropout — HITL Triage Curve")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_unc_vs_error(data, path):
    error = (data["pred"] - data["target"]).abs().numpy()
    unc   = data["total_unc"].numpy()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(unc, error, alpha=0.3, s=8, color=COLORS["unc"],
               edgecolors="none")
    from scipy.stats import pearsonr
    r, _ = pearsonr(unc, error)
    ax.set(xlabel="MC Dropout std (uncertainty)", ylabel="Absolute error",
           title=f"Pearson r = {r:.3f}")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def evaluate(cfg):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)s  %(message)s")
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(cfg["checkpoint"], map_location=device,
                      weights_only=False)
    count_mean = ckpt.get("count_mean")
    count_std  = ckpt.get("count_std")
    if count_mean is None:
        ns = Path(cfg["checkpoint"]).parent / "norm_stats.pth"
        d  = torch.load(ns, map_location="cpu", weights_only=False)
        count_mean, count_std = d["count_mean"], d["count_std"]

    backbone   = ckpt.get("backbone", "convnext_small")
    mc_samples = cfg.get("mc_samples", 50)
    logger.info(f"Checkpoint : {cfg['checkpoint']}")
    logger.info(f"val_MAE    : {ckpt.get('val_mae','?'):.1f}")
    logger.info(f"MC samples : {mc_samples}")
    logger.info(f"Norm       : mean={count_mean:.1f}  std={count_std:.1f}")
    logger.info(f"Image size : {cfg["img_size"]}px")

    model = MCDropoutSeedCounter(backbone=backbone).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ds = PanicleSeedDataset(
        root_dir=cfg["root_dir"], annotation=cfg["annotation"],
        split="test",
        transform=PanicleAugmentation(img_size=cfg["img_size"], mode="test", erase_prob=0.0))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    logger.info(f"Test images: {len(ds)}")

    data    = infer_mc(model, loader, device, count_mean, count_std, mc_samples)
    metrics = compute_metrics(pred=data["pred"], target=data["target"],
                              uncertainty=data["total_unc"],
                              lo=data["ci_lower"], hi=data["ci_upper"],
                              sigma=data["sigma"], df=None)  # Gaussian: MC has no Student-t
    print_metrics(metrics,
                  title=f"Test Set — MC Dropout (T={mc_samples})")

    plot_pred_vs_gt(data,     str(out_dir / "pred_vs_gt.png"))
    plot_hitl_curve(data,     str(out_dir / "hitl_curve.png"))
    plot_unc_vs_error(data,   str(out_dir / "unc_vs_error.png"))


    # ── Save predictions CSV ──────────────────────────────────────────────
    import pandas as _pd, numpy as _np, os as _os
    _ann  = _pd.read_csv(cfg["annotation"])
    _test = _ann[_ann["split"] == "test"].reset_index(drop=True)
    _img_paths = (_test["image_path"].tolist()
                  if "image_path" in _test.columns
                  else [f"img_{i}" for i in range(len(data["pred"]))])
    _sources   = (_test["source"].tolist()
                  if "source" in _test.columns
                  else ["unknown"] * len(data["pred"]))
    _unc  = data["total_unc"].numpy()
    _p33, _p66 = float(_np.percentile(_unc,33)), float(_np.percentile(_unc,66))
    _conf = ["High" if e<=_p33 else ("Medium" if e<=_p66 else "Low")
             for e in _unc]
    _pred_df = _pd.DataFrame({
        "image_name":    [_os.path.basename(str(p)) for p in _img_paths],
        "image_path":    _img_paths,
        "pred":          data["pred"].numpy(),
        "gt":            data["target"].numpy(),
        "error":         (data["pred"] - data["target"]).abs().numpy(),
        "aleatoric_unc": _unc,
        "epistemic_unc": _unc,
        "total_unc":     _unc,
        # interval columns (for MC, sigma == MC std == total_unc); saved
        # explicitly so the reliability figure reads a consistent schema.
        "ci_lower":      data["ci_lower"].numpy(),
        "ci_upper":      data["ci_upper"].numpy(),
        "sigma":         data["sigma"].numpy(),
        "df":            _np.full(len(_unc), _np.nan),  # Gaussian: no Student-t dof
        "source":        _sources,
        "confidence":    _conf,
        "hitl_action":   ["Auto-accept" if c=="High" else "Review" for c in _conf],
    })
    _pred_df.to_csv(out_dir / "predictions.csv", index=False)
    logger.info(f"Predictions CSV → {out_dir / 'predictions.csv'}")

    result = {
        "model": "mc_dropout", "mc_samples": mc_samples,
        "checkpoint": cfg["checkpoint"], "n_test": len(ds),
        "mae":              round(metrics["mae"],  2),
        "rmse":             round(metrics["rmse"], 2),
        "r2":               round(metrics["r2"],   4),
        "ece":              round(metrics.get("ece", 0),  4),
        "picp":             round(metrics.get("picp", 0), 4),
        "hitl_improvement": round(
            metrics.get("hitl_improvement", 0) * 100, 1),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Results → {out_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--root_dir",    required=True)
    p.add_argument("--annotation",  required=True)
    p.add_argument("--img_size",   type=int, default=224,
                   help="Input resolution (default 224; use 448 for 448px model)")
    p.add_argument("--output_dir",  default="eval_outputs/mc_dropout")
    p.add_argument("--mc_samples",  type=int, default=50)
    return p.parse_args()


if __name__ == "__main__":
    evaluate(vars(parse_args()))
