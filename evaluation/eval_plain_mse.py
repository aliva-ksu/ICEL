"""
Evaluate Plain MSE baseline checkpoint (point prediction, no intervals).
Writes predictions.csv (pred, gt)
Produces the Plain MSE row (main comparison).

Usage
-----
!python evaluation/eval_plain_mse.py \
    --checkpoint /path/to/best_model.pth \
    --root_dir   /path/to/labeled_all_data \
    --annotation /path/to/annotation.csv \
    --output_dir /path/to/output/directory
"""

import sys, os, json, argparse, logging
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from models.plain_regression import PlainRegressionCounter
from utils.dataset            import PanicleSeedDataset, PanicleAugmentation
from evaluation.metrics       import compute_metrics, print_metrics

logger = logging.getLogger(__name__)


@torch.no_grad()
def infer(model, loader, device, count_mean, count_std):
    model.eval()
    preds, targets = [], []
    for imgs, counts, _ in loader:
        out = model(imgs.to(device))
        preds.append((out["gamma"] * count_std + count_mean).cpu())
        targets.append(counts)
    return {"pred": torch.cat(preds), "target": torch.cat(targets)}


def plot_pred_vs_gt(data, path):
    p, t = data["pred"].numpy(), data["target"].numpy()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(t, p, alpha=0.3, s=8, color="#2563EB", edgecolors="none")
    lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="Perfect")
    mae = float(np.abs(p - t).mean())
    ax.set(xlabel="Ground truth", ylabel="Prediction",
           title=f"Plain MSE — MAE={mae:.1f}")
    ax.legend()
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

    backbone = ckpt.get("backbone", "convnext_small")
    logger.info(f"Checkpoint : {cfg['checkpoint']}")
    logger.info(f"val_MAE    : {ckpt.get('val_mae','?'):.1f}")
    logger.info(f"Backbone   : {backbone}")
    logger.info(f"Norm       : mean={count_mean:.1f}  std={count_std:.1f}")
    logger.info(f"Image size : {cfg["img_size"]}px")

    model = PlainRegressionCounter(backbone=backbone).to(device)
    model.load_state_dict(ckpt["state_dict"])

    ds = PanicleSeedDataset(
        root_dir=cfg["root_dir"], annotation=cfg["annotation"],
        split="test",
        transform=PanicleAugmentation(img_size=cfg["img_size"], mode="test", erase_prob=0.0))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    logger.info(f"Test images: {len(ds)}")

    data    = infer(model, loader, device, count_mean, count_std)
    zeros   = torch.zeros_like(data["pred"])
    metrics = compute_metrics(pred=data["pred"], target=data["target"],
                              uncertainty=zeros)
    print_metrics(metrics, title="Test Set — Plain MSE (no uncertainty)")
    plot_pred_vs_gt(data, str(out_dir / "pred_vs_gt.png"))

    # save predictions.csv (pred, gt) -- needed by conformal_baselines.py.
    # Plain MSE has no intervals, so only point predictions are saved.
    import pandas as _pd
    _pd.DataFrame({
        "pred": data["pred"].numpy(),
        "gt":   data["target"].numpy(),
    }).to_csv(out_dir / "predictions.csv", index=False)
    logger.info(f"Wrote {out_dir/'predictions.csv'} ({len(data['pred'])} rows)")

    result = {
        "model": "plain_mse", "checkpoint": cfg["checkpoint"],
        "n_test": len(ds),
        "mae":    round(metrics["mae"],  2),
        "rmse":   round(metrics["rmse"], 2),
        "r2":     round(metrics["r2"],   4),
        "ece":    None, "picp": None, "hitl_improvement": None,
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
    p.add_argument("--output_dir",  default="eval_outputs/plain_mse")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(vars(parse_args()))
