"""
Evaluation script.

Produces Table (main comparison, ICEL row),
reliability diagram, HITL curve, and the per-panicle predictions.csv consumed by
all analysis scripts. Raw NIG Student-t intervals; NO post-hoc rescaling.
Method: Amini et al., "Deep Evidential Regression," NeurIPS 2020.


Usage
----------------------------------------------------
python evaluation/eval.py \
    --root_dir   /path/to/images \
    --annotation /path/to/annotations.csv \
    --checkpoint /path/to/best_model.pth \
    --img_size   448 \
    --tta \
    --output_dir /path/to/output
"""

import sys, os, json, argparse, logging
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from models.evidential_cnn import EvidentialSeedCounter
from utils.dataset          import PanicleSeedDataset, PanicleAugmentation
from evaluation.metrics     import compute_metrics, print_metrics

logger = logging.getLogger(__name__)

COLORS = {
    "primary":   "#2563EB",
    "secondary": "#16A34A",
    "accent":    "#DC2626",
    "aleatoric": "#F59E0B",
    "epistemic": "#7C3AED",
    "ci":        "#BFDBFE",
}


# ─────────────────────────────────────────────────────────────────────────────
#  Inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def infer(model, loader, device, count_mean, count_std, use_tta, coverage):
    """
    Raw NIG Student-t interval computation (no post-hoc rescaling).

      - Point prediction: six-view TTA mean of gamma if --tta, else single gamma.
      - Interval + uncertainty: from the base-view NIG params only.
      - Student-t scale rebuilt from raw (nu, alpha, beta); endpoints
        denormalized to counts, THEN clamped at 0 counts (never in normalized
        space, which would pin the lower bound at the training mean).
    """
    from scipy.stats import t as _sp_t
    model.eval()
    preds, targets, ales, epis, los, his = [], [], [], [], [], []
    sigmas, dfs = [], []

    for imgs, counts, _ in loader:
        imgs = imgs.to(device)

        # Raw NIG params (single clean forward pass on the base view).
        raw = model(imgs)
        gamma = raw["gamma"]
        nu, alpha, beta = raw["nu"], raw["alpha"], raw["beta"]

        # Point prediction: TTA mean if requested, else single-pass gamma.
        if use_tta:
            pred_n = model.predict_tta(imgs)["gamma"]
        else:
            pred_n = gamma

        # Student-t half-width in NORMALISED units (raw beta, no temperature).
        scale  = torch.sqrt(beta * (nu + 1.0) / (nu * alpha))
        df     = (2.0 * alpha).clamp(min=1.0).detach().cpu().numpy()
        tq     = torch.as_tensor(
            _sp_t.ppf((1.0 + coverage) / 2.0, df=df),
            dtype=scale.dtype, device=scale.device)
        half_n = tq * scale

        # Denormalise EVERYTHING to counts first ...
        pred_c = pred_n * count_std + count_mean
        half_c = half_n * count_std               # a width scales by std only
        lo_c   = pred_c - half_c
        hi_c   = pred_c + half_c
        # ... THEN clamp at zero counts, both ends.
        lo_c = lo_c.clamp(min=0.0)
        hi_c = hi_c.clamp(min=0.0)

        preds.append(pred_c.cpu())
        targets.append(counts)
        ales.append((raw["aleatoric"] * count_std).cpu())
        epis.append((raw["epistemic"] * count_std).cpu())
        los.append(lo_c.cpu())
        his.append(hi_c.cpu())
        sigmas.append((scale * count_std).cpu())   # predictive SD in counts
        dfs.append(torch.as_tensor(df, dtype=torch.float32))

    ale = torch.cat(ales)
    epi = torch.cat(epis)
    return {
        "pred":      torch.cat(preds),
        "target":    torch.cat(targets),
        "aleatoric": ale,
        "epistemic": epi,
        "total_unc": ale + epi,
        "ci_lower":  torch.cat(los),
        "ci_upper":  torch.cat(his),
        "sigma":     torch.cat(sigmas),
        "df":        torch.cat(dfs),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_calibration(data, path):
    """Reliability diagram using the SAME Student-t predictive distribution the
    metrics use (per-sample sigma in count units, dof = 2*alpha). Raw NIG
    intervals, no post-hoc calibration."""
    from scipy import stats
    p  = data["pred"].numpy()
    t  = data["target"].numpy()
    sigma = data["sigma"].numpy().clip(min=1e-6)
    dof   = data["df"].numpy().clip(min=1.0)
    lv = np.linspace(0.05, 0.95, 19)
    em = []
    for l in lv:
        q  = stats.t.ppf((1.0 + l) / 2.0, df=dof)   # per-sample t-quantile
        lo = np.clip(p - q * sigma, 0.0, None)
        hi = np.clip(p + q * sigma, 0.0, None)
        em.append(np.mean((t >= lo) & (t <= hi)))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0,1],[0,1],"k--",lw=1.5,label="Perfect")
    ax.fill_between(lv, lv, em, alpha=0.15, color=COLORS["primary"])
    ax.plot(lv, em, "o-", color=COLORS["primary"], lw=2, ms=5, label="Model")
    ax.set(xlabel="Nominal coverage", ylabel="Empirical coverage",
           title="Reliability diagram (raw NIG intervals)",
           xlim=(0,1), ylim=(0,1))
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Calibration plot → {path}")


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
    ax.plot(fracs*100, maes, "-o", color=COLORS["primary"],
            lw=2, ms=4, label="MAE (retained)")
    ax.axhline(maes[0], ls="--", color=COLORS["accent"],
               lw=1.5, label="Baseline (all)")
    ax.fill_between(fracs*100, maes[0], maes,
                    where=[m < maes[0] for m in maes],
                    alpha=0.15, color=COLORS["secondary"])
    ax.set(xlabel="Fraction flagged (%)", ylabel="MAE on retained",
           title="Human-in-the-Loop Triage Curve")
    ax.legend(fontsize=10)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_uncertainty_vs_error(data, path):
    error = (data["pred"] - data["target"]).abs().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, unc, label, color in [
        (axes[0], data["aleatoric"].numpy(), "Aleatoric", COLORS["aleatoric"]),
        (axes[1], data["epistemic"].numpy(), "Epistemic", COLORS["epistemic"]),
    ]:
        ax.scatter(unc, error, alpha=0.3, s=10, color=color, edgecolors="none")
        try:
            from scipy.stats import pearsonr
            r, _ = pearsonr(unc, error)
        except Exception:
            r = float("nan")
        ax.set(xlabel=f"{label} uncertainty", ylabel="Absolute error",
               title=f"Pearson r = {r:.3f}")
        ax.spines[["top","right"]].set_visible(False)
    plt.suptitle("Uncertainty vs Prediction Error", fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_prediction_intervals(data, path, n=100):
    n       = min(n, len(data["pred"]))
    order   = torch.argsort(data["total_unc"])[:n]
    pred    = data["pred"][order].numpy()
    target  = data["target"][order].numpy()
    lo      = data["ci_lower"][order].numpy()
    hi      = data["ci_upper"][order].numpy()
    unc     = data["total_unc"][order].numpy()
    x       = np.arange(n)
    flagged = unc >= np.quantile(unc, 0.80)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(x, lo, hi, alpha=0.3, color=COLORS["ci"], label="95% CI")
    ax.plot(x, pred,   "-", color=COLORS["primary"], lw=1.5, label="Prediction")
    ax.plot(x, target, ".", color=COLORS["secondary"], ms=4, label="Ground truth")
    ax.scatter(x[flagged], pred[flagged], color=COLORS["accent"],
               zorder=5, s=18, label="Flagged (top 20%)")
    ax.set(xlabel="Sample (sorted by uncertainty)", ylabel="Seed count",
           title="Prediction Intervals — Sorted by Uncertainty")
    ax.legend(fontsize=9, ncol=4)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(cfg):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)s  %(message)s")
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load checkpoint ───────────────────────────────────────────
    ckpt = torch.load(cfg["checkpoint"], map_location=device)
    logger.info(f"Checkpoint : {cfg['checkpoint']}")
    logger.info(f"epoch={ckpt.get('epoch','?')}  "
                f"val_MAE={ckpt.get('val_mae','?')}")

    count_mean = ckpt.get("count_mean")
    count_std  = ckpt.get("count_std")
    backbone   = ckpt.get("backbone", "convnext_small")

    if count_mean is None:
        ns = Path(cfg["checkpoint"]).parent / "norm_stats.pth"
        if ns.exists():
            d = torch.load(ns, map_location="cpu")
            count_mean, count_std = d["count_mean"], d["count_std"]
    if count_mean is None:
        raise RuntimeError("count_mean not found in checkpoint.")

    logger.info(f"Norm       : mean={count_mean:.1f}  std={count_std:.1f}")
    logger.info(f"Intervals  : raw NIG Student-t (no post-hoc rescaling)")
    logger.info(f"Image size : {cfg['img_size']}px")

    # ── Model ─────────────────────────────────────────────────────
    model = EvidentialSeedCounter(backbone=backbone).to(device)
    model.load_state_dict(ckpt["state_dict"])

    # ── Data ──────────────────────────────────────────────────────
    ds = PanicleSeedDataset(
        root_dir   = cfg["root_dir"],
        annotation = cfg["annotation"],
        split      = "test",
        transform  = PanicleAugmentation(img_size=cfg["img_size"], mode="test",
                                          erase_prob=0.0))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    logger.info(f"Test images: {len(ds)}")

    # ── Inference (95% nominal, raw intervals) ────────────────────
    data = infer(model, loader, device, count_mean, count_std,
                 cfg["tta"], coverage=0.95)

    # ── Metrics ───────────────────────────────────────────────────
    metrics = compute_metrics(
        pred        = data["pred"],
        target      = data["target"],
        uncertainty = data["total_unc"],
        lo          = data["ci_lower"],
        hi          = data["ci_upper"],
        sigma       = data["sigma"],
        df          = data["df"])

    title = "Test Set — ConvNeXt-Small"
    if cfg["tta"]: title += " + TTA"
    title += " | raw NIG intervals (no post-hoc rescaling)"
    print_metrics(metrics, title=title)

    # ── Plots ─────────────────────────────────────────────────────
    plot_calibration(data, str(out_dir / "calibration.png"))
    plot_hitl_curve(data, str(out_dir / "hitl_curve.png"))
    plot_uncertainty_vs_error(data, str(out_dir / "uncertainty_vs_error.png"))
    plot_prediction_intervals(data, str(out_dir / "prediction_intervals.png"))

    # ── Save metrics ──────────────────────────────────────────────
    metrics["post_hoc_rescaling"] = "none"
    metrics["checkpoint"]         = cfg["checkpoint"]
    metrics["n_test"]             = len(ds)

    # ── Save predictions CSV ──────────────────────────────────────
    import pandas as _pd
    _ann  = _pd.read_csv(cfg["annotation"])
    _test = _ann[_ann["split"] == "test"].reset_index(drop=True)
    _img_paths = (_test["image_path"].tolist()
                  if "image_path" in _test.columns
                  else [f"img_{i}" for i in range(len(data["pred"]))])
    _sources   = (_test["source"].tolist()
                  if "source" in _test.columns
                  else ["unknown"] * len(data["pred"]))
    _df = _pd.DataFrame({
        "image_name":    [os.path.basename(str(p)) for p in _img_paths],
        "image_path":    _img_paths,
        "pred":          data["pred"].numpy(),
        "gt":            data["target"].numpy(),
        "error":         (data["pred"] - data["target"]).abs().numpy(),
        "aleatoric_unc": data["aleatoric"].numpy(),
        "epistemic_unc": data["epistemic"].numpy(),
        "total_unc":     data["total_unc"].numpy(),
        # interval columns -- what PICP/ECE were computed from, and what the
        # reliability figure uses (NOT total_unc, a smaller ranking signal).
        "ci_lower":      data["ci_lower"].numpy(),
        "ci_upper":      data["ci_upper"].numpy(),
        "sigma":         data["sigma"].numpy(),
        "df":            data["df"].numpy(),
        "source":        _sources,
    })
    _epi = _df["epistemic_unc"].values
    _p33, _p66 = float(np.percentile(_epi,33)), float(np.percentile(_epi,66))
    _df["confidence"]  = _df["epistemic_unc"].apply(
        lambda e: "High" if e<=_p33 else ("Medium" if e<=_p66 else "Low"))
    _df["hitl_action"] = _df["confidence"].apply(
        lambda c: "Auto-accept" if c=="High" else "Review")
    _df.to_csv(out_dir / "predictions.csv", index=False)
    logger.info(f"Predictions CSV → {out_dir / 'predictions.csv'}")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({k: round(float(v), 6)
                   if isinstance(v, (float, int)) else v
                   for k, v in metrics.items()}, f, indent=2)
    logger.info(f"Results → {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate main model (raw NIG intervals) on the test set")
    p.add_argument("--root_dir",    required=True)
    p.add_argument("--annotation",  required=True)
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--tta",         action="store_true")
    p.add_argument("--img_size",    type=int, default=448,
                   help="Input resolution (must match the trained model; 448)")
    p.add_argument("--output_dir",  default="eval_outputs/main")
    p.add_argument("--count_mean",  type=float, default=None)
    p.add_argument("--count_std",   type=float, default=None)
    return p.parse_args()


if __name__ == "__main__":
    evaluate(vars(parse_args()))
