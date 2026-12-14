"""

Eval for the learned-uncertainty post-hoc baselines (Gaussian-NLL and quantile/CQR heads). 
Writes same-schema predictions.csv with ci_lower/ci_upper. 
Produces the Gaussian-NLL and quantile rows of "Comparison to Post-hoc Calibration."
Methods: heteroscedastic Gaussian NLL — Nix & Weigend, ICNN 1994; Kendall & Gal,
NeurIPS 2017. Quantile/CQR — Koenker & Bassett, Econometrica 1978; Romano,
Patterson & Candès, "Conformalized Quantile Regression," NeurIPS 2019.


Usage
---------------------------------------------------------------
python eval_uncertainty_baseline.py \
    --checkpoint  /path/to/best_model.pth \
    --model_file  models/evidential_cnn.py \
    --root_dir    $ROOT --annotation $ANN \
    --img_size 448 --tta \
    --output_dir  /path/to/output/directory

    # CQR: conformalise the quantile model on the held-out calibration split
    python eval_uncertainty_baseline.py \
        --checkpoint /path/to/best_model.pth ... \
        --calib_csv  /path/to/validation.csv
"""
import argparse, importlib.util, json, logging, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.dataset import PanicleSeedDataset, PanicleAugmentation

logger = logging.getLogger(__name__)


# ── heads: MUST match train_uncertainty_baseline.py exactly ─────────────────
class GaussianHead(nn.Module):
    def __init__(self, in_dim=768, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, 1)
        self.lv = nn.Linear(hidden, 1)

    def forward(self, feat):
        h = self.trunk(feat)
        gamma = self.mu(h).squeeze(-1)
        log_var = self.lv(h).squeeze(-1).clamp(-10.0, 10.0)
        return {"gamma": gamma, "log_var": log_var,
                "total_uncertainty": torch.exp(0.5 * log_var)}


class QuantileHead(nn.Module):
    def __init__(self, in_dim=768, hidden=256, quantiles=(0.025, 0.5, 0.975)):
        super().__init__()
        self.quantiles = quantiles
        self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.out = nn.Linear(hidden, len(quantiles))

    def forward(self, feat):
        z = self.out(self.trunk(feat))
        return {"gamma": z[:, 1], "quantiles": z,
                "total_uncertainty": (z[:, 2] - z[:, 0]).abs()}


class BaselineCounter(nn.Module):
    def __init__(self, donor, head):
        super().__init__()
        self.feature_extractor = donor.feature_extractor
        self.dropout = donor.dropout
        self.nig_head = head          # named to match the training checkpoint

    def forward(self, x):
        f = self.feature_extractor(x)
        if f.dim() > 2:
            f = f.flatten(1)
        return self.nig_head(self.dropout(f))


def load_class(path, name="EvidentialSeedCounter"):
    spec = importlib.util.spec_from_file_location("um", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["um"] = m
    spec.loader.exec_module(m)
    return getattr(m, name)


# ── inference ───────────────────────────────────────────────────────────────
@torch.no_grad()
def infer(model, loader, device, method, tta_scales=None):
    """Return raw normalised outputs. TTA averages the point estimate only."""
    model.eval()
    G, LV, Q, T = [], [], [], []
    for imgs, counts, _ in loader:
        imgs = imgs.to(device)
        if tta_scales:
            views = []
            for s in tta_scales:
                x = torch.nn.functional.interpolate(
                    imgs, size=(s, s), mode="bilinear", align_corners=False)
                views += [x, torch.flip(x, dims=[3])]
            gs = [model(v)["gamma"] for v in views]
            gamma = torch.stack(gs).mean(0)
        else:
            gamma = None
        out = model(imgs)                       # base pass for uncertainty
        G.append((out["gamma"] if gamma is None else gamma).cpu())
        if method == "gaussian":
            LV.append(out["log_var"].cpu())
        else:
            Q.append(out["quantiles"].cpu())
        T.append(counts)
    res = {"gamma": torch.cat(G), "target": torch.cat(T)}
    if method == "gaussian":
        res["log_var"] = torch.cat(LV)
    else:
        res["quantiles"] = torch.cat(Q)
    return res


def build_intervals(res, method, cm, cs, coverage=0.95):
    """Denormalise to counts, THEN clip at zero (matches the main eval)."""
    pred = res["gamma"].numpy() * cs + cm
    if method == "gaussian":
        sigma = np.exp(0.5 * res["log_var"].numpy()) * cs
        half = norm.ppf(0.5 + coverage / 2) * sigma
        lo, hi = pred - half, pred + half
    else:
        q = res["quantiles"].numpy()
        lo = q[:, 0] * cs + cm
        hi = q[:, 2] * cs + cm
        sigma = (hi - lo) / (2 * norm.ppf(0.5 + coverage / 2))
    return pred, np.clip(lo, 0, None), np.clip(hi, 0, None), np.abs(sigma)


def conformalise(cal_lo, cal_hi, cal_y, lo, hi, coverage=0.95):
    """CQR (Romano et al. 2019): widen by the calibrated conformity quantile."""
    scores = np.maximum(cal_lo - cal_y, cal_y - cal_hi)
    n = len(scores)
    k = min(int(np.ceil((n + 1) * coverage)), n)
    q = np.sort(scores)[k - 1]
    return np.clip(lo - q, 0, None), np.clip(hi + q, 0, None), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model_file", required=True,
                    help="path to models/evidential_cnn.py (backbone donor)")
    ap.add_argument("--root_dir", required=True)
    ap.add_argument("--annotation", required=True)
    ap.add_argument("--calib_csv", default=None,
                    help="calibration annotation; enables CQR for quantile heads")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tta_scales", type=int, nargs="+", default=[384, 448, 512])
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--feat_dim", type=int, default=768)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--output_dir", required=True)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    method = ck.get("method")
    if method not in ("gaussian", "quantile"):
        sys.exit(f"checkpoint 'method' is {method!r}; expected gaussian/quantile")
    cm, cs = float(ck["count_mean"]), float(ck["count_std"])
    backbone = ck.get("backbone", "convnext_small")
    logger.info(f"method={method}  seed={ck.get('seed')}  "
                f"val_MAE={ck.get('val_mae','?')}  backbone={backbone}")
    logger.info(f"norm: mean={cm:.1f} std={cs:.1f}   img={a.img_size}  tta={a.tta}")

    Donor = load_class(a.model_file)
    donor = Donor(backbone=backbone, pretrained=False,
                  hidden_dim=a.hidden_dim).to(dev)
    head = (GaussianHead(a.feat_dim, a.hidden_dim) if method == "gaussian"
            else QuantileHead(a.feat_dim, a.hidden_dim))
    model = BaselineCounter(donor, head).to(dev)
    model.load_state_dict(ck["state_dict"])

    def make_loader(ann):
        ds = PanicleSeedDataset(
            root_dir=a.root_dir, annotation=ann, split="test",
            transform=PanicleAugmentation(img_size=a.img_size, mode="test",
                                          erase_prob=0.0))
        return ds, DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)

    ds, loader = make_loader(a.annotation)
    logger.info(f"test images: {len(ds)}")
    scales = a.tta_scales if a.tta else None
    res = infer(model, loader, dev, method, scales)
    pred, lo, hi, sigma = build_intervals(res, method, cm, cs, a.coverage)
    y = res["target"].numpy()

    # optional CQR for the quantile head
    q_adj = None
    if a.calib_csv and method == "quantile":
        _, cloader = make_loader(a.calib_csv)
        cres = infer(model, cloader, dev, method, scales)
        _, clo, chi, _ = build_intervals(cres, method, cm, cs, a.coverage)
        lo, hi, q_adj = conformalise(clo, chi, cres["target"].numpy(),
                                     lo, hi, a.coverage)
        logger.info(f"CQR conformity quantile: {q_adj:.1f} counts")

    mae = float(np.abs(pred - y).mean())
    rmse = float(np.sqrt(((pred - y) ** 2).mean()))
    r2 = float(1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))
    picp = float(np.mean((y >= lo) & (y <= hi)))
    mpiw = float(np.mean(hi - lo))
    al = 1 - a.coverage
    isc = float(np.mean((hi - lo)
                        + (2/al) * (lo - y) * (y < lo)
                        + (2/al) * (y - hi) * (y > hi)))

    print("\n" + "=" * 52)
    print(f"  {method.upper()}  (n={len(y)})")
    print("=" * 52)
    print(f"  MAE   {mae:8.2f}\n  RMSE  {rmse:8.2f}\n  R^2   {r2:8.3f}")
    print(f"  PICP  {picp:8.3f}\n  MPIW  {mpiw:8.1f}\n  IS    {isc:8.1f}")
    print("=" * 52)

    ann = pd.read_csv(a.annotation)
    tst = ann[ann["split"].astype(str).str.strip().str.lower() == "test"] \
            .reset_index(drop=True)
    n = len(y)
    df = pd.DataFrame({
        "image_name": (tst["image_name"].tolist()[:n] if "image_name" in tst
                       else [f"img_{i}" for i in range(n)]),
        "pred": pred, "gt": y,
        "error": np.abs(pred - y),
        "ci_lower": lo, "ci_upper": hi,
        "sigma": sigma,
        "df": np.full(n, np.nan),          # Gaussian/quantile: no Student-t dof
        "total_unc": sigma,
        "aleatoric_unc": sigma, "epistemic_unc": sigma,
        "source": (tst["source"].tolist()[:n] if "source" in tst
                   else ["unknown"] * n),
    })
    df.to_csv(out / "predictions.csv", index=False)
    json.dump({"model": method, "seed": ck.get("seed"), "n_test": n,
               "mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 4),
               "picp": round(picp, 4), "mpiw": round(mpiw, 2),
               "interval_score": round(isc, 2),
               "cqr_quantile": (None if q_adj is None else round(float(q_adj), 2))},
              open(out / "metrics.json", "w"), indent=2)
    logger.info(f"wrote {out}/predictions.csv and metrics.json")


if __name__ == "__main__":
    main()
