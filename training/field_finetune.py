"""
adapt the lab-trained evidential counter to field crops 


Metrics are computed from the model's Student-t interval (predict_interval),
identical to the lab test pipeline.


Usage
---------------------------------------------------------
python field_finetune.py \
    --lab_ckpt   /path/to/ICEL_lab_best_model.pth \
    --train_csv  /path/to/field_train.csv \
    --test_csv   /path/to/field_test.csv \
    --root_dir   /path/to/field/data \
    --model_file models/evidential_cnn.py \
    --out_dir    field_finetune_out/ \
    --epochs 40 --lr 1e-4


Produces paper Sec. "Behavior on Field Data."


"""
import argparse, importlib.util, sys, os, json, copy, re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


class FieldDataset(Dataset):
    def __init__(self, df, root, mean, std, train, size=448):
        self.df = df.reset_index(drop=True)
        self.root, self.mean, self.std = root, mean, std
        aug = [transforms.Resize((size, size))]
        if train:
            aug += [transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(20),
                    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)]
        aug += [transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        self.tf = transforms.Compose(aug)

    def __len__(self): return len(self.df)

    def _resolve(self, r):
        for c in [str(r.get("image_path", "")),
                  os.path.join(self.root, os.path.basename(str(r.get("image_path", "")))),
                  os.path.join(self.root, str(r.get("image_name", "")))]:
            if c and os.path.isfile(c): return c
        return None

    def __getitem__(self, i):
        r = self.df.iloc[i]
        p = self._resolve(r)
        if p is None: raise FileNotFoundError(r.get("image_path"))
        x = self.tf(Image.open(p).convert("RGB"))
        y = (float(r["seed_count"]) - self.mean) / self.std
        return x, torch.tensor(y, dtype=torch.float32), i


def load_class(path):
    spec = importlib.util.spec_from_file_location("um", path)
    m = importlib.util.module_from_spec(spec); sys.modules["um"] = m
    spec.loader.exec_module(m); return m.EvidentialSeedCounter


def nig_nll(g, nu, al, be, y):
    nu = nu.clamp(1e-4, 1e4); al = al.clamp(1.0 + 1e-4, 1e4); be = be.clamp(1e-3, 1e6)
    tb = 2.0 * be * (1.0 + nu)
    return (0.5 * torch.log(torch.tensor(np.pi) / nu) - al * torch.log(tb)
            + (al + 0.5) * torch.log(nu * (y - g) ** 2 + tb)
            + torch.lgamma(al) - torch.lgamma(al + 0.5)).mean()


@torch.no_grad()
def evaluate(model, df, root, fmean, fstd, device, coverage=0.95):
    """Per-IMAGE predict_interval -> denormalize -> metrics over all images.
    Single-image inference, exactly like the deployed / lab model: one image
    in, one count + interval out. No view aggregation."""
    model.eval()
    size = 448
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    recs = []
    for _, r in df.iterrows():
        p = None
        for c in [str(r.get("image_path", "")),
                  os.path.join(root, os.path.basename(str(r.get("image_path", "")))),
                  os.path.join(root, str(r.get("image_name", "")))]:
            if c and os.path.isfile(c): p = c; break
        if p is None: raise FileNotFoundError(r.get("image_path"))
        x = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
        out = model.predict_interval(x, coverage=coverage)
        g   = out["gamma"].item() * fstd + fmean          # denormalize to counts
        lo  = max(0.0, out["ci_lower"].item() * fstd + fmean)
        hi  = out["ci_upper"].item() * fstd + fmean
        recs.append({"image_name": r["image_name"], "true": float(r["seed_count"]),
                     "pred": g, "lo": lo, "hi": hi})
    d = pd.DataFrame(recs)
    y, pr, lo, hi = d["true"].values, d["pred"].values, d["lo"].values, d["hi"].values
    mae  = float(np.mean(np.abs(pr - y)))
    rmse = float(np.sqrt(np.mean((pr - y) ** 2)))
    covered = (y >= lo) & (y <= hi)
    picp = float(np.mean(covered))
    mpiw = float(np.mean(hi - lo))
    ece  = float(abs(picp - coverage))   # coarse calibration gap at nominal level
    ss_res = np.sum((y - pr) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"n_images": len(d), "mae": mae, "rmse": rmse, "r2": r2,
            "picp": picp, "mpiw": mpiw, "ece_at_nominal": ece,
            "n_covered": int(covered.sum())}, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab_ckpt", required=True)
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--root_dir", required=True)
    ap.add_argument("--model_file", required=True)
    ap.add_argument("--out_dir", default="field_finetune_out")
    ap.add_argument("--backbone", default="convnext_small")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mse_w", type=float, default=0.5)
    ap.add_argument("--coverage", type=float, default=0.95)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(args.train_csv); te = pd.read_csv(args.test_csv)
    for d in (tr, te): d["seed_count"] = pd.to_numeric(d["seed_count"], errors="coerce")
    tr = tr.dropna(subset=["seed_count"]); te = te.dropna(subset=["seed_count"])

    print("=" * 64)
    print(f"TRAIN: {len(tr)} field images")
    print(f"TEST : {len(te)} field images")
    print("!! n is small: report as a PRELIMINARY field-adaptation probe.")
    print("!! Metrics are PER IMAGE (single-image inference, like the main model).")
    print("=" * 64)

    # field normalization from TRAIN only
    fmean = float(tr["seed_count"].mean())
    fstd  = float(tr["seed_count"].std() if len(tr) > 1 else 1.0)
    lab = torch.load(args.lab_ckpt, map_location=device, weights_only=False)
    print(f"lab   norm : {lab.get('count_mean', float('nan')):.1f} / {lab.get('count_std', float('nan')):.1f}")
    print(f"field norm : {fmean:.1f} / {fstd:.1f}  (fit on train)\n")

    Model = load_class(args.model_file)
    model = Model(backbone=args.backbone, pretrained=False).to(device)
    model.load_state_dict(lab["state_dict"])

    # ---- BEFORE adaptation (lab head, field normalization) ----
    before, _ = evaluate(model, te, args.root_dir, fmean, fstd, device, args.coverage)
    print("BEFORE finetuning (lab head, field-centred):")
    print(f"  n={before['n_images']}  MAE={before['mae']:.1f}  R2={before['r2']:.3f}  "
          f"PICP={before['picp']:.3f}  MPIW={before['mpiw']:.1f}  "
          f"|PICP-.95|={before['ece_at_nominal']:.3f}\n")

    # ---- finetune NIG head only, backbone frozen, FIXED epochs ----
    for p in model.feature_extractor.parameters(): p.requires_grad = False
    params = list(model.nig_head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    print(f"trainable params: {sum(p.numel() for p in params)/1e6:.3f}M (backbone frozen)")
    tr_dl = DataLoader(FieldDataset(tr, args.root_dir, fmean, fstd, True),
                       batch_size=4, shuffle=True, num_workers=2)
    for ep in range(args.epochs):
        model.train()
        # keep frozen backbone in eval mode (no BN/dropout drift in features)
        model.feature_extractor.eval()
        for x, y, _ in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            g, nu, al, be = out["gamma"], out["nu"], out["alpha"], out["beta"]
            loss = nig_nll(g, nu, al, be, y) + args.mse_w * F.mse_loss(g, y)
            loss.backward(); opt.step()
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  epoch {ep:3d}  train loss {loss.item():.3f}")

    # ---- AFTER adaptation ----
    after, gtab = evaluate(model, te, args.root_dir, fmean, fstd, device, args.coverage)
    print("\nAFTER finetuning (field head, final epoch, no val-selection):")
    print(f"  n={after['n_images']}  MAE={after['mae']:.1f}  R2={after['r2']:.3f}  "
          f"PICP={after['picp']:.3f}  MPIW={after['mpiw']:.1f}  "
          f"|PICP-.95|={after['ece_at_nominal']:.3f}\n")

    print("=" * 64)
    print("SUMMARY (per image, field TEST set)   before -> after")
    print(f"  MAE   {before['mae']:8.1f}  ->  {after['mae']:8.1f}")
    print(f"  RMSE  {before['rmse']:8.1f}  ->  {after['rmse']:8.1f}")
    print(f"  R2    {before['r2']:8.3f}  ->  {after['r2']:8.3f}")
    print(f"  ECE   {before['ece_at_nominal']:8.3f}  ->  {after['ece_at_nominal']:8.3f}   (|PICP-nominal|)")
    print(f"  PICP  {before['picp']:8.3f}  ->  {after['picp']:8.3f}   (nominal {args.coverage})")
    print(f"  MPIW  {before['mpiw']:8.1f}  ->  {after['mpiw']:8.1f}")
    print("=" * 64)

    # ---- save a FULL checkpoint, byte-compatible with the training format,
    #      so eval_fixed_patched.py runs on it exactly like the lab test set ----
    full_ckpt = {
        "epoch":         args.epochs,
        "state_dict":    model.state_dict(),      # frozen backbone + finetuned NIG head
        "val_mae":       float(after["mae"]),
        "count_mean":    fmean,                    # FIELD normalization
        "count_std":     fstd,
        "backbone":      args.backbone,
        "seed":          0,
        "select_smooth": 1,
        "config":        {**lab.get("config", {}),
                          "note": "field-finetuned; NIG head only, backbone frozen",
                          "field_finetune": True,
                          "n_field_train": len(tr),
                          "field_count_mean": fmean, "field_count_std": fstd},
        "torch_version": torch.__version__,
    }
    torch.save(full_ckpt, Path(args.out_dir) / "field_full_model.pth")
    print(f"\nsaved FULL checkpoint: {args.out_dir}/field_full_model.pth")
    print(f"  field norm baked in: count_mean={fmean:.2f} count_std={fstd:.2f}")
    print(f"\nRun your standard eval pipeline on it (pass FIELD norm explicitly):")
    print(f"  python evaluation/eval_fixed_patched.py \\")
    print(f"    --checkpoint {args.out_dir}/field_full_model.pth \\")
    print(f"    --root_dir {args.root_dir} \\")
    print(f"    --annotation {args.test_csv} \\")
    print(f"    --img_size 448 --tta \\")
    print(f"    --count_mean {fmean:.4f} --count_std {fstd:.4f} \\")
    print(f"    --output_dir eval_outputs/field_test/")

    gtab.to_csv(Path(args.out_dir) / "field_test_per_image.csv", index=False)
    with open(Path(args.out_dir) / "field_calibration_result.json", "w") as f:
        json.dump({"n_train_images": len(tr), "n_test_images": len(te),
                   "coverage_nominal": args.coverage,
                   "before": before, "after": after,
                   "field_mean": fmean, "field_std": fstd,
                   "caveat": "preliminary; frozen backbone, NIG head finetuned, "
                             "fixed epochs (no val selection), per-panicle metrics, "
                             "small n."}, f, indent=2)
    print(f"\nsaved: {args.out_dir}/field_calibration_result.json")
    print("      + field_test_per_image.csv (per-image preds/intervals)")


if __name__ == "__main__":
    main()
