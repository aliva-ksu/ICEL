"""
Trains the learned-uncertainty POST-HOC-comparison baselines

Replicates the ICEL pipeline exactly (same dataset, augmentation, two-stage
warm-up + Mean Teacher schedule, optimizers, EMA, early stopping, AMP, grad
clipping, checkpoint format) and changes ONLY the head and loss, so the
comparison is fair.

Methods
-------
  gaussian  -> heteroscedastic Gaussian NLL (mean + log-variance)
               [Nix & Weigend, "Estimating the mean and variance...", ICNN 1994;
                Kendall & Gal, "What Uncertainties Do We Need...", NeurIPS 2017]
  quantile  -> quantile regression via pinball loss; conformalize for CQR
               [Koenker & Bassett, "Regression Quantiles," Econometrica 1978;
                Romano, Patterson, Candes, "Conformalized Quantile Regression,"
                NeurIPS 2019]


Usage
--------------------------------------------------------------
python train_uncertainty_baseline.py \
    --method gaussian --seed 0 \
    --root_dir       /path/to/your/images \
    --annotation     /path/to/your/annotations.csv \
    --unlabeled_dir  /path/to/your/unlabeled \
    --backbone convnext_small --batch_size 16 --img_size 448 \
    --warmup_epochs 20 --warmup_lr 1e-3 \
    --mt_epochs 180 --mt_lr 1e-4 --weight_decay 1e-3 \
    --consistency_weight 0.05 --unlabeled_subsample 2000 \
    --checkpoint_dir checkpoints_gaussian_448_seed0


Produces "Comparison to Post-hoc Calibration" (Gaussian-NLL, quantile rows) in paper

"""

import sys, os, time, copy, random, logging, argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from models.evidential_cnn import EvidentialSeedCounter      # backbone donor
from utils.dataset         import PanicleSeedDataset, PanicleAugmentation
from evaluation.metrics    import compute_metrics

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════
#  HEADS
# ═════════════════════════════════════════════════════════════════════
class GaussianHead(nn.Module):
    """Heteroscedastic Gaussian: mean + log-variance, per-sample sigma."""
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
    """Predicts (q_lo, q_med, q_hi); interval width proxies uncertainty."""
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
    def __init__(self, backbone_donor, head):
        super().__init__()
        self.feature_extractor = backbone_donor.feature_extractor
        self.dropout           = backbone_donor.dropout
        self.nig_head          = head

    def forward(self, x):
        f = self.feature_extractor(x)
        if f.dim() > 2:
            f = f.flatten(1)
        return self.nig_head(self.dropout(f))


# ═════════════════════════════════════════════════════════════════════
#  LOSSES  -- signature (out, y_norm, epoch) -> (loss, breakdown)
# ═════════════════════════════════════════════════════════════════════
class GaussianNLLLoss(nn.Module):
    def __init__(self, anneal_epochs=200, mse_w=1.0):
        super().__init__()
        self.anneal_epochs, self.mse_w = anneal_epochs, mse_w

    def forward(self, out, y, epoch=0):
        mu, lv = out["gamma"], out["log_var"]
        nll = 0.5 * (lv + (y - mu) ** 2 * torch.exp(-lv)).mean()
        w = max(0.0, 1.0 - epoch / self.anneal_epochs)
        mse = F.mse_loss(mu, y)
        return nll + self.mse_w * w * mse, {"nll": nll.item(), "mse": mse.item()}


class PinballLoss(nn.Module):
    def __init__(self, quantiles=(0.025, 0.5, 0.975), anneal_epochs=200, mse_w=1.0):
        super().__init__()
        self.q, self.anneal_epochs, self.mse_w = quantiles, anneal_epochs, mse_w

    def forward(self, out, y, epoch=0):
        z, yy = out["quantiles"], y.unsqueeze(-1)
        parts = []
        for i, q in enumerate(self.q):
            e = yy - z[:, i:i + 1]
            parts.append(torch.maximum(q * e, (q - 1) * e))
        pin = torch.cat(parts, -1).mean()
        w = max(0.0, 1.0 - epoch / self.anneal_epochs)
        mse = F.mse_loss(z[:, 1], y)
        return pin + self.mse_w * w * mse, {"pinball": pin.item(), "mse": mse.item()}


# ═════════════════════════════════════════════════════════════════════
#  UNLABELED DATA
# ═════════════════════════════════════════════════════════════════════
class UnlabeledPanicleDataset(Dataset):
    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(self, image_dirs, img_size=448, subsample=None):
        if isinstance(image_dirs, str):
            image_dirs = [image_dirs]
        paths = []
        for d in image_dirs:
            for ext in ("*.jpg", "*.JPG", "*.png", "*.PNG", "*.jpeg"):
                paths += list(Path(d).glob(ext))
        if not paths:
            raise FileNotFoundError(f"No images found in: {image_dirs}")
        self.all_paths = sorted(paths)
        self.subsample = subsample
        self.paths = self._draw()
        self.student_aug = transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(45),
            transforms.ColorJitter(brightness=0.5, contrast=0.5,
                                   saturation=0.3, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(self._MEAN, self._STD),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.3), value="random"),
        ])
        self.teacher_aug = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(self._MEAN, self._STD),
        ])

    def _draw(self):
        if self.subsample and self.subsample < len(self.all_paths):
            return random.sample(self.all_paths, self.subsample)
        return self.all_paths

    def resample(self): self.paths = self._draw()
    def __len__(self):  return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.student_aug(img), self.teacher_aug(img)


# ═════════════════════════════════════════════════════════════════════
#  HELPERS
# ═════════════════════════════════════════════════════════════════════
def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def update_ema(student, teacher, alpha=0.999):
    with torch.no_grad():
        for tp, sp in zip(teacher.parameters(), student.parameters()):
            tp.data = alpha * tp.data + (1.0 - alpha) * sp.data


def opt_warmup(model, lr, wd):
    return AdamW([{"params": model.nig_head.parameters(), "lr": lr},
                  {"params": model.dropout.parameters(),  "lr": lr}],
                 weight_decay=wd)


def opt_mt(model, lr, wd):
    return AdamW([{"params": model.feature_extractor.parameters(), "lr": lr * 0.1},
                  {"params": model.nig_head.parameters(),          "lr": lr},
                  {"params": model.dropout.parameters(),           "lr": lr}],
                 weight_decay=wd)


def write_log(path, line):
    with open(path, "a") as f: f.write(line + "\n")


def validate(model, loader, device, count_mean, count_std):
    model.eval()
    preds, targets, uncs = [], [], []
    with torch.no_grad():
        for imgs, counts, _ in loader:
            out = model(imgs.to(device))
            preds.append((out["gamma"] * count_std + count_mean).cpu())
            targets.append(counts)
            uncs.append((out["total_uncertainty"] * count_std).cpu())
    return compute_metrics(torch.cat(preds), torch.cat(targets), torch.cat(uncs))


def freeze_backbone(model):
    for p in model.feature_extractor.parameters(): p.requires_grad = False
    for p in model.nig_head.parameters():          p.requires_grad = True
    for p in model.dropout.parameters():           p.requires_grad = True


def unfreeze_all(model):
    for p in model.parameters(): p.requires_grad = True


# ═════════════════════════════════════════════════════════════════════
#  STAGE 1 — supervised warm-up
# ═════════════════════════════════════════════════════════════════════
def stage1(model, loaders, criterion, device, cm, cs, cfg, log_path):
    freeze_backbone(model)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*60}\n  STAGE 1 — warm-up ({n/1e6:.2f}M trainable)"
          f"\n  Epochs {cfg['warmup_epochs']}  LR {cfg['warmup_lr']}\n{'='*60}\n")
    write_log(log_path, f"\nSTAGE 1 warm-up ({n/1e6:.2f}M params)")

    optimizer = opt_warmup(model, cfg["warmup_lr"], cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best, best_state, bad = float("inf"), None, 0

    for ep in range(1, cfg["warmup_epochs"] + 1):
        t0 = time.time(); model.train()
        for imgs, counts, _ in loaders["train"]:
            imgs = imgs.to(device)
            y = ((counts - cm) / cs).to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type == "cuda")):
                loss, _ = criterion(model(imgs), y, epoch=ep)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()

        v = validate(model, loaders["val"], device, cm, cs)
        scheduler.step(v["mae"])
        mark = ""
        if v["mae"] < best:
            best, best_state, bad, mark = v["mae"], copy.deepcopy(model.state_dict()), 0, " *"
        else:
            bad += 1
        line = (f"[S1] {ep:03d}/{cfg['warmup_epochs']}  MAE={v['mae']:.1f}  "
                f"R2={v.get('r2',0):.3f}  best={best:.1f}  "
                f"[{time.time()-t0:.1f}s]{mark}")
        print(line); write_log(log_path, line)
        if bad >= cfg["warmup_patience"]:
            print(f"  Stage 1 early stop at epoch {ep}"); break

    if best_state: model.load_state_dict(best_state)
    torch.save({"epoch": "warmup", "state_dict": model.state_dict(),
                "val_mae": best, "count_mean": cm, "count_std": cs,
                "backbone": cfg["backbone"], "method": cfg["method"]},
               os.path.join(cfg["checkpoint_dir"], "warmup_best.pth"))
    print(f"\n  Stage 1 done. Best MAE={best:.1f}\n")
    return best


# ═════════════════════════════════════════════════════════════════════
#  STAGE 2 — Mean Teacher
# ═════════════════════════════════════════════════════════════════════
def stage2(model, loaders, unlabeled_ds, criterion, device, cm, cs, cfg, log_path):
    teacher = copy.deepcopy(model).to(device)
    for p in teacher.parameters(): p.requires_grad = False
    unfreeze_all(model)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{'='*60}\n  STAGE 2 — Mean Teacher ({n/1e6:.2f}M trainable)"
          f"\n  Epochs {cfg['mt_epochs']}  LR {cfg['mt_lr']}  "
          f"cw={cfg['consistency_weight']}\n{'='*60}\n")
    write_log(log_path, f"\nSTAGE 2 Mean Teacher ({n/1e6:.2f}M params)")

    optimizer = opt_mt(model, cfg["mt_lr"], cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best, bad = float("inf"), 0

    def make_ul():
        return DataLoader(unlabeled_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=cfg["num_workers"], pin_memory=True,
                          drop_last=True)

    for ep in range(1, cfg["mt_epochs"] + 1):
        t0 = time.time()
        if cfg.get("unlabeled_subsample"): unlabeled_ds.resample()
        ul = iter(make_ul())
        model.train(); teacher.eval()
        cw = cfg["consistency_weight"] * min(ep / 20.0, 1.0)

        for imgs, counts, _ in loaders["train"]:
            imgs = imgs.to(device)
            y = ((counts - cm) / cs).to(device)
            try:    u_s, u_t = next(ul)
            except StopIteration:
                ul = iter(make_ul()); u_s, u_t = next(ul)
            u_s, u_t = u_s.to(device), u_t.to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type == "cuda")):
                sup, _ = criterion(model(imgs), y, epoch=ep)
                s_u = model(u_s)
                with torch.no_grad(): t_u = teacher(u_t)
                cons  = F.mse_loss(s_u["gamma"], t_u["gamma"].detach())
                total = sup + cw * cons
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()
            update_ema(model, teacher, alpha=cfg["ema_alpha"])

        v = validate(teacher, loaders["val"], device, cm, cs)
        scheduler.step(v["mae"])
        mark = ""
        if v["mae"] < best:
            best, bad, mark = v["mae"], 0, " *"
            torch.save({"epoch": ep, "state_dict": teacher.state_dict(),
                        "val_mae": best, "count_mean": cm, "count_std": cs,
                        "backbone": cfg["backbone"], "method": cfg["method"],
                        "seed": cfg["seed"]},
                       os.path.join(cfg["checkpoint_dir"], "best_model.pth"))
        else:
            bad += 1
        line = (f"[S2] {ep:03d}/{cfg['mt_epochs']}  MAE={v['mae']:.1f}  "
                f"R2={v.get('r2',0):.3f}  best={best:.1f}  "
                f"[{time.time()-t0:.1f}s]{mark}")
        print(line); write_log(log_path, line)
        if bad >= cfg["patience"]:
            print(f"\n  Early stopping at epoch {ep}."); break

    print(f"\n{'='*60}\n  Done. Best val MAE = {best:.1f}\n{'='*60}\n")
    return best


# ═════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════
def train(cfg):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    device = get_device()
    set_seed(cfg["seed"])

    print(f"\n{'='*60}")
    print(f"  Device   : {device}")
    print(f"  Method   : {cfg['method']}   seed={cfg['seed']}")
    print(f"  Backbone : {cfg['backbone']}   img={cfg['img_size']}")
    print(f"{'='*60}\n")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    loaders, ds = {}, {}
    for split in ("train", "val", "test"):
        ds[split] = PanicleSeedDataset(
            root_dir=cfg["root_dir"], annotation=cfg["annotation"], split=split,
            transform=PanicleAugmentation(
                img_size=cfg["img_size"], mode=split,
                erase_prob=0.5 if split == "train" else 0.0))
        loaders[split] = DataLoader(
            ds[split], batch_size=cfg["batch_size"], shuffle=(split == "train"),
            num_workers=cfg["num_workers"], pin_memory=True,
            drop_last=(split == "train"))

    counts = torch.tensor(ds["train"].counts)
    cm, cs = counts.mean().item(), counts.std().item()

    unlabeled_ds = UnlabeledPanicleDataset(
        image_dirs=cfg["unlabeled_dir"], img_size=cfg["img_size"],
        subsample=cfg.get("unlabeled_subsample"))

    print(f"  Labeled  : {len(ds['train'])} train / {len(ds['val'])} val "
          f"/ {len(ds['test'])} test")
    print(f"  Unlabeled: {len(unlabeled_ds.all_paths)} pool")
    print(f"  Norm     : mean={cm:.1f}  std={cs:.1f}\n")

    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(cfg["checkpoint_dir"], "training_log.txt")
    torch.save({"count_mean": cm, "count_std": cs},
               os.path.join(cfg["checkpoint_dir"], "norm_stats.pth"))
    write_log(log_path, f"method={cfg['method']} seed={cfg['seed']} "
                        f"backbone={cfg['backbone']} img={cfg['img_size']}")

    donor = EvidentialSeedCounter(
        backbone=cfg["backbone"], pretrained=True,
        hidden_dim=cfg["hidden_dim"], dropout_p=cfg["dropout_p"]).to(device)

    total_epochs = cfg["warmup_epochs"] + cfg["mt_epochs"]
    if cfg["method"] == "gaussian":
        head = GaussianHead(cfg["feat_dim"], cfg["hidden_dim"])
        criterion = GaussianNLLLoss(anneal_epochs=total_epochs)
    else:
        head = QuantileHead(cfg["feat_dim"], cfg["hidden_dim"])
        criterion = PinballLoss(anneal_epochs=total_epochs)

    model = BaselineCounter(donor, head).to(device)

    stage1(model, loaders, criterion, device, cm, cs, cfg, log_path)
    stage2(model, loaders, unlabeled_ds, criterion, device, cm, cs, cfg, log_path)


def parse_args():
    p = argparse.ArgumentParser(description="Standalone uncertainty-baseline trainer")
    p.add_argument("--method", choices=["gaussian", "quantile"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root_dir", required=True)
    p.add_argument("--annotation", required=True)
    p.add_argument("--unlabeled_dir", required=True, nargs="+")
    p.add_argument("--backbone", default="convnext_small")
    p.add_argument("--feat_dim", type=int, default=768,
                   help="pooled backbone dim (768 for convnext_small)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--img_size", type=int, default=448)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout_p", type=float, default=0.3)
    p.add_argument("--warmup_epochs", type=int, default=20)
    p.add_argument("--warmup_lr", type=float, default=1e-3)
    p.add_argument("--warmup_patience", type=int, default=8)
    p.add_argument("--mt_epochs", type=int, default=180)
    p.add_argument("--mt_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--ema_alpha", type=float, default=0.999)
    p.add_argument("--consistency_weight", type=float, default=0.05)
    p.add_argument("--unlabeled_subsample", type=int, default=2000)
    p.add_argument("--checkpoint_dir", default="checkpoints_baseline")
    return p.parse_args()


if __name__ == "__main__":
    cfg = vars(parse_args())
    if cfg["unlabeled_subsample"] == 0:
        cfg["unlabeled_subsample"] = None
    train(cfg)
