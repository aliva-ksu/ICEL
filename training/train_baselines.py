"""
Unified baseline training script.

Trains one of four configurations:
  plain_mse       -> Plain regression (plain_regression.py)
  mc_dropout      -> MC Dropout [Gal & Ghahramani, ICML 2016]
  edr_supervised  -> Evidential, supervised only [Amini et al., NeurIPS 2020]
  edr_mt          -> Evidential + Mean Teacher [Tarvainen & Valpola, 2017]


Baselines use the STANDARD evidential loss (losses.py), NOT ICEL.

Usage
---------------------------------------------------------
# Baseline 1 — Plain MSE
python training/train_baselines.py \
    --mode plain_mse \
    --root_dir /path/to/your/images --annotation /path/to/your/annotations.csv \
    --unlabeled_dir /path/to/your/unlabeled --backbone convnext_small \
    --checkpoint_dir checkpoints_plain_mse

# Baseline 2 — MC Dropout
python training/train_baselines.py \
    --mode mc_dropout \
    --root_dir /path/to/your/images --annotation /path/to/your/annotations.csv \
    --unlabeled_dir /path/to/your/unlabeled --backbone convnext_small \
    --checkpoint_dir checkpoints_mc_dropout

# Baseline 3 — EDR supervised only
python training/train_baselines.py \
    --mode edr_supervised \
    --root_dir /path/to/your/images --annotation /path/to/your/annotations.csv \
    --unlabeled_dir /path/to/your/unlabeled --backbone convnext_small \
    --checkpoint_dir checkpoints_edr_supervised

# Baseline 4 — EDR + Mean Teacher
python training/train_baselines.py \
    --mode edr_mt \
    --root_dir /path/to/your/images --annotation /path/to/your/annotations.csv \
    --unlabeled_dir /path/to/your/unlabeled --backbone convnext_small \
    --checkpoint_dir checkpoints_edr_mt

Produces paper Table: main comparison, baseline rows.


"""

import sys, os, time, copy, random, logging, argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from models.evidential_cnn  import EvidentialSeedCounter
from models.mc_dropout       import MCDropoutSeedCounter
from models.losses           import EvidentialLoss
from utils.dataset           import PanicleSeedDataset, PanicleAugmentation
from evaluation.metrics      import compute_metrics

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Reproducibility + smoothed checkpoint selection
# ─────────────────────────────────────────────────────────────────────────────
import numpy as _np


def set_seed(seed: int, deterministic: bool = False):
    """Seed every RNG that affects training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    """Seed each DataLoader worker so augmentation order is reproducible."""
    s = torch.initial_seed() % 2 ** 32
    _np.random.seed(s)
    random.seed(s)


class Selector:

    def __init__(self, window: int = 1):
        self.window = max(1, int(window))
        self.hist = []
        self.best = float("inf")

    def update(self, value: float) -> bool:
        self.hist.append(float(value))
        w = self.hist[-self.window:]
        score = float(_np.median(w)) if len(w) == self.window else float(value)
        if score < self.best:
            self.best = score
            return True
        return False


# ─────────────────────────────────────────────────────────────────────────────
#  Import plain regression here (separate file in models/)
# ─────────────────────────────────────────────────────────────────────────────

try:
    from models.plain_regression import PlainRegressionCounter
except ImportError:
    PlainRegressionCounter = None


# ─────────────────────────────────────────────────────────────────────────────
#  Unlabeled dataset
# ─────────────────────────────────────────────────────────────────────────────

class UnlabeledDataset(Dataset):
    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(self, image_dirs, img_size=224, subsample=None):
        if isinstance(image_dirs, str):
            image_dirs = [image_dirs]
        all_paths = []
        for d in image_dirs:
            for ext in ("*.jpg","*.JPG","*.png","*.PNG"):
                all_paths += list(Path(d).glob(ext))
        if not all_paths:
            raise FileNotFoundError(f"No images found in {image_dirs}")
        self.all_paths = sorted(all_paths)
        self.subsample = subsample
        self.paths     = self._draw()
        self.s_aug = transforms.Compose([
            transforms.Resize((img_size+32, img_size+32)),  # +32 prevents OOM at 448
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(self._MEAN, self._STD),
            transforms.RandomErasing(p=0.4),
        ])
        self.t_aug = transforms.Compose([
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
        return self.s_aug(img), self.t_aug(img)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():  return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def update_ema(student, teacher, alpha=0.999):
    with torch.no_grad():
        for tp, sp in zip(teacher.parameters(), student.parameters()):
            tp.data = alpha * tp.data + (1.0 - alpha) * sp.data


def build_optimizer(model, lr, wd, differential=True):
    if differential and hasattr(model, "feature_extractor"):
        return AdamW([
            {"params": model.feature_extractor.parameters(), "lr": lr * 0.1},
            {"params": [p for n, p in model.named_parameters()
                        if "feature_extractor" not in n], "lr": lr},
        ], weight_decay=wd)
    return AdamW(model.parameters(), lr=lr, weight_decay=wd)


def write_log(path, line):
    with open(path, "a") as f: f.write(line + "\n")


def validate(model, loader, device, count_mean, count_std, mode):
    model.eval() if mode != "mc_dropout" else model.train()
    preds, targets, uncs = [], [], []
    with torch.no_grad():
        for imgs, counts, _ in loader:
            imgs = imgs.to(device)
            if mode == "mc_dropout":
                out  = model.predict_mc(imgs, T=20)
                pred = out["mean"]
                unc  = out["std"]
            else:
                out  = model(imgs)
                pred = out["gamma"]
                unc  = out["total_uncertainty"]
            preds.append((pred * count_std + count_mean).cpu())
            targets.append(counts)
            uncs.append((unc * count_std).cpu())
    return compute_metrics(torch.cat(preds), torch.cat(targets), torch.cat(uncs))


def freeze_backbone(model):
    if hasattr(model, "feature_extractor"):
        for p in model.feature_extractor.parameters():
            p.requires_grad = False


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


def save_best(state, checkpoint_dir):
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(checkpoint_dir, "best_model.pth")
    torch.save(state, path)
    print(f"  -> Saved best: {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1 — Supervised warm-up (shared across all modes)
# ─────────────────────────────────────────────────────────────────────────────

def warmup_stage(model, loaders, criterion, device,
                 count_mean, count_std, cfg, log_path, mode):
    freeze_backbone(model)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*55}")
    print(f"  [{mode.upper()}] Stage 1 — Warm-up  ({n/1e6:.2f}M params)")
    print(f"{'='*55}\n")
    write_log(log_path, f"\n[{mode}] Stage 1 warm-up ({n/1e6:.2f}M)")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["warmup_lr"], weight_decay=cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    scaler    = torch.amp.GradScaler("cuda", enabled=(device.type=="cuda"))

    best_mae, best_state, patience_cnt = float("inf"), None, 0
    selector = Selector(cfg.get("select_smooth", 1))

    for epoch in range(1, cfg["warmup_epochs"] + 1):
        t0 = time.time()
        model.train()
        for imgs, counts, _ in loaders["train"]:
            imgs   = imgs.to(device)
            counts_n = ((counts - count_mean) / count_std).to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type=="cuda")):
                out  = model(imgs)
                pred = out["gamma"]
                if mode == "plain_mse" or mode == "mc_dropout":
                    loss = F.mse_loss(pred, counts_n)
                else:
                    loss, _ = criterion(out, counts_n, epoch=epoch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()

        val   = validate(model, loaders["val"], device, count_mean, count_std, mode)
        mae   = val["mae"]
        r2    = val.get("r2", 0.0)
        scheduler.step(mae)

        if selector.update(mae):
            best_mae, best_state = mae, copy.deepcopy(model.state_dict())
            patience_cnt = 0; marker = " *"
        else:
            patience_cnt += 1; marker = ""

        line = (f"[S1-{mode}] {epoch:03d}/{cfg['warmup_epochs']}  "
                f"MAE={mae:.1f}  R2={r2:.3f}  best={best_mae:.1f}  "
                f"[{time.time()-t0:.1f}s]{marker}")
        print(line); write_log(log_path, line)

        if patience_cnt >= cfg["warmup_patience"]: break

    if best_state: model.load_state_dict(best_state)
    print(f"  Stage 1 done. Best MAE={best_mae:.1f}\n")
    return best_mae


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2A — Fine-tune without Mean Teacher (plain_mse, mc_dropout, edr_supervised)
# ─────────────────────────────────────────────────────────────────────────────

def finetune_stage(model, loaders, criterion, device,
                   count_mean, count_std, cfg, log_path, mode):
    unfreeze_all(model)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [{mode.upper()}] Stage 2 — Fine-tune  ({n/1e6:.2f}M params)\n")
    write_log(log_path, f"[{mode}] Stage 2 fine-tune ({n/1e6:.2f}M)")

    optimizer = build_optimizer(model, cfg["mt_lr"], cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    scaler    = torch.amp.GradScaler("cuda", enabled=(device.type=="cuda"))

    best_mae, patience_cnt = float("inf"), 0
    selector = Selector(cfg.get("select_smooth", 1))

    for epoch in range(1, cfg["mt_epochs"] + 1):
        t0 = time.time()
        model.train()
        for imgs, counts, _ in loaders["train"]:
            imgs     = imgs.to(device)
            counts_n = ((counts - count_mean) / count_std).to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type=="cuda")):
                out  = model(imgs)
                pred = out["gamma"]
                if mode == "plain_mse" or mode == "mc_dropout":
                    loss = F.mse_loss(pred, counts_n)
                else:
                    loss, _ = criterion(out, counts_n, epoch=epoch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()

        val  = validate(model, loaders["val"], device, count_mean, count_std, mode)
        mae  = val["mae"]
        r2   = val.get("r2", 0.0)
        ece  = val.get("ece", 0.0)
        scheduler.step(mae)
        is_best = selector.update(mae)

        if is_best:
            best_mae = mae; patience_cnt = 0; marker = " *"
            save_best(
                {"epoch": epoch, "state_dict": model.state_dict(),
                 "val_mae": mae, "count_mean": count_mean,
                 "count_std": count_std, "backbone": cfg["backbone"],
                 "mode": mode},
                cfg["checkpoint_dir"])
        else:
            patience_cnt += 1; marker = ""

        line = (f"[S2-{mode}] {epoch:03d}/{cfg['mt_epochs']}  "
                f"MAE={mae:.1f}  R2={r2:.3f}  ECE={ece:.4f}  "
                f"best={best_mae:.1f}{marker}  [{time.time()-t0:.1f}s]")
        print(f"[S2-{mode}] {epoch:03d}  MAE={mae:.1f}  R2={r2:.3f}  "
              f"best={best_mae:.1f}{marker}")
        write_log(log_path, line)

        if patience_cnt >= cfg["patience"]:
            print(f"  Early stop at epoch {epoch}.")
            break

    print(f"\n  Done. Best val MAE={best_mae:.1f}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2B — Mean Teacher (edr_mt only)
# ─────────────────────────────────────────────────────────────────────────────

def mean_teacher_stage(model, loaders, unlabeled_ds, criterion, device,
                       count_mean, count_std, cfg, log_path):
    teacher = copy.deepcopy(model).to(device)
    for p in teacher.parameters(): p.requires_grad = False

    unfreeze_all(model)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [EDR_MT] Stage 2 — Mean Teacher  ({n/1e6:.2f}M params)\n")
    write_log(log_path, f"[edr_mt] Stage 2 Mean Teacher ({n/1e6:.2f}M)")

    optimizer = build_optimizer(model, cfg["mt_lr"], cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    scaler    = torch.amp.GradScaler("cuda", enabled=(device.type=="cuda"))

    best_mae, patience_cnt = float("inf"), 0
    selector = Selector(cfg.get("select_smooth", 1))
    subsample = cfg.get("unlabeled_subsample")

    def make_ul(): return DataLoader(unlabeled_ds, batch_size=cfg["batch_size"],
                                     shuffle=True, num_workers=cfg["num_workers"],
                                     pin_memory=True, drop_last=True)

    cw = cfg["consistency_weight"]

    for epoch in range(1, cfg["mt_epochs"] + 1):
        t0 = time.time()
        if subsample: unlabeled_ds.resample()
        ul_iter = iter(make_ul())
        model.train(); teacher.eval()
        run_sup = run_cons = n_s = 0

        for imgs, counts, _ in loaders["train"]:
            imgs     = imgs.to(device)
            counts_n = ((counts - count_mean) / count_std).to(device)
            try: u_s, u_t = next(ul_iter)
            except StopIteration:
                ul_iter  = iter(make_ul())
                u_s, u_t = next(ul_iter)
            u_s, u_t = u_s.to(device), u_t.to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type=="cuda")):
                s_out       = model(imgs)
                sup_loss, _ = criterion(s_out, counts_n, epoch=epoch)
                s_u         = model(u_s)
                with torch.no_grad(): t_u = teacher(u_t)
                cons  = F.mse_loss(s_u["gamma"], t_u["gamma"].detach())
                total = sup_loss + cw * min(epoch/20.0, 1.0) * cons

            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()
            update_ema(model, teacher, alpha=cfg["ema_alpha"])
            b = imgs.size(0)
            run_sup  += sup_loss.item() * b
            run_cons += cons.item()     * b
            n_s      += b

        val    = validate(teacher, loaders["val"], device, count_mean, count_std, "edr_mt")
        mae    = val["mae"]
        r2     = val.get("r2", 0.0)
        ece    = val.get("ece", 0.0)
        is_best = selector.update(mae)
        scheduler.step(mae)

        if is_best:
            best_mae = mae; patience_cnt = 0; marker = " *"
            save_best(
                {"epoch": epoch, "state_dict": teacher.state_dict(),
                 "val_mae": mae, "count_mean": count_mean,
                 "count_std": count_std, "backbone": cfg["backbone"],
                 "mode": "edr_mt"},
                cfg["checkpoint_dir"])
        else:
            patience_cnt += 1; marker = ""

        print(f"[S2-edr_mt] {epoch:03d}  MAE={mae:.1f}  R2={r2:.3f}  "
              f"ECE={ece:.4f}  best={best_mae:.1f}{marker}")
        write_log(log_path,
                  f"[S2-edr_mt] {epoch:03d}  MAE={mae:.1f}  ECE={ece:.4f}  "
                  f"sup={run_sup/n_s:.4f}  cons={run_cons/n_s:.4f}  "
                  f"time={time.time()-t0:.1f}s{marker}")

        if patience_cnt >= cfg["patience"]:
            print(f"  Early stop at epoch {epoch}."); break

    print(f"\n  Done. Best val MAE={best_mae:.1f}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg):
    set_seed(cfg['seed'], cfg.get('deterministic', False))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    mode   = cfg["mode"]
    device = get_device()

    print(f"\n{'='*55}")
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark        = True
    print(f"  Mode   : {mode}")
    print(f"{'='*55}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    loaders, ds = {}, {}
    for split in ("train", "val", "test"):
        ds[split] = PanicleSeedDataset(
            root_dir   = cfg["root_dir"],
            annotation = cfg["annotation"],
            split      = split,
            transform  = PanicleAugmentation(
                img_size   = cfg["img_size"],
                mode       = split,
                erase_prob = 0.5 if split == "train" else 0.0),
        )
        loaders[split] = DataLoader(
            ds[split], batch_size=cfg["batch_size"],
            shuffle=(split=="train"), num_workers=cfg["num_workers"],
            pin_memory=True, drop_last=(split=="train"),
        )

    counts     = torch.tensor(ds["train"].counts)
    count_mean = counts.mean().item()
    count_std  = counts.std().item()

    print(f"  Labeled: {len(ds['train'])} train / "
          f"{len(ds['val'])} val / {len(ds['test'])} test")
    print(f"  Norm: mean={count_mean:.1f}  std={count_std:.1f}\n")

    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(cfg["checkpoint_dir"], "training_log.txt")
    torch.save({"count_mean": count_mean, "count_std": count_std},
               os.path.join(cfg["checkpoint_dir"], "norm_stats.pth"))
    write_log(log_path, f"mode={mode}  backbone={cfg['backbone']}  "
              f"warmup_lr={cfg['warmup_lr']}  mt_lr={cfg['mt_lr']}  "
              f"bs={cfg['batch_size']}")

    # ── Model ─────────────────────────────────────────────────────────────────
    if mode == "plain_mse":
        if PlainRegressionCounter is None:
            raise ImportError("Copy models/plain_regression.py to your project")
        model = PlainRegressionCounter(backbone=cfg["backbone"]).to(device)
    elif mode == "mc_dropout":
        model = MCDropoutSeedCounter(backbone=cfg["backbone"]).to(device)
    else:
        model = EvidentialSeedCounter(
            backbone=cfg["backbone"], hidden_dim=cfg["hidden_dim"],
            dropout_p=cfg["dropout_p"]).to(device)

    criterion = EvidentialLoss(
        lam=cfg["lambda_reg"], count_mse=True,
        anneal_epochs=cfg["warmup_epochs"] + cfg["mt_epochs"])

    # ── Unlabeled data (only needed for edr_mt) ───────────────────────────────
    unlabeled_ds = None
    if mode == "edr_mt":
        unlabeled_ds = UnlabeledDataset(
            image_dirs = cfg["unlabeled_dir"],
            img_size   = cfg["img_size"],
            subsample  = cfg.get("unlabeled_subsample"),
        )
        print(f"  Unlabeled: {len(unlabeled_ds.all_paths)} images "
              f"(subsample={cfg.get('unlabeled_subsample','all')})\n")

    # ── Stage 1: warm-up ──────────────────────────────────────────────────────
    warmup_stage(model, loaders, criterion, device,
                 count_mean, count_std, cfg, log_path, mode)

    # ── Stage 2: depends on mode ──────────────────────────────────────────────
    if mode == "edr_mt":
        mean_teacher_stage(model, loaders, unlabeled_ds, criterion,
                           device, count_mean, count_std, cfg, log_path)
    else:
        finetune_stage(model, loaders, criterion, device,
                       count_mean, count_std, cfg, log_path, mode)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True,
                   choices=["plain_mse", "mc_dropout", "edr_supervised", "edr_mt"])
    p.add_argument("--root_dir",             required=True)
    p.add_argument("--annotation",           required=True)
    p.add_argument("--unlabeled_dir",        nargs="+", default=[])
    p.add_argument("--backbone",             default="convnext_small")
    p.add_argument("--batch_size",           type=int,   default=8)
    p.add_argument("--img_size",             type=int,   default=448)
    p.add_argument("--num_workers",          type=int,   default=4)
    p.add_argument("--hidden_dim",           type=int,   default=256)
    p.add_argument("--dropout_p",            type=float, default=0.3)
    p.add_argument("--lambda_reg",           type=float, default=0.01)
    p.add_argument("--warmup_epochs",        type=int,   default=20)
    p.add_argument("--warmup_lr",            type=float, default=1e-3)
    p.add_argument("--warmup_patience",      type=int,   default=8)
    p.add_argument("--mt_epochs",            type=int,   default=180)
    p.add_argument("--mt_lr",                type=float, default=1e-4)
    p.add_argument("--weight_decay",         type=float, default=1e-3)
    p.add_argument("--patience",             type=int,   default=40)
    p.add_argument("--ema_alpha",            type=float, default=0.999)
    p.add_argument("--consistency_weight",   type=float, default=0.3)
    p.add_argument("--unlabeled_subsample",  type=int,   default=2000)
    p.add_argument("--seed",                 type=int,   default=0)
    p.add_argument("--select_smooth",        type=int,   default=3,
                   help="median window for checkpoint selection; 1 = plain "
                        "best-epoch. MUST match the main model for fairness.")
    p.add_argument("--deterministic",        action="store_true")
    p.add_argument("--checkpoint_dir",       required=True)
    return p.parse_args()


if __name__ == "__main__":
    cfg = vars(parse_args())
    if cfg["unlabeled_subsample"] == 0:
        cfg["unlabeled_subsample"] = None
    train(cfg)
