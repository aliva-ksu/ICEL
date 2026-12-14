"""
Ablation Study Runner

Tests contribution of each component by removing one at a time.
All runs use the same dataset, backbone, and training budget.


Ablation configurations:
  A1 — Full model (reference)                            [final model]
  A2 — No Mean Teacher (supervised only)                 [ablates MT]
  [Mean Teacher: Tarvainen & Valpola, NeurIPS 2017.]
  A3 — No interval score loss (IS_w=0)                   [ablates V2 loss]
  A4 — No calibration weight (calib_w=0)                 [ablates calib]
  A5 — No TTA at inference (same checkpoint as A1)       [ablates TTA]
  A6 — ResNet-50 backbone                                [ablates backbone]
  A7 — No warmup stage                                   [ablates warmup]

Usage
---------------------------------------------------------
python ablation/run_ablation.py --config A2 \\
    --root_dir /your/images --annotation /your/annotations.csv \\
    --unlabeled_dir /your/unlabeled \\
    --base_dir /path/to/save/checkpoints



Produces paper Ablation table rows A1-A7.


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

from models.evidential_cnn import EvidentialSeedCounter
from models.losses_v2       import EvidentialLossV2 as EvidentialLoss
from utils.dataset          import PanicleSeedDataset, PanicleAugmentation
from evaluation.metrics     import compute_metrics

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Reproducibility + smoothed checkpoint selection
# ─────────────────────────────────────────────────────────────────────────────
import numpy as _np


def set_seed(seed: int, deterministic: bool = False):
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
    s = torch.initial_seed() % 2 ** 32
    _np.random.seed(s)
    random.seed(s)


class Selector:
    """Checkpoint selection on a median-smoothed validation curve.
    window <= 1 reproduces plain best-epoch selection exactly."""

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

try:
    from models.plain_regression import PlainRegressionCounter
except ImportError:
    PlainRegressionCounter = None


# ─────────────────────────────────────────────────────────────────────────────
#  Ablation configurations
# ─────────────────────────────────────────────────────────────────────────────

ABLATION_CONFIGS = {
    "A1": {
        "name":               "Full V2 model (reference)",
        "backbone":           "convnext_small",
        "use_mt":             True,
        "consistency_weight": 0.05,   # your final config
        "lambda_reg":         0.2,    # your final config
        "calibration_weight": 0.3,    # your final config
        "interval_weight":    0.5,    # your final config
        "warmup_epochs":      20,
        "use_tta":            False,   # no TTA = final reported result
        "plain_mse":          False,
        "checkpoint_dir":     "checkpoints_ablation_A1_full_v2",
    },
    "A2": {
        "name":               "No Mean Teacher",
        "backbone":           "convnext_small",
        "use_mt":             False,   # <-- ablated
        "consistency_weight": 0.0,
        "lambda_reg":         0.2,
        "calibration_weight": 0.3,
        "interval_weight":    0.5,
        "warmup_epochs":      20,
        "use_tta":            False,
        "plain_mse":          False,
        "checkpoint_dir":     "checkpoints_ablation_A2_no_mt",
    },
    "A3": {
        "name":               "No interval score (IS_w=0)",
        "backbone":           "convnext_small",
        "use_mt":             True,
        "consistency_weight": 0.05,
        "lambda_reg":         0.2,
        "calibration_weight": 0.3,
        "interval_weight":    0.0,    # <-- ablated: remove interval loss
        "warmup_epochs":      20,
        "use_tta":            False,
        "plain_mse":          False,
        "checkpoint_dir":     "checkpoints_ablation_A3_no_IS",
    },
    "A4": {
        "name":               "No calibration weight",
        "backbone":           "convnext_small",
        "use_mt":             True,
        "consistency_weight": 0.05,
        "lambda_reg":         0.2,
        "calibration_weight": 0.0,    # <-- ablated: remove calib penalty
        "interval_weight":    0.5,
        "warmup_epochs":      20,
        "use_tta":            False,
        "plain_mse":          False,
        "checkpoint_dir":     "checkpoints_ablation_A4_no_calib",
    },
    "A5": {
        # A5 uses A1's checkpoint — just evaluated without TTA
        "name":               "No TTA (A1 checkpoint, single pass)",
        "backbone":           "convnext_small",
        "use_mt":             True,
        "consistency_weight": 0.05,
        "lambda_reg":         0.2,
        "calibration_weight": 0.3,
        "interval_weight":    0.5,
        "warmup_epochs":      20,
        "use_tta":            False,  # evaluated without TTA
        "plain_mse":          False,
        "checkpoint_dir":     "checkpoints_ablation_A1_full_v2",  # same as A1
        "skip_training":      True,   # flag to skip training
    },
    "A6": {
        "name":               "ResNet-50 backbone",
        "backbone":           "resnet50",  # <-- ablated
        "use_mt":             True,
        "consistency_weight": 0.05,
        "lambda_reg":         0.2,
        "calibration_weight": 0.3,
        "interval_weight":    0.5,
        "warmup_epochs":      20,
        "use_tta":            False,
        "plain_mse":          False,
        "checkpoint_dir":     "checkpoints_ablation_A6_resnet50",
    },
    "A7": {
        "name":               "No warmup stage",
        "backbone":           "convnext_small",
        "use_mt":             True,
        "consistency_weight": 0.05,
        "lambda_reg":         0.2,
        "calibration_weight": 0.3,
        "interval_weight":    0.5,
        "warmup_epochs":      0,      # <-- ablated
        "use_tta":            False,
        "plain_mse":          False,
        "checkpoint_dir":     "checkpoints_ablation_A7_no_warmup",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
#  Unlabeled dataset
# ─────────────────────────────────────────────────────────────────────────────

class UnlabeledDataset(Dataset):
    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(self, image_dirs, img_size=448, subsample=2000):
        if isinstance(image_dirs, str):
            image_dirs = [image_dirs]
        all_paths = []
        for d in image_dirs:
            for ext in ("*.jpg","*.JPG","*.png","*.PNG"):
                all_paths += list(Path(d).glob(ext))
        if not all_paths:
            raise FileNotFoundError(f"No images in {image_dirs}")
        self.all_paths = sorted(all_paths)
        self.subsample = subsample
        self.paths     = self._draw()
        self.s_aug = transforms.Compose([
            transforms.Resize((img_size+32, img_size+32)),  # +32 prevents OOM at 448
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.3, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(self._MEAN, self._STD),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.3)),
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
    if torch.cuda.is_available():       return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def update_ema(student, teacher, alpha=0.999):
    with torch.no_grad():
        for tp, sp in zip(teacher.parameters(), student.parameters()):
            tp.data = alpha * tp.data + (1.0 - alpha) * sp.data


def build_optimizer(model, lr, wd):
    if hasattr(model, "feature_extractor"):
        return AdamW([
            {"params": model.feature_extractor.parameters(), "lr": lr * 0.1},
            {"params": [p for n, p in model.named_parameters()
                        if "feature_extractor" not in n], "lr": lr},
        ], weight_decay=wd)
    return AdamW(model.parameters(), lr=lr, weight_decay=wd)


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
    return compute_metrics(
        torch.cat(preds), torch.cat(targets), torch.cat(uncs))


def save_best(state, checkpoint_dir):
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    torch.save(state, os.path.join(checkpoint_dir, "best_model.pth"))


# ─────────────────────────────────────────────────────────────────────────────
#  Train one ablation config
# ─────────────────────────────────────────────────────────────────────────────

def train_one(abl_cfg, data_cfg):
    set_seed(data_cfg.get('seed', 0), data_cfg.get('deterministic', False))
    if abl_cfg.get("skip_training"):
        print(f"  Skipping training for {abl_cfg['name']} "
              f"(uses A1 checkpoint)")
        return None

    device   = get_device()
    name     = abl_cfg["name"]
    ckpt_dir = os.path.join(data_cfg["base_dir"], abl_cfg["checkpoint_dir"])

    print(f"\n{'='*60}")
    print(f"  ABLATION: {name}")
    print(f"  Checkpoint: {ckpt_dir}")
    print(f"  lam={abl_cfg['lambda_reg']}  "
          f"calib_w={abl_cfg['calibration_weight']}  "
          f"IS_w={abl_cfg['interval_weight']}  "
          f"cw={abl_cfg['consistency_weight']}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    loaders, ds = {}, {}
    for split in ("train", "val", "test"):
        ds[split] = PanicleSeedDataset(
            root_dir   = data_cfg["root_dir"],
            annotation = data_cfg["annotation"],
            split      = split,
            transform  = PanicleAugmentation(
                img_size=data_cfg.get('img_size', 448), mode=split,
                erase_prob=0.5 if split == "train" else 0.0))
        loaders[split] = DataLoader(
            ds[split], batch_size=data_cfg["batch_size"],
            shuffle=(split == "train"), num_workers=data_cfg["num_workers"],
            pin_memory=True, drop_last=(split == "train"))

    counts     = torch.tensor(ds["train"].counts)
    count_mean = counts.mean().item()
    count_std  = counts.std().item()

    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(ckpt_dir, "log.txt")
    torch.save({"count_mean": count_mean, "count_std": count_std},
               os.path.join(ckpt_dir, "norm_stats.pth"))
    write_log(log_path,
              f"ablation={name}  backbone={abl_cfg['backbone']}  "
              f"use_mt={abl_cfg['use_mt']}  cw={abl_cfg['consistency_weight']}  "
              f"lam={abl_cfg['lambda_reg']}  calib_w={abl_cfg['calibration_weight']}  "
              f"IS_w={abl_cfg['interval_weight']}")

    # ── Model ─────────────────────────────────────────────────────────────────
    plain_mse = abl_cfg.get("plain_mse", False)
    if plain_mse:
        if PlainRegressionCounter is None:
            logger.error("models/plain_regression.py not found — skipping")
            return None
        model = PlainRegressionCounter(backbone=abl_cfg["backbone"]).to(device)
    else:
        model = EvidentialSeedCounter(backbone=abl_cfg["backbone"]).to(device)

    # ── Loss — uses EvidentialLossV2 so interval_weight is respected ──────────
    total_epochs = max(abl_cfg["warmup_epochs"], 1) + data_cfg["mt_epochs"]
    criterion = EvidentialLoss(
        lam                = abl_cfg["lambda_reg"],
        count_mse          = True,
        anneal_epochs      = total_epochs,
        calibration_weight = abl_cfg["calibration_weight"],
        interval_weight    = abl_cfg["interval_weight"],
        alpha_interval     = 0.05,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # ── Stage 1: warmup ───────────────────────────────────────────────────────
    if abl_cfg["warmup_epochs"] > 0:
        if hasattr(model, "feature_extractor"):
            for p in model.feature_extractor.parameters():
                p.requires_grad = False

        opt_w = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=data_cfg["warmup_lr"], weight_decay=data_cfg["weight_decay"])
        sch_w = ReduceLROnPlateau(opt_w, mode="min", factor=0.5, patience=5)

        best_w, best_state_w, pat_w = float("inf"), None, 0
        _sel_w = Selector(data_cfg.get('select_smooth', 1))
        for ep in range(1, abl_cfg["warmup_epochs"] + 1):
            model.train()
            for imgs, counts_b, _ in loaders["train"]:
                imgs     = imgs.to(device)
                counts_n = ((counts_b - count_mean) / count_std).to(device)
                opt_w.zero_grad()
                with torch.autocast(device_type=device.type,
                                    enabled=(device.type == "cuda")):
                    out  = model(imgs)
                    if plain_mse:
                        loss = F.mse_loss(out["gamma"], counts_n)
                    else:
                        loss, _ = criterion(out, counts_n, epoch=ep)
                scaler.scale(loss).backward()
                scaler.unscale_(opt_w)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt_w); scaler.update()

            val = validate(model, loaders["val"], device, count_mean, count_std)
            mae = val["mae"]
            sch_w.step(mae)
            if _sel_w.update(mae):
                best_w, best_state_w = mae, copy.deepcopy(model.state_dict())
                pat_w = 0; marker = " *"
            else:
                pat_w += 1; marker = ""
            line = f"[S1] {ep:03d}/{abl_cfg['warmup_epochs']}  MAE={mae:.1f}  best={best_w:.1f}{marker}"
            print(line); write_log(log_path, line)
            if pat_w >= data_cfg["warmup_patience"]: break

        if best_state_w: model.load_state_dict(best_state_w)
        for p in model.parameters(): p.requires_grad = True
        print(f"  Stage 1 done. Best MAE={best_w:.1f}")

    # ── Stage 2: MT or fine-tune ──────────────────────────────────────────────
    optimizer = build_optimizer(model, data_cfg["mt_lr"], data_cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    if abl_cfg["use_mt"] and not plain_mse:
        teacher = copy.deepcopy(model).to(device)
        for p in teacher.parameters(): p.requires_grad = False
        unlabeled_ds = UnlabeledDataset(
            data_cfg["unlabeled_dir"],
            img_size=data_cfg.get('img_size', 448),
            subsample=data_cfg["unlabeled_subsample"])
    else:
        teacher = unlabeled_ds = None

    best_mae, patience_cnt = float("inf"), 0
    selector = Selector(data_cfg.get('select_smooth', 1))
    cw = abl_cfg["consistency_weight"]

    def make_ul():
        return DataLoader(unlabeled_ds, batch_size=data_cfg["batch_size"],
                          shuffle=True, num_workers=data_cfg["num_workers"],
                          pin_memory=True, drop_last=True)

    for epoch in range(1, data_cfg["mt_epochs"] + 1):
        t0 = time.time()
        if unlabeled_ds: unlabeled_ds.resample()
        ul_iter = iter(make_ul()) if unlabeled_ds else None

        model.train()
        if teacher: teacher.eval()

        for imgs, counts_b, _ in loaders["train"]:
            imgs     = imgs.to(device)
            counts_n = ((counts_b - count_mean) / count_std).to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type == "cuda")):
                out  = model(imgs)
                if plain_mse:
                    loss = F.mse_loss(out["gamma"], counts_n)
                else:
                    loss, _ = criterion(out, counts_n, epoch=epoch)
                if teacher and ul_iter:
                    try: u_s, u_t = next(ul_iter)
                    except StopIteration:
                        ul_iter = iter(make_ul())
                        u_s, u_t = next(ul_iter)
                    u_s, u_t = u_s.to(device), u_t.to(device)
                    s_u = model(u_s)
                    with torch.no_grad(): t_u = teacher(u_t)
                    cons = F.mse_loss(s_u["gamma"], t_u["gamma"].detach())
                    loss = loss + cw * min(epoch / 20.0, 1.0) * cons

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()
            if teacher: update_ema(model, teacher, alpha=0.999)

        eval_model = teacher if teacher else model
        val  = validate(eval_model, loaders["val"], device, count_mean, count_std)
        mae  = val["mae"]
        r2   = val.get("r2", 0.0)
        ece  = val.get("ece", 0.0)
        scheduler.step(mae)
        is_best = selector.update(mae)

        if is_best:
            best_mae = mae; patience_cnt = 0; marker = " *"
            save_best(
                {"epoch":      epoch,
                 "state_dict": (teacher if teacher else model).state_dict(),
                 "val_mae":    mae, "count_mean": count_mean,
                 "count_std":  count_std, "backbone": abl_cfg["backbone"],
                 "ablation":   name, "use_tta": abl_cfg["use_tta"]},
                ckpt_dir)
        else:
            patience_cnt += 1; marker = ""

        elapsed = time.time() - t0
        line = (f"[S2] {epoch:03d}/{data_cfg['mt_epochs']}  "
                f"MAE={mae:.1f}  R2={r2:.3f}  ECE={ece:.4f}  "
                f"best={best_mae:.1f}{marker}  [{elapsed:.1f}s]")
        print(line); write_log(log_path, line)

        if patience_cnt >= data_cfg["patience"]:
            print(f"  Early stop at epoch {epoch}.")
            write_log(log_path, f"Early stop at epoch {epoch}.")
            break

    print(f"\n  DONE: {name}  Best val MAE={best_mae:.1f}\n")
    return best_mae


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    data_cfg = {
        "root_dir":            args.root_dir,
        "annotation":          args.annotation,
        "unlabeled_dir":       args.unlabeled_dir,
        "base_dir":            args.base_dir,
        "batch_size":          args.batch_size,
        "num_workers":         args.num_workers,
        "warmup_lr":           args.warmup_lr,
        "warmup_patience":     args.warmup_patience,
        "mt_lr":               args.mt_lr,
        "mt_epochs":           args.mt_epochs,
        "weight_decay":        args.weight_decay,
        "patience":            args.patience,
        "unlabeled_subsample": args.unlabeled_subsample,
        "img_size":            args.img_size,
        "seed":                args.seed,
        "select_smooth":       args.select_smooth,
        "deterministic":       args.deterministic,
    }

    if args.all:
        configs_to_run = [k for k, v in ABLATION_CONFIGS.items()
                          if not v.get("skip_training")]
    elif args.config:
        configs_to_run = [args.config]
    else:
        raise ValueError("Specify --all or --config A1..A7")

    summary = {}
    for key in configs_to_run:
        abl_cfg = ABLATION_CONFIGS[key]
        print(f"\n{'#'*60}")
        print(f"  Running {key}: {abl_cfg['name']}")
        print(f"{'#'*60}")
        try:
            best_mae = train_one(abl_cfg, data_cfg)
            summary[key] = {"name": abl_cfg["name"], "best_val_mae": best_mae}
        except Exception as e:
            logger.error(f"{key} failed: {e}")
            summary[key] = {"name": abl_cfg["name"], "error": str(e)}

    print(f"\n{'='*60}")
    print(f"  ABLATION SUMMARY")
    print(f"{'='*60}")
    for k, v in summary.items():
        if "error" in v:
            print(f"  {k}  {v['name']:<42} ERROR: {v['error']}")
        elif v.get("best_val_mae") is None:
            print(f"  {k}  {v['name']:<42} SKIPPED (uses A1 checkpoint)")
        else:
            print(f"  {k}  {v['name']:<42} val MAE={v['best_val_mae']:.1f}")
    print(f"{'='*60}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root_dir",             required=True)
    p.add_argument("--annotation",           required=True)
    p.add_argument("--unlabeled_dir",        required=True, nargs="+")
    p.add_argument("--base_dir",             default=".")
    p.add_argument("--config",               default=None,
                   choices=list(ABLATION_CONFIGS.keys()))
    p.add_argument("--all",                  action="store_true")
    p.add_argument("--batch_size",           type=int,   default=8)
    p.add_argument("--num_workers",          type=int,   default=4)
    p.add_argument("--warmup_lr",            type=float, default=1e-3)
    p.add_argument("--warmup_patience",      type=int,   default=8)
    p.add_argument("--mt_lr",                type=float, default=1e-4)
    p.add_argument("--mt_epochs",            type=int,   default=180)
    p.add_argument("--weight_decay",         type=float, default=1e-3)
    p.add_argument("--patience",             type=int,   default=40)
    p.add_argument("--img_size",             type=int,   default=448,
                   help="Input resolution (default 448 for 448px retraining)")
    p.add_argument("--unlabeled_subsample",  type=int,   default=2000)
    p.add_argument("--seed",                 type=int,   default=0)
    p.add_argument("--select_smooth",        type=int,   default=3,
                   help="median window for checkpoint selection; must match "
                        "the main model (1 = plain best-epoch)")
    p.add_argument("--deterministic",        action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
