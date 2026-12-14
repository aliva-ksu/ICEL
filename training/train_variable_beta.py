"""
Beta-floor sensitivity sweep: same model,loss,schedule as train_448.py,
varying only the NIG beta floor via --beta_floor.
Produces paper SI table "Sensitivity to the beta Floor."


Usage
---------------------------------------------------------
  python training/train_varivale_beta.py \
      --seed $S --select_smooth 3 \
      --root_dir $ROOT --annotation $ANN --unlabeled_dir $UNL \
      --backbone convnext_small --batch_size 8 --img_size 448 \
      --warmup_epochs 20 --warmup_lr 1e-3 --warmup_patience 8 \
      --mt_epochs 180 --mt_lr 1e-4 --patience 40 \
      --weight_decay 1e-3 --ema_alpha 0.999 \
      --consistency_weight 0.05 --lambda_reg 0.2 \
      --calibration_weight 0.3 --interval_weight 0.5 \
      --unlabeled_subsample 2000 \
      --checkpoint_dir /path/to/save/checkpoint

Produces paper SI table "Sensitivity to the beta Floor."



"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import sys, time, copy, random, logging, argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

from models.evidential_cnn_variable_beta  import EvidentialSeedCounter
from models.losses_v2        import EvidentialLossV2 as EvidentialLoss
from utils.dataset           import PanicleSeedDataset, PanicleAugmentation
from evaluation.metrics      import compute_metrics

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Reproducibility helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int, deterministic: bool = False):
    """Seed every RNG that touches training. deterministic=True also forces
    deterministic cuDNN/cuBLAS kernels (slower) for bit-level reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark     = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as e:
            logger.warning(f"use_deterministic_algorithms unavailable: {e}")
    else:
        # benchmark is fine for speed; runs are still reproducible given the seed
        # up to cuDNN algo nondeterminism, which is small relative to seed effects.
        torch.backends.cudnn.benchmark     = True
        torch.backends.cudnn.deterministic = False


def seed_worker(worker_id: int):
    """Give each DataLoader worker a distinct, seed-derived RNG stream."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def snapshot_rng():
    return {
        "python": random.getstate(),
        "numpy":  np.random.get_state(),
        "torch":  torch.get_rng_state(),
        "cuda":   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# ─────────────────────────────────────────────────────────────────────────────
#  Unlabeled dataset  (resample is seeded per epoch)
# ─────────────────────────────────────────────────────────────────────────────

class UnlabeledPanicleDataset(Dataset):
    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(self, image_dirs, img_size=224, subsample=None, base_seed=0):
        if isinstance(image_dirs, str):
            image_dirs = [image_dirs]
        all_paths = []
        for d in image_dirs:
            for ext in ("*.jpg", "*.JPG", "*.png", "*.PNG", "*.jpeg"):
                all_paths += list(Path(d).glob(ext))
        if not all_paths:
            raise FileNotFoundError(f"No images found in: {image_dirs}")
        self.all_paths = sorted(all_paths)        # sorted -> order-independent of FS
        self.subsample = subsample
        self.base_seed = base_seed
        self.paths     = self._draw(epoch=0)
        self.student_aug = transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),  # +32 prevents OOM at 448
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(45),
            transforms.ColorJitter(
                brightness=0.5, contrast=0.5, saturation=0.3, hue=0.1),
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

    def _draw(self, epoch: int):
        """Deterministic draw: same (base_seed, epoch) -> same subset, every run."""
        if self.subsample and self.subsample < len(self.all_paths):
            rng = random.Random(self.base_seed * 1_000_003 + epoch)
            return rng.sample(self.all_paths, self.subsample)
        return self.all_paths

    def resample(self, epoch: int):
        self.paths = self._draw(epoch)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.student_aug(img), self.teacher_aug(img)


# ─────────────────────────────────────────────────────────────────────────────
#  Small helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():         return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def update_ema(student, teacher, alpha=0.999):
    """EMA of parameters AND buffers. (Buffers are a no-op for ConvNeXt's
    LayerNorm, but copying them keeps this correct if the backbone ever has BN.)"""
    with torch.no_grad():
        for tp, sp in zip(teacher.parameters(), student.parameters()):
            tp.data.mul_(alpha).add_(sp.data, alpha=1.0 - alpha)
        for tb, sb in zip(teacher.buffers(), student.buffers()):
            tb.data.copy_(sb.data)


def build_optimizer_warmup(model, lr, wd):
    return AdamW([
        {"params": model.nig_head.parameters(), "lr": lr},
        {"params": model.dropout.parameters(),  "lr": lr},
    ], weight_decay=wd)


def build_optimizer_mt(model, lr, wd):
    return AdamW([
        {"params": model.feature_extractor.parameters(), "lr": lr * 0.1},
        {"params": model.nig_head.parameters(),          "lr": lr},
        {"params": model.dropout.parameters(),           "lr": lr},
    ], weight_decay=wd)


def write_log(path, line):
    with open(path, "a") as f:
        f.write(line + "\n")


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


def freeze_backbone(model):
    for p in model.feature_extractor.parameters():
        p.requires_grad = False
    for p in model.nig_head.parameters():
        p.requires_grad = True
    for p in model.dropout.parameters():
        p.requires_grad = True


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


class _SmoothedBest:
    def __init__(self, window: int = 1):
        self.window = max(1, int(window))
        self.hist   = []
        self.best   = float("inf")

    def update(self, value: float) -> bool:
        self.hist.append(value)
        w = self.hist[-self.window:]
        smoothed = float(np.median(w))
        if smoothed < self.best:
            self.best = smoothed
            return True
        return False


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1 — Supervised warm-up
# ─────────────────────────────────────────────────────────────────────────────

def stage1_warmup(model, loaders, criterion, device,
                  count_mean, count_std, cfg, log_path):
    freeze_backbone(model)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*60}")
    print(f"  STAGE 1 — Supervised warm-up  ({n/1e6:.2f}M trainable)")
    print(f"  Epochs: {cfg['warmup_epochs']}  LR: {cfg['warmup_lr']}  seed: {cfg['seed']}")
    print(f"{'='*60}\n")
    write_log(log_path, f"\nSTAGE 1 — warm-up ({n/1e6:.2f}M params)")

    optimizer = build_optimizer_warmup(model, cfg["warmup_lr"], cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    scaler    = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    selector          = _SmoothedBest(cfg["select_smooth"])
    best_state        = None
    best_raw          = float("inf")
    patience_cnt      = 0

    for epoch in range(1, cfg["warmup_epochs"] + 1):
        t0 = time.time()
        model.train()
        for imgs, counts, _ in loaders["train"]:
            imgs     = imgs.to(device)
            counts_n = ((counts - count_mean) / count_std).to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type == "cuda")):
                out     = model(imgs)
                loss, _ = criterion(out, counts_n, epoch=epoch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()

        val     = validate(model, loaders["val"], device, count_mean, count_std)
        mae     = val["mae"]
        r2      = val.get("r2", 0.0)
        ece     = val.get("ece", 0.0)
        elapsed = time.time() - t0
        scheduler.step(mae)

        is_best = selector.update(mae)
        if is_best:
            best_raw     = min(best_raw, mae)
            best_state   = copy.deepcopy(model.state_dict())
            patience_cnt = 0; marker = " *"
        else:
            patience_cnt += 1; marker = ""

        line = (f"[S1] Epoch {epoch:03d}/{cfg['warmup_epochs']}  "
                f"MAE={mae:.1f}  R2={r2:.3f}  ECE={ece:.4f}  "
                f"best={selector.best:.1f}  [{elapsed:.1f}s]{marker}")
        print(line); write_log(log_path, line)

        if patience_cnt >= cfg["warmup_patience"]:
            print(f"  Stage 1 early stop at epoch {epoch}")
            break

    if best_state:
        model.load_state_dict(best_state)
    print(f"\n  Stage 1 done. Best MAE={selector.best:.1f}\n")
    write_log(log_path, f"Stage 1 done. Best MAE={selector.best:.1f}\n")

    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    torch.save(
        {"epoch": "warmup", "state_dict": model.state_dict(),
         "val_mae": selector.best, "count_mean": count_mean,
         "count_std": count_std, "backbone": cfg["backbone"],
         "seed": cfg["seed"], "config": cfg},
        os.path.join(cfg["checkpoint_dir"], "warmup_best.pth"))
    return selector.best


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2 — Mean Teacher
# ─────────────────────────────────────────────────────────────────────────────

def stage2_mean_teacher(model, loaders, unlabeled_ds, criterion,
                        device, count_mean, count_std, cfg, log_path,
                        train_generator, resume_state=None):
    teacher = copy.deepcopy(model).to(device)
    for p in teacher.parameters():
        p.requires_grad = False

    unfreeze_all(model)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{'='*60}")
    print(f"  STAGE 2 — Mean Teacher  ({n/1e6:.2f}M trainable)")
    print(f"  Epochs: {cfg['mt_epochs']}  LR: {cfg['mt_lr']}  "
          f"select_smooth={cfg['select_smooth']}")
    print(f"{'='*60}\n")
    write_log(log_path,
              f"\nSTAGE 2 — Mean Teacher ({n/1e6:.2f}M params)  "
              f"IS_weight={cfg['interval_weight']}")

    optimizer = build_optimizer_mt(model, cfg["mt_lr"], cfg["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    scaler    = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    selector     = _SmoothedBest(cfg["select_smooth"])
    patience_cnt = 0
    start_epoch  = 1
    subsample    = cfg.get("unlabeled_subsample")

    # ---- resume (optional) --------------------------------------------------
    if resume_state is not None:
        model.load_state_dict(resume_state["student"])
        teacher.load_state_dict(resume_state["teacher"])
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        selector.hist = resume_state.get("sel_hist", [])
        selector.best = resume_state.get("sel_best", float("inf"))
        patience_cnt  = resume_state.get("patience_cnt", 0)
        start_epoch   = resume_state["epoch"] + 1
        restore_rng(resume_state["rng"])
        print(f"  Resumed stage 2 at epoch {start_epoch} "
              f"(best so far {selector.best:.1f})")
        write_log(log_path, f"[resume] stage 2 from epoch {start_epoch}")

    def cons_weight(ep):
        return cfg["consistency_weight"] * min(ep / 20.0, 1.0)

    def make_ul():
        return DataLoader(
            unlabeled_ds, batch_size=cfg["batch_size"],
            shuffle=True, num_workers=cfg["num_workers"],
            pin_memory=True, drop_last=True,
            worker_init_fn=seed_worker, generator=train_generator)

    for epoch in range(start_epoch, cfg["mt_epochs"] + 1):
        t0 = time.time()
        if subsample:
            unlabeled_ds.resample(epoch)          # deterministic per (seed, epoch)
        ul_iter = iter(make_ul())

        model.train(); teacher.eval()
        run = {"sup": 0.0, "cons": 0.0, "calib": 0.0, "is": 0.0}
        n_samples = 0
        cw = cons_weight(epoch)

        for imgs, counts, _ in loaders["train"]:
            imgs     = imgs.to(device)
            counts_n = ((counts - count_mean) / count_std).to(device)

            try:
                u_s, u_t = next(ul_iter)
            except StopIteration:
                ul_iter  = iter(make_ul())
                u_s, u_t = next(ul_iter)
            u_s, u_t = u_s.to(device), u_t.to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=(device.type == "cuda")):
                s_out               = model(imgs)
                sup_loss, breakdown = criterion(s_out, counts_n, epoch=epoch)
                s_u                 = model(u_s)
                with torch.no_grad():
                    t_u = teacher(u_t)
                cons  = F.mse_loss(s_u["gamma"], t_u["gamma"].detach())
                total = sup_loss + cw * cons

            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()

            update_ema(model, teacher, alpha=cfg["ema_alpha"])

            b = imgs.size(0)
            run["sup"]   += sup_loss.item()                      * b
            run["cons"]  += cons.item()                          * b
            run["calib"] += breakdown.get("calib_pen", 0.0)      * b
            run["is"]    += breakdown.get("interval_score", 0.0) * b
            n_samples    += b

        val     = validate(teacher, loaders["val"], device, count_mean, count_std)
        val_mae = val["mae"]
        val_r2  = val.get("r2",  0.0)
        val_ece = val.get("ece", 0.0)
        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]
        scheduler.step(val_mae)

        is_best = selector.update(val_mae)
        if is_best:
            patience_cnt = 0; marker = " *"
            best_path = os.path.join(cfg["checkpoint_dir"], "best_model.pth")
            torch.save(
                {"epoch": epoch, "state_dict": teacher.state_dict(),
                 "val_mae": val_mae, "count_mean": count_mean,
                 "count_std": count_std, "backbone": cfg["backbone"],
                 "seed": cfg["seed"], "select_smooth": cfg["select_smooth"],
                 "config": cfg,
                 # "torch_version": torch.__version__
                 "torch_version": str(torch.__version__)},
                best_path)         # SAME KEYS as before + provenance -> drop-in for eval
        else:
            patience_cnt += 1; marker = ""

        # last.pth every epoch -> resumable
        torch.save(
            {"epoch": epoch,
             "student": model.state_dict(),
             "teacher": teacher.state_dict(),
             "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(),
             "sel_hist": selector.hist, "sel_best": selector.best,
             "patience_cnt": patience_cnt,
             "count_mean": count_mean, "count_std": count_std,
             "backbone": cfg["backbone"], "seed": cfg["seed"],
             "config": cfg, "rng": snapshot_rng()},
            os.path.join(cfg["checkpoint_dir"], "last.pth"))

        print(f"[S2] Epoch {epoch:03d}/{cfg['mt_epochs']}  "
              f"MAE={val_mae:.1f}  R2={val_r2:.3f}  ECE={val_ece:.4f}  "
              f"IS={run['is']/max(n_samples,1):.4f}  best={selector.best:.1f}{marker}")
        write_log(log_path,
                  f"[S2] {epoch:03d}  MAE={val_mae:.1f}  R2={val_r2:.3f}  "
                  f"ECE={val_ece:.4f}  "
                  f"sup={run['sup']/max(n_samples,1):.4f}  "
                  f"cons={run['cons']/max(n_samples,1):.4f}  "
                  f"calib={run['calib']/max(n_samples,1):.4f}  "
                  f"IS={run['is']/max(n_samples,1):.4f}  "
                  f"lr={lr_now:.2e}  time={elapsed:.1f}s{marker}")

        if patience_cnt >= cfg["patience"]:
            print(f"\n  Early stopping at epoch {epoch}.")
            write_log(log_path, f"Early stopping at epoch {epoch}.")
            break

    print(f"\n{'='*60}")
    print(f"  Done.  Best val MAE = {selector.best:.1f}  (seed {cfg['seed']})")
    print(f"  Log  : {log_path}")
    print(f"{'='*60}\n")
    write_log(log_path, f"\nDone. Best MAE={selector.best:.1f}  seed={cfg['seed']}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    set_seed(cfg["seed"], deterministic=cfg["deterministic"])
    device = get_device()

    print(f"\n{'='*60}")
    print(f"  Device   : {device}")
    if device.type == "cuda":
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"  Backbone : {cfg['backbone']}")
    print(f"  Seed     : {cfg['seed']}   deterministic={cfg['deterministic']}")
    print(f"  V2 LOSS  : calib_w={cfg['calibration_weight']}  "
          f"IS_w={cfg['interval_weight']}  lam={cfg['lambda_reg']}  "
          f"cw={cfg['consistency_weight']}")
    print(f"{'='*60}\n")

    train_generator = make_generator(cfg["seed"])

    # ── Data ────────────────────────────────────────────────────────────────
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
            ds[split],
            batch_size  = cfg["batch_size"],
            shuffle     = (split == "train"),
            num_workers = cfg["num_workers"],
            pin_memory  = True,
            drop_last   = (split == "train"),
            worker_init_fn = seed_worker,
            generator      = train_generator if split == "train" else None,
        )

    counts     = torch.tensor(ds["train"].counts)
    count_mean = counts.mean().item()
    count_std  = counts.std().item()

    unlabeled_ds = UnlabeledPanicleDataset(
        image_dirs = cfg["unlabeled_dir"],
        img_size   = cfg["img_size"],
        subsample  = cfg.get("unlabeled_subsample"),
        base_seed  = cfg["seed"],
    )

    print(f"  Labeled  : {len(ds['train'])} train / "
          f"{len(ds['val'])} val / {len(ds['test'])} test")
    print(f"  Unlabeled: {len(unlabeled_ds.all_paths)} pool "
          f"(subsample={cfg.get('unlabeled_subsample','all')})")
    print(f"  Norm     : mean={count_mean:.1f}  std={count_std:.1f}\n")

    # ── Setup ─────────────────────────────────────────────────────────────────
    Path(cfg["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(cfg["checkpoint_dir"], "training_log.txt")
    torch.save({"count_mean": count_mean, "count_std": count_std,
                "seed": cfg["seed"]},
               os.path.join(cfg["checkpoint_dir"], "norm_stats.pth"))
    write_log(log_path,
              f"seed={cfg['seed']}  deterministic={cfg['deterministic']}  "
              f"torch={torch.__version__}  "
              f"backbone={cfg['backbone']}  warmup_lr={cfg['warmup_lr']}  "
              f"mt_lr={cfg['mt_lr']}  bs={cfg['batch_size']}  "
              f"wd={cfg['weight_decay']}  cw={cfg['consistency_weight']}  "
              f"lam={cfg['lambda_reg']}  calib_w={cfg['calibration_weight']}  "
              f"IS_w={cfg['interval_weight']}  select_smooth={cfg['select_smooth']}  "
              f"beta_floor={cfg['beta_floor']}")

    # ── Loss — V2 with interval score ─────────────────────────────
    total_epochs = cfg["warmup_epochs"] + cfg["mt_epochs"]
    criterion = EvidentialLoss(
        lam                = cfg["lambda_reg"],
        count_mse          = True,
        anneal_epochs      = total_epochs,
        calibration_weight = cfg["calibration_weight"],
        interval_weight    = cfg["interval_weight"],
        alpha_interval     = 0.05,
    )

    # ── Model ─────────────────────────────────────────────────────
    model = EvidentialSeedCounter(
        backbone   = cfg["backbone"],
        pretrained = True,
        hidden_dim = cfg["hidden_dim"],
        dropout_p  = cfg["dropout_p"],
        beta_floor = cfg["beta_floor"],
    ).to(device)

    # ── Resume vs fresh ───────────────────────────────────────────────────────
    resume_state = None
    if cfg.get("resume"):
        if os.path.isfile(cfg["resume"]):
            resume_state = torch.load(cfg["resume"], map_location=device)
            print(f"  Loading resume checkpoint: {cfg['resume']} "
                  f"(epoch {resume_state['epoch']})")
        else:
            print(f"  --resume given but not found ({cfg['resume']}); "
                  f"starting fresh.")

    if resume_state is None:
        stage1_warmup(model, loaders, criterion, device,
                      count_mean, count_std, cfg, log_path)
    else:
        # skip warm-up; student weights come from the resume checkpoint
        model.load_state_dict(resume_state["student"])

    stage2_mean_teacher(model, loaders, unlabeled_ds, criterion,
                        device, count_mean, count_std, cfg, log_path,
                        train_generator, resume_state=resume_state)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="V2 training (interval score loss) — reproducible harness")
    p.add_argument("--root_dir",            required=True)
    p.add_argument("--annotation",          required=True)
    p.add_argument("--unlabeled_dir",       required=True, nargs="+")
    p.add_argument("--backbone",            default="convnext_small")
    p.add_argument("--batch_size",          type=int,   default=8)
    p.add_argument("--img_size",            type=int,   default=448)
    p.add_argument("--num_workers",         type=int,   default=4)
    p.add_argument("--hidden_dim",          type=int,   default=256)
    p.add_argument("--dropout_p",           type=float, default=0.3)
    p.add_argument("--lambda_reg",          type=float, default=0.2)
    p.add_argument("--warmup_epochs",       type=int,   default=20)
    p.add_argument("--warmup_lr",           type=float, default=1e-3)
    p.add_argument("--warmup_patience",     type=int,   default=8)
    p.add_argument("--mt_epochs",           type=int,   default=180)
    p.add_argument("--mt_lr",               type=float, default=1e-4)
    p.add_argument("--weight_decay",        type=float, default=1e-3)
    p.add_argument("--patience",            type=int,   default=40)
    p.add_argument("--ema_alpha",           type=float, default=0.999)
    p.add_argument("--consistency_weight",  type=float, default=0.05)
    p.add_argument("--calibration_weight",  type=float, default=0.3)
    p.add_argument("--interval_weight",     type=float, default=0.5)
    p.add_argument("--unlabeled_subsample", type=int,   default=2000)
    p.add_argument("--beta_floor",          type=float, default=0.5,
                   help="NIG beta floor. 0.5 = reported model; sweep "
                        "{1e-4, 0.1, 0.25, 0.5, 1.0} for the floor-sensitivity "
                        "ablation. Only this value should change across the sweep.")
    p.add_argument("--checkpoint_dir",      default="checkpoints_v2_448")
    # NEW harness controls
    p.add_argument("--seed", type=int, default=42,
                   help="Global RNG seed. Vary across runs to measure variance.")
    p.add_argument("--deterministic", action="store_true",
                   help="Force deterministic cuDNN/cuBLAS (slower, bit-exact).")
    p.add_argument("--select_smooth", type=int, default=1,
                   help="Median-window for best-checkpoint selection. "
                        "1 = old behaviour; 3-5 = robust to per-epoch val noise.")
    p.add_argument("--resume", default=None,
                   help="Path to last.pth to resume stage-2 training.")
    return p.parse_args()


if __name__ == "__main__":
    cfg = vars(parse_args())
    if cfg["unlabeled_subsample"] == 0:
        cfg["unlabeled_subsample"] = None
    train(cfg)
