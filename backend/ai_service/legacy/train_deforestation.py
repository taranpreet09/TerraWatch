"""
TerraWatch — Train Deforestation Change Detection Model (Durable Edition)
=========================================================================
Trains a fresh Siamese U-Net on the S2Looking dataset (multi-region satellite
change detection with strong forest/rural coverage).

Durability features:
  ✅ Mixed Precision (AMP)    — 30-40% faster, ~2x less VRAM
  ✅ Auto-resume              — crash/restart picks up from last saved epoch
  ✅ Gradient clipping        — prevents exploding gradients
  ✅ CUDA OOM recovery        — skips batch on out-of-memory
  ✅ Graceful Ctrl+C          — saves checkpoint before exiting
  ✅ Seeded reproducibility   — same result every run
  ✅ Persistent training log  — all metrics appended to .log file
  ✅ F1 Score metric          — alongside IoU for richer diagnostics

S2Looking folder structure:
  data/s2looking/train/ val/ test/
    Image1/  → before images (1024×1024 PNG)
    Image2/  → after images
    label/   → binary change mask (0/255)

Run:
  conda activate terrawatch
  cd backend/ai_service
  python train_deforestation.py
"""

import json
import random
import signal
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import albumentations as A
import segmentation_models_pytorch as smp
from albumentations.pytorch import ToTensorV2

# ── Reproducibility ───────────────────────────────────────────────────────
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

# ── Config ────────────────────────────────────────────────────────────────
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODELS_DIR  = Path('D:/Projects/TerraWatch/models')
DATA_DIR    = Path('D:/Projects/TerraWatch/data/s2looking')

EPOCHS      = 35
BATCH_SIZE  = 4
LR          = 1e-4
ACCUM_STEPS = 2
PATIENCE    = 10
GRAD_CLIP   = 1.0

CHECKPOINT_PATH = MODELS_DIR / 'deforestation_checkpoint.pth'
BEST_MODEL_PATH = MODELS_DIR / 'unet_deforestation.pth'
HISTORY_PATH    = MODELS_DIR / 'deforestation_training_history.json'
LOG_PATH        = MODELS_DIR / 'deforestation_training.log'

# ── Logger ────────────────────────────────────────────────────────────────
class Logger:
    def __init__(self, log_path):
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{timestamp}] {msg}'
        print(line)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

logger = Logger(LOG_PATH)

logger.log('🌳 TerraWatch Deforestation Model Training — Durable Edition')
logger.log(f'    Device: {DEVICE}')
if DEVICE.type == 'cuda':
    logger.log(f'    GPU:  {torch.cuda.get_device_name(0)}')
    logger.log(f'    VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    logger.log(f'    AMP (Mixed Precision): ENABLED')

# ── Dataset ───────────────────────────────────────────────────────────────
class S2LookingDataset(Dataset):
    """
    S2Looking Change Detection dataset (1024×1024 RGB PNGs).
    Labels are grayscale (0 or 255). We crop to 256×256 during training.
    """
    def __init__(self, root, split='train', transform=None):
        self.dir_a    = Path(root) / split / 'Image1'
        self.dir_b    = Path(root) / split / 'Image2'
        self.dir_mask = Path(root) / split / 'label'
        self.files    = sorted(self.dir_a.glob('*.png'))
        self.transform = transform
        assert len(self.files) > 0, f'No images found in {self.dir_a}'
        logger.log(f'  [{split}] {len(self.files)} samples')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name  = self.files[idx].name
        img_a = np.array(Image.open(self.dir_a    / name).convert('RGB'), dtype=np.float32) / 255.0
        img_b = np.array(Image.open(self.dir_b    / name).convert('RGB'), dtype=np.float32) / 255.0
        mask  = (np.array(Image.open(self.dir_mask / name).convert('L'), dtype=np.float32) > 0).astype(np.float32)

        if self.transform:
            aug   = self.transform(image=img_a, image_b=img_b, mask=mask)
            img_a = aug['image']
            img_b = aug['image_b']
            mask  = aug['mask'].unsqueeze(0)
        else:
            img_a = torch.from_numpy(img_a).permute(2, 0, 1)
            img_b = torch.from_numpy(img_b).permute(2, 0, 1)
            mask  = torch.from_numpy(mask).unsqueeze(0)

        return img_a, img_b, mask


def get_transforms(train=True):
    targets = {'image_b': 'image'}
    if train:
        return A.Compose([
            A.RandomCrop(256, 256),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, p=0.4),
            A.GaussianBlur(blur_limit=3, p=0.1),
            A.RandomGamma(p=0.2),
            ToTensorV2(),
        ], additional_targets=targets)
    return A.Compose([
        A.CenterCrop(256, 256),
        ToTensorV2(),
    ], additional_targets=targets)


# ── Model ─────────────────────────────────────────────────────────────────
class SiameseUNet(nn.Module):
    def __init__(self, encoder_name='resnet18', encoder_weights='imagenet'):
        super().__init__()
        base = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            activation=None,
        )
        self.enc = base.encoder
        self.dec = base.decoder
        self.seg = base.segmentation_head

    def forward(self, a, b):
        fa, fb = self.enc(a), self.enc(b)
        diff = [torch.abs(x - y) for x, y in zip(fa, fb)]
        return self.seg(self.dec(diff))


# ── Loss ──────────────────────────────────────────────────────────────────
class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight=0.5, smooth=1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce  = self.bce(logits, targets)
        prob = torch.sigmoid(logits)
        inter = (prob * targets).sum(dim=(2, 3))
        dice = 1 - (2 * inter + self.smooth) / (
            prob.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + self.smooth)
        return self.bce_weight * bce + (1 - self.bce_weight) * dice.mean()


# ── Metrics ───────────────────────────────────────────────────────────────
def compute_metrics(logits, targets, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    f1  = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
    return iou, f1


# ── Graceful Exit Handler ─────────────────────────────────────────────────
_interrupted = False
def _handle_sigint(sig, frame):
    global _interrupted
    print('\n\n⚠️  Ctrl+C detected — saving checkpoint and exiting after this epoch ...')
    _interrupted = True
signal.signal(signal.SIGINT, _handle_sigint)


# ── Epoch Runners ─────────────────────────────────────────────────────────
def run_train(model, loader, criterion, optimizer, scaler, accum_steps, device, grad_clip):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    pbar = tqdm(
        loader,
        desc='   🏋️  Train   ',
        bar_format='{desc} |{bar:32}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}',
        leave=True,
    )
    for step, (a, b, mask) in enumerate(pbar):
        a, b, mask = a.to(device), b.to(device), mask.to(device)
        try:
            with autocast():
                loss = criterion(model(a, b), mask) / accum_steps
            scaler.scale(loss).backward()
            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                torch.cuda.empty_cache()
                optimizer.zero_grad()
                pbar.set_postfix_str('⚠️ OOM — skipped')
                continue
            raise e

        total_loss += loss.item() * accum_steps
        pbar.set_postfix_str(f'loss={loss.item() * accum_steps:.4f}')

    return total_loss / max(len(loader), 1)


def run_val(model, loader, criterion, device):
    model.eval()
    total_loss, total_iou, total_f1 = 0, 0, 0

    pbar = tqdm(
        loader,
        desc='   🔍 Validate ',
        bar_format='{desc} |{bar:32}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}',
        leave=True,
    )
    with torch.no_grad():
        for a, b, mask in pbar:
            a, b, mask = a.to(device), b.to(device), mask.to(device)
            with autocast():
                logits = model(a, b)
            total_loss += criterion(logits, mask).item()
            iou, f1    = compute_metrics(logits, mask)
            total_iou  += iou
            total_f1   += f1
            pbar.set_postfix_str(f'iou={iou:.4f} f1={f1:.4f}')

    n = max(len(loader), 1)
    return total_loss / n, total_iou / n, total_f1 / n


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.log('\n📂 Loading S2Looking dataset ...')
    train_ds = S2LookingDataset(DATA_DIR, 'train', transform=get_transforms(train=True))
    val_ds   = S2LookingDataset(DATA_DIR, 'val',   transform=get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'), drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'))

    logger.log(f'  Batches: {len(train_loader)} train / {len(val_loader)} val')

    # ── Build Model ──
    logger.log('\n🧠 Building fresh Siamese U-Net (ImageNet backbone) ...')
    model = SiameseUNet(encoder_name='resnet18', encoder_weights='imagenet').to(DEVICE)
    logger.log(f'  Params: {sum(p.numel() for p in model.parameters()):,}')

    criterion = DiceBCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    scaler    = GradScaler()

    start_epoch = 1
    best_iou    = 0.0
    no_improve  = 0
    history     = {'train_loss': [], 'val_loss': [], 'val_iou': [], 'val_f1': []}

    # ── Auto-resume ──
    if CHECKPOINT_PATH.exists():
        logger.log(f'\n♻️  Resuming from checkpoint: {CHECKPOINT_PATH}')
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt['epoch'] + 1
        best_iou    = ckpt['best_iou']
        no_improve  = ckpt['no_improve']
        history     = ckpt.get('history', history)
        logger.log(f'  Resuming from epoch {start_epoch} | Best IoU: {best_iou:.4f}')
    else:
        logger.log('  Starting fresh (ImageNet backbone)')

    # ── Training Loop ──
    logger.log(f'\n🚀 Training for {EPOCHS} epochs (starting at {start_epoch})')
    logger.log(f'   AMP={DEVICE.type == "cuda"} | GradClip={GRAD_CLIP} | LR={LR} | Batch={BATCH_SIZE} | Accum={ACCUM_STEPS}')
    logger.log('=' * 72)

    training_start = time.time()

    for epoch in range(start_epoch, EPOCHS + 1):
        if _interrupted:
            break

        epoch_start   = time.time()
        elapsed_total = epoch_start - training_start
        if epoch > start_epoch:
            eps_done = epoch - start_epoch
            eta = elapsed_total / eps_done * (EPOCHS - epoch + 1)
            eta_str = f'{int(eta // 60)}m {int(eta % 60)}s'
        else:
            eta_str = '...'

        logger.log(f'\n📌 Epoch {epoch:02d}/{EPOCHS}  '
                   f'[elapsed: {int(elapsed_total // 60)}m {int(elapsed_total % 60)}s | ETA: {eta_str} | '
                   f'LR: {scheduler.get_last_lr()[0]:.2e}]')

        train_loss = run_train(model, train_loader, criterion, optimizer, scaler,
                               ACCUM_STEPS, DEVICE, GRAD_CLIP)
        val_loss, val_iou, val_f1 = run_val(model, val_loader, criterion, DEVICE)
        scheduler.step()
        torch.cuda.empty_cache()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        history['val_f1'].append(val_f1)

        saved = ''
        if val_iou > best_iou:
            best_iou = val_iou
            no_improve = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            saved = ' 💾 BEST SAVED'
        else:
            no_improve += 1

        epoch_time = time.time() - epoch_start
        logger.log(f'   ✅ train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  '
                   f'val_iou={val_iou:.4f}  val_f1={val_f1:.4f}  ({epoch_time:.0f}s){saved}')

        # Always save checkpoint after every epoch
        torch.save({
            'epoch': epoch, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'best_iou': best_iou,
            'no_improve': no_improve, 'history': history,
        }, CHECKPOINT_PATH)

        with open(HISTORY_PATH, 'w') as f:
            json.dump(history, f, indent=2)

        if no_improve >= PATIENCE:
            logger.log(f'\n⏹️  Early stopping — no improvement for {PATIENCE} epochs')
            break

        if _interrupted:
            logger.log('\n⚠️  Interrupted — checkpoint saved. Run again to resume.')
            break

    logger.log('=' * 72)
    logger.log(f'\n🎉 Done! Best val IoU: {best_iou:.4f}')
    logger.log(f'   Best model: {BEST_MODEL_PATH}')
    logger.log(f'   Log file:   {LOG_PATH}')

    if not _interrupted and no_improve < PATIENCE:
        if CHECKPOINT_PATH.exists():
            CHECKPOINT_PATH.unlink()
            logger.log('   Checkpoint removed (training complete).')


if __name__ == '__main__':
    main()
