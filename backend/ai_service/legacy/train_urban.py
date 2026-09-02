"""
TerraWatch — Train Urban Change Detection Model (Durable Edition v3 — Low RAM)
=====================================================================
Fine-tunes the U-Net on the WHU-CD dataset using the pre-tiled 512x512 patches.

KEY FIX: 
The laptop has limited RAM (1.6GB free), so we cannot load the 15K x 21K GeoTIFFs.
Instead, we use the 1260 pre-tiled patches from `splited_images`.
Since only ~25 of these patches contain actual building changes, we use an
OVERSAMPLING strategy: we dynamically build epochs where 50% of the samples
are drawn randomly from the 25 changed patches, and 50% from the empty patches.
This guarantees the model sees building changes without needing massive RAM.

Durability features:
  ✅ Mixed Precision (AMP)    — 30-40% faster, ~2x less VRAM
  ✅ Low RAM design           — Loads small PNGs/TIFs on the fly
  ✅ Auto-resume              — crash/restart picks up from last saved epoch
  ✅ Gradient clipping        — prevents exploding gradients
  ✅ CUDA OOM recovery        — skips batch on out-of-memory
  ✅ Graceful Ctrl+C          — saves checkpoint before exiting
  ✅ Seeded reproducibility   — same result every run
"""

import json
import random
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

# Force UTF-8 output on Windows to avoid emoji encode errors
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.amp import GradScaler, autocast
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

# Data dirs for the pre-tiled patches
BASE_DIR    = Path('D:/Projects/TerraWatch/data/whu_cd/Building change detection dataset_add/1. The two-period image data')
DIR_A       = BASE_DIR / '2012/splited_images/train/image'
DIR_B       = BASE_DIR / '2016/splited_images/train/image'
DIR_MASK    = BASE_DIR / 'change_label/train/patches'

EPOCHS      = 40
BATCH_SIZE  = 8
LR          = 3e-4
PATIENCE    = 10
GRAD_CLIP   = 1.0

CHECKPOINT_PATH = MODELS_DIR / 'urban_checkpoint.pth'
BEST_MODEL_PATH = MODELS_DIR / 'unet_urban.pth'
HISTORY_PATH    = MODELS_DIR / 'urban_training_history.json'
LOG_PATH        = MODELS_DIR / 'urban_training.log'

# ── Logger ────────────────────────────────────────────────────────────────
class Logger:
    def __init__(self, log_path):
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg):
        ts   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{ts}] {msg}'
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode('ascii', errors='replace').decode('ascii'))
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

logger = Logger(LOG_PATH)
logger.log('🏙️  TerraWatch Urban Model Training — v3 (Low RAM Oversampling)')
logger.log(f'    Device : {DEVICE}')
if DEVICE.type == 'cuda':
    logger.log(f'    GPU    : {torch.cuda.get_device_name(0)}')
    logger.log('    AMP    : ENABLED')

# ── Dataset ───────────────────────────────────────────────────────────────
class WHUCDOversampledDataset(Dataset):
    """
    Scans the label folder. Identifies patches with changes vs empty patches.
    Dynamically generates a virtual dataset of size `epoch_size` where
    50% of images are randomly chosen from the `changed` pool, and
    50% are randomly chosen from the `empty` pool.
    """
    def __init__(self, epoch_size=400, split='train', transform=None):
        self.epoch_size = epoch_size
        self.transform = transform
        
        logger.log(f'  [{split}] Scanning patches to separate changed vs empty...')
        
        all_stems = sorted([f.stem for f in DIR_A.glob('*.tif')])
        self.changed = []
        self.empty   = []
        
        # We check the pre-generated PNG masks
        for stem in all_stems:
            mask_path = DIR_MASK / f'{stem}.png'
            if not mask_path.exists():
                continue
            # Read mask; > 0 correctly identifies binary 0/1 images!
            arr = np.array(Image.open(mask_path).convert('L'))
            if arr.max() > 0:
                self.changed.append(stem)
            else:
                self.empty.append(stem)
                
        logger.log(f'  [{split}] Found {len(self.changed)} changed patches and {len(self.empty)} empty patches.')
        
        # If testing/validation, we just use a fixed subset
        self.epoch_files = []
        self.resample()

    def resample(self):
        """Called at the start of every epoch to generate a new mix."""
        if len(self.changed) == 0:
            logger.log("⚠️ WARNING: No changed patches found! The model will train on empty patches.")
            self.epoch_files = random.choices(self.empty, k=self.epoch_size)
            return
            
        n_changed = self.epoch_size // 2
        n_empty   = self.epoch_size - n_changed
        
        c_samples = random.choices(self.changed, k=n_changed)
        e_samples = random.choices(self.empty, k=n_empty)
        
        self.epoch_files = c_samples + e_samples
        random.shuffle(self.epoch_files)

    def __len__(self):
        return len(self.epoch_files)

    def __getitem__(self, idx):
        name = self.epoch_files[idx]
        
        img_a = np.array(Image.open(DIR_A / f'{name}.tif').convert('RGB'), dtype=np.float32) / 255.0
        img_b = np.array(Image.open(DIR_B / f'{name}.tif').convert('RGB'), dtype=np.float32) / 255.0
        
        # Load mask. The previous bug was > 127. Now it is correctly > 0.
        mask_arr = np.array(Image.open(DIR_MASK / f'{name}.png').convert('L'), dtype=np.float32)
        mask     = (mask_arr > 0).astype(np.float32)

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
        # We add heavy augmentation since we are oversampling the same 25 patches!
        return A.Compose([
            A.RandomCrop(256, 256),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Transpose(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.7),
            ToTensorV2(),
        ], additional_targets=targets)
    return A.Compose([
        A.CenterCrop(256, 256),
        ToTensorV2()
    ], additional_targets=targets)

# ── Model ─────────────────────────────────────────────────────────────────
class SiameseUNet(nn.Module):
    def __init__(self, encoder_name='resnet34', encoder_weights=None):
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
    def __init__(self, bce_weight=0.4, smooth=1e-6):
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

# ── Graceful Exit ─────────────────────────────────────────────────────────
_interrupted = False
def _handle_sigint(sig, frame):
    global _interrupted
    print('\n\n⚠️  Ctrl+C — saving checkpoint and exiting after this epoch ...')
    _interrupted = True
signal.signal(signal.SIGINT, _handle_sigint)

# ── Epoch Runners ─────────────────────────────────────────────────────────
def run_train(model, loader, criterion, optimizer, scaler, device, grad_clip):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    loader.dataset.resample() # Get a fresh 50/50 mix of patches!

    pbar = tqdm(loader,
                desc='   🏋️  Train   ',
                bar_format='{desc} |{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}',
                leave=True)
    for step, (a, b, mask) in enumerate(pbar):
        a, b, mask = a.to(device), b.to(device), mask.to(device)
        try:
            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                loss = criterion(model(a, b), mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                torch.cuda.empty_cache()
                optimizer.zero_grad()
                pbar.set_postfix_str('⚠️ OOM')
                continue
            raise
        total_loss += loss.item()
        pbar.set_postfix_str(f'loss={loss.item():.4f}')
    return total_loss / max(len(loader), 1)

def run_val(model, loader, criterion, device):
    model.eval()
    tl, ti, tf = 0, 0, 0
    
    loader.dataset.resample()

    pbar = tqdm(loader,
                desc='   🔍 Validate ',
                bar_format='{desc} |{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}',
                leave=True)
    with torch.no_grad():
        for a, b, mask in pbar:
            a, b, mask = a.to(device), b.to(device), mask.to(device)
            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                logits = model(a, b)
            tl += criterion(logits, mask).item()
            iou, f1 = compute_metrics(logits, mask)
            ti += iou; tf += f1
            pbar.set_postfix_str(f'iou={iou:.3f} f1={f1:.3f}')
    n = max(len(loader), 1)
    return tl / n, ti / n, tf / n

# ── Main ──────────────────────────────────────────────────────────────────
def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = WHUCDOversampledDataset(epoch_size=400, split='train',
                                       transform=get_transforms(train=True))
    val_ds   = WHUCDOversampledDataset(epoch_size=40, split='val',
                                       transform=get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'), drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'))

    logger.log(f'  Batches: {len(train_loader)} train / {len(val_loader)} val per epoch')

    logger.log('\n🧠 Building SiameseUNet (resnet34 encoder) ...')
    model = SiameseUNet(encoder_name='resnet34', encoder_weights=None).to(DEVICE)
    logger.log(f'  Params: {sum(p.numel() for p in model.parameters()):,}')

    criterion = DiceBCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    scaler    = GradScaler('cuda' if DEVICE.type == 'cuda' else 'cpu')

    start_epoch = 1
    best_iou    = 0.0
    no_improve  = 0
    history     = {'train_loss': [], 'val_loss': [], 'val_iou': [], 'val_f1': []}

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
        pretrained = MODELS_DIR / 'unet_change_detection.pth'
        if pretrained.exists():
            try:
                model.load_state_dict(torch.load(pretrained, map_location=DEVICE, weights_only=True))
                logger.log(f'  ✅ Loaded pretrained weights from {pretrained.name}')
            except Exception as e:
                logger.log(f'  ⚠️  Could not load pretrained weights ({e}) — starting fresh')

    logger.log(f'\n🚀 Training for {EPOCHS} epochs (from epoch {start_epoch})')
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
                   f'[elapsed: {int(elapsed_total//60)}m {int(elapsed_total%60)}s | '
                   f'ETA: {eta_str} | LR: {scheduler.get_last_lr()[0]:.2e}]')

        train_loss = run_train(model, train_loader, criterion, optimizer, scaler, DEVICE, GRAD_CLIP)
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
        logger.log(f'   ✅ train={train_loss:.4f}  val={val_loss:.4f}  '
                   f'iou={val_iou:.4f}  f1={val_f1:.4f}  ({epoch_time:.0f}s){saved}')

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

    if not _interrupted and no_improve < PATIENCE and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()


if __name__ == '__main__':
    main()
