"""
TerraWatch India Trainer
========================
Unified Siamese U-Net trainer that works for every category sampled by
`india_sampler.py`.  It reads the (image_a, image_b, mask) triples straight
off disk, so there's no dataset-specific plumbing.

Model input: 6 channels — B, G, R, NIR, NDVI, NDWI.  That's the whole point of
the pivot: we feed the network the spectral indices instead of throwing them
away.

Durability features carried over from the legacy trainers:
  - Mixed precision (AMP)
  - Resume from checkpoint
  - Gradient clipping
  - CUDA OOM recovery
  - Graceful Ctrl+C
  - Reproducible seed
  - Persistent training log
  - IoU + F1 metrics

Run:
    conda activate terrawatch
    cd backend/ai_service
    python train_india.py --category deforestation
    python train_india.py --category urban --epochs 40
"""

import argparse
import json
import random
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import albumentations as A
import segmentation_models_pytorch as smp
from albumentations.pytorch import ToTensorV2

# ── Force UTF-8 output on Windows ─────────────────────────────────────────
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ── Reproducibility ───────────────────────────────────────────────────────
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Config ────────────────────────────────────────────────────────────────
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODELS_DIR = Path('D:/Projects/TerraWatch/models')
DATA_ROOT  = Path('D:/Projects/TerraWatch/data/india')

# Band indices — must match india_sampler.py output
# 0=B2 1=B3 2=B4 3=B8 4=NDVI 5=NDWI 6=NDBI 7=B11
DEFAULT_CHANNELS = [0, 1, 2, 3, 4, 5]   # B, G, R, NIR, NDVI, NDWI


# ── Logger ────────────────────────────────────────────────────────────────
class Logger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str):
        ts   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{ts}] {msg}'
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode('ascii', errors='replace').decode('ascii'))
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


# ── Dataset ───────────────────────────────────────────────────────────────
class IndiaDataset(Dataset):
    """Loads (image_a, image_b, mask) triples from data/india/{category}/."""
    def __init__(self, category: str, indices: List[int],
                 channels: List[int], transform=None, logger: Logger = None):
        self.dir = DATA_ROOT / category
        assert self.dir.exists(), f'Missing dataset dir: {self.dir}'

        meta_path = self.dir / 'metadata.json'
        self.meta = json.loads(meta_path.read_text())
        self.meta = [self.meta[i] for i in indices]

        self.channels  = channels
        self.transform = transform
        if logger:
            logger.log(f'  Dataset [{category}] {len(self.meta)} samples '
                       f'({len(channels)} channels)')

    def __len__(self):
        return len(self.meta)

    def _load(self, stem: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        a    = np.load(self.dir / f'{stem}_a.npy')[..., self.channels]
        b    = np.load(self.dir / f'{stem}_b.npy')[..., self.channels]
        mask = np.load(self.dir / f'{stem}_mask.npy').astype(np.float32)
        return a.astype(np.float32), b.astype(np.float32), mask

    def __getitem__(self, idx):
        m = self.meta[idx]
        img_a, img_b, mask = self._load(m['id'])

        # Percentile stretch reflectance channels to stabilize scale
        img_a = self._stretch(img_a)
        img_b = self._stretch(img_b)

        if self.transform:
            aug   = self.transform(image=img_a, image_b=img_b, mask=mask)
            img_a = aug['image']
            img_b = aug['image_b']
            mask  = aug['mask'].unsqueeze(0)
        else:
            img_a = torch.from_numpy(img_a).permute(2, 0, 1)
            img_b = torch.from_numpy(img_b).permute(2, 0, 1)
            mask  = torch.from_numpy(mask).unsqueeze(0)

        return img_a.float(), img_b.float(), mask.float()

    @staticmethod
    def _stretch(arr: np.ndarray) -> np.ndarray:
        """Per-channel 2/98 percentile stretch to [0, 1]."""
        out = np.zeros_like(arr, dtype=np.float32)
        for c in range(arr.shape[-1]):
            ch = arr[..., c]
            finite = ch[np.isfinite(ch)]
            if len(finite) == 0:
                continue
            lo, hi = np.percentile(finite, (2, 98))
            if hi <= lo:
                continue
            out[..., c] = np.clip((ch - lo) / (hi - lo), 0, 1)
        return out


def get_transforms(train: bool, crop_size: int = 256):
    """
    Multi-channel safe augmentations. We skip photometric ops like
    ColorJitter because Albumentations restricts them to 1 or 3 channels
    and we feed 6 (B, G, R, NIR, NDVI, NDWI).
    """
    targets = {'image_b': 'image'}
    if train:
        return A.Compose([
            A.RandomCrop(crop_size, crop_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Transpose(p=0.5),
            ToTensorV2(),
        ], additional_targets=targets)
    return A.Compose([
        A.CenterCrop(crop_size, crop_size),
        ToTensorV2(),
    ], additional_targets=targets)


# ── Model ─────────────────────────────────────────────────────────────────
class SiameseUNet(nn.Module):
    def __init__(self, in_channels: int = 6,
                 encoder_name: str = 'resnet18',
                 encoder_weights: str = 'imagenet'):
        super().__init__()
        base = smp.Unet(
            encoder_name    = encoder_name,
            encoder_weights = encoder_weights,
            in_channels     = in_channels,
            classes         = 1,
            activation      = None,
        )
        self.enc = base.encoder
        self.dec = base.decoder
        self.seg = base.segmentation_head

    def forward(self, a, b):
        fa, fb = self.enc(a), self.enc(b)
        diff   = [torch.abs(x - y) for x, y in zip(fa, fb)]
        return self.seg(self.dec(diff))


# ── Loss ──────────────────────────────────────────────────────────────────
class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, smooth: float = 1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce  = self.bce(logits, targets)
        prob = torch.sigmoid(logits)
        inter = (prob * targets).sum(dim=(2, 3))
        dice  = 1 - (2 * inter + self.smooth) / (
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


# ── Graceful exit ─────────────────────────────────────────────────────────
_interrupted = False
def _handle_sigint(sig, frame):
    global _interrupted
    print('\n\n⚠️  Ctrl+C — saving checkpoint and exiting after this epoch ...')
    _interrupted = True
signal.signal(signal.SIGINT, _handle_sigint)


# ── Epoch runners ─────────────────────────────────────────────────────────
def run_train(model, loader, criterion, optimizer, scaler, device, grad_clip):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc='   train', leave=True,
                bar_format='{desc} |{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}')
    for a, b, mask in pbar:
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
                pbar.set_postfix_str('OOM')
                continue
            raise
        total_loss += loss.item()
        pbar.set_postfix_str(f'loss={loss.item():.4f}')

    return total_loss / max(len(loader), 1)


def run_val(model, loader, criterion, device):
    model.eval()
    tl, ti, tf = 0, 0, 0

    pbar = tqdm(loader, desc='   val  ', leave=True,
                bar_format='{desc} |{bar:30}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}')
    with torch.no_grad():
        for a, b, mask in pbar:
            a, b, mask = a.to(device), b.to(device), mask.to(device)
            with autocast('cuda' if device.type == 'cuda' else 'cpu'):
                logits = model(a, b)
            tl += criterion(logits, mask).item()
            iou, f1 = compute_metrics(logits, mask)
            ti += iou
            tf += f1
            pbar.set_postfix_str(f'iou={iou:.3f} f1={f1:.3f}')
    n = max(len(loader), 1)
    return tl / n, ti / n, tf / n


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--category', required=True,
                    choices=['deforestation', 'urban', 'water', 'landuse'])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--val-frac', type=float, default=0.15)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--in-channels', type=int, default=6,
                    help='6 = B G R NIR NDVI NDWI (default). 3 = RGB only.')
    ap.add_argument('--crop-size', type=int, default=256)
    ap.add_argument('--encoder', default='resnet18',
                    choices=['resnet18', 'resnet34', 'resnet50'],
                    help='Encoder backbone (bigger = slower but usually higher IoU)')
    args = ap.parse_args()

    seed_everything(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Paths ──
    checkpoint_path = MODELS_DIR / f'india_{args.category}_checkpoint.pth'
    best_model_path = MODELS_DIR / f'unet_india_{args.category}.pth'
    history_path    = MODELS_DIR / f'india_{args.category}_history.json'
    log_path        = MODELS_DIR / f'india_{args.category}_train.log'
    logger = Logger(log_path)

    logger.log(f'TerraWatch India Trainer — category={args.category}')
    logger.log(f'  device={DEVICE}  channels={args.in_channels}  '
               f'epochs={args.epochs}  batch={args.batch_size}  lr={args.lr}')
    if DEVICE.type == 'cuda':
        logger.log(f'  GPU: {torch.cuda.get_device_name(0)}  AMP=ON')

    # Channel selection
    channels = list(range(args.in_channels)) if args.in_channels != 6 else DEFAULT_CHANNELS

    # ── Train/val split (stratified by AOI) ──
    # Random splits can accidentally under-represent an AOI in val — with
    # only a handful of AOIs and distinct forest textures per region
    # (evergreen vs deciduous vs mixed), that produces misleading val IoU.
    # We instead take val_frac from *each* AOI so every region contributes.
    meta = json.loads((DATA_ROOT / args.category / 'metadata.json').read_text())
    n_total = len(meta)
    assert n_total > 4, f'Only {n_total} samples — sample more before training'

    rng = np.random.default_rng(args.seed)

    by_aoi: dict = {}
    for i, m in enumerate(meta):
        by_aoi.setdefault(m.get('aoi', 'unknown'), []).append(i)

    train_idx, val_idx = [], []
    for aoi, indices in by_aoi.items():
        indices = list(indices)
        rng.shuffle(indices)
        n_val_aoi = max(1, int(round(len(indices) * args.val_frac)))
        val_idx.extend(indices[:n_val_aoi])
        train_idx.extend(indices[n_val_aoi:])

    train_idx = sorted(train_idx)
    val_idx   = sorted(val_idx)
    logger.log(f'  train: {len(train_idx)}  val: {len(val_idx)}  (total {n_total})')
    for aoi, indices in by_aoi.items():
        n_v = sum(1 for i in indices if i in set(val_idx))
        n_t = len(indices) - n_v
        logger.log(f'    {aoi}: {n_t} train / {n_v} val')

    train_ds = IndiaDataset(args.category, train_idx, channels,
                            transform=get_transforms(train=True,  crop_size=args.crop_size),
                            logger=logger)
    val_ds   = IndiaDataset(args.category, val_idx,   channels,
                            transform=get_transforms(train=False, crop_size=args.crop_size),
                            logger=logger)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'), drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=0, pin_memory=(DEVICE.type == 'cuda'))
    logger.log(f'  batches: {len(train_loader)} train / {len(val_loader)} val')

    # ── Model / optim ──
    model = SiameseUNet(in_channels=len(channels), encoder_name=args.encoder,
                        encoder_weights='imagenet').to(DEVICE)
    logger.log(f'  encoder: {args.encoder}  params: {sum(p.numel() for p in model.parameters()):,}')

    criterion = DiceBCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    scaler    = GradScaler('cuda' if DEVICE.type == 'cuda' else 'cpu')

    start_epoch = 1
    best_iou    = 0.0
    no_improve  = 0
    history     = {'train_loss': [], 'val_loss': [], 'val_iou': [], 'val_f1': []}

    # ── Resume ──
    if checkpoint_path.exists():
        logger.log(f'Resuming from {checkpoint_path}')
        ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch = ckpt['epoch'] + 1
        best_iou    = ckpt['best_iou']
        no_improve  = ckpt['no_improve']
        history     = ckpt.get('history', history)
        logger.log(f'  resumed at epoch {start_epoch}  best_iou={best_iou:.4f}')

    logger.log(f'Training for {args.epochs} epochs, starting at {start_epoch}')
    logger.log('=' * 72)

    training_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        if _interrupted:
            break

        epoch_start = time.time()
        elapsed = epoch_start - training_start
        if epoch > start_epoch:
            eps_done = epoch - start_epoch
            eta = elapsed / eps_done * (args.epochs - epoch + 1)
            eta_str = f'{int(eta // 60)}m {int(eta % 60)}s'
        else:
            eta_str = '...'

        logger.log(f'Epoch {epoch:02d}/{args.epochs}  '
                   f'[elapsed {int(elapsed // 60)}m {int(elapsed % 60)}s | ETA {eta_str} | '
                   f'lr={scheduler.get_last_lr()[0]:.2e}]')

        train_loss = run_train(model, train_loader, criterion, optimizer, scaler,
                               DEVICE, grad_clip=1.0)
        val_loss, val_iou, val_f1 = run_val(model, val_loader, criterion, DEVICE)
        scheduler.step()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        history['val_f1'].append(val_f1)

        saved = ''
        if val_iou > best_iou:
            best_iou = val_iou
            no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            saved = ' [BEST]'
        else:
            no_improve += 1

        et = time.time() - epoch_start
        logger.log(f'  train={train_loss:.4f}  val={val_loss:.4f}  '
                   f'iou={val_iou:.4f}  f1={val_f1:.4f}  ({et:.0f}s){saved}')

        torch.save({
            'epoch': epoch, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'best_iou': best_iou,
            'no_improve': no_improve, 'history': history,
            'in_channels': len(channels), 'category': args.category,
        }, checkpoint_path)
        history_path.write_text(json.dumps(history, indent=2))

        if no_improve >= args.patience:
            logger.log(f'Early stopping — no improvement for {args.patience} epochs')
            break
        if _interrupted:
            logger.log('Interrupted — checkpoint saved. Re-run to resume.')
            break

    logger.log('=' * 72)
    logger.log(f'Done. Best val IoU: {best_iou:.4f}')
    logger.log(f'Best weights: {best_model_path}')

    if not _interrupted and no_improve < args.patience and checkpoint_path.exists():
        checkpoint_path.unlink()
        logger.log('Checkpoint removed (training complete).')


if __name__ == '__main__':
    main()
