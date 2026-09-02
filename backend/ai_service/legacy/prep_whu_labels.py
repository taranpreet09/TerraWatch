"""
WHU-CD Label Preprocessor
=========================
The WHU Building Change Detection dataset ships the change labels as a single
large GeoTIFF per split, but the images are already tiled into 512×512 patches.

This script tiles the label GeoTIFF to match the image patches so the
dataloader can pair them 1-to-1.

Run once:
    python prep_whu_labels.py
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # WHU label TIF is very large

BASE = Path(r'D:/Projects/TerraWatch/data/whu_cd/Building change detection dataset_add/1. The two-period image data')
PATCH_SIZE = 512

for split in ['train', 'test']:
    label_tif = BASE / 'change_label' / split / 'change_label.tif'
    img_dir   = BASE / '2012' / 'splited_images' / split / 'image'
    out_dir   = BASE / 'change_label' / split / 'patches'
    out_dir.mkdir(parents=True, exist_ok=True)

    if not label_tif.exists():
        print(f'⚠️  Label TIF not found for {split}: {label_tif}')
        continue

    print(f'Loading {split} label TIF … (this may take a moment)')
    label_img = Image.open(label_tif).convert('L')
    label_arr = np.array(label_img)
    H, W = label_arr.shape
    print(f'  Label shape: {H} x {W}')

    # Determine grid from existing image patches
    # Patch filenames are like "row_col.tif" e.g. "0_0.tif", "0_1.tif"
    patch_files = sorted(img_dir.glob('*.tif'))
    print(f'  Found {len(patch_files)} image patches in {img_dir.name}/')

    rows = set()
    cols = set()
    for f in patch_files:
        parts = f.stem.split('_')
        rows.add(int(parts[0]))
        cols.add(int(parts[1]))

    n_rows = max(rows) + 1
    n_cols = max(cols) + 1
    print(f'  Grid: {n_rows} rows x {n_cols} cols')

    count = 0
    for r in sorted(rows):
        for c in sorted(cols):
            y0 = r * PATCH_SIZE
            x0 = c * PATCH_SIZE
            y1 = min(y0 + PATCH_SIZE, H)
            x1 = min(x0 + PATCH_SIZE, W)

            patch = label_arr[y0:y1, x0:x1]

            # Pad if on the edge
            if patch.shape != (PATCH_SIZE, PATCH_SIZE):
                padded = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
                padded[:patch.shape[0], :patch.shape[1]] = patch
                patch = padded

            out_path = out_dir / f'{r}_{c}.png'
            Image.fromarray(patch).save(out_path)
            count += 1

    print(f'  ✅ Saved {count} label patches to {out_dir}')

print('\n🎉 Done! Label patches are ready for training.')
