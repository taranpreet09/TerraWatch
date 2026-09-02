"""
TerraWatch — Sample Preview
===========================
Renders N random (image_a | image_b | overlay | binary mask) rows from a
category so you can eyeball whether the auto-labels match visible change.

Output: data/india/{category}/_preview.png

Run:
    python preview_samples.py --category deforestation --n 6
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA_ROOT = Path('D:/Projects/TerraWatch/data/india')

# Band indices (must match india_sampler.py / gee_fetch.py)
B_RED, B_GREEN, B_BLUE = 2, 1, 0
B_NIR = 3

# Which bands to show as RGB per category
DISPLAY = {
    'deforestation': ('nir_false_color', 'NIR false color — vegetation = red'),
    'vegetation':    ('nir_false_color', 'NIR false color — vegetation = red'),
    'urban':         ('true_color',      'True color RGB'),
    'landuse':       ('true_color',      'True color RGB'),
    'water':         ('true_color',      'True color RGB'),
}


def percentile_stretch(arr: np.ndarray, p_lo: float = 2, p_hi: float = 98) -> np.ndarray:
    """Per-channel percentile stretch to [0, 1]."""
    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[-1]):
        ch = arr[..., c]
        valid = ch[np.isfinite(ch)]
        if len(valid) == 0:
            continue
        lo, hi = np.percentile(valid, (p_lo, p_hi))
        if hi <= lo:
            continue
        out[..., c] = np.clip((ch - lo) / (hi - lo), 0, 1)
    return out


def make_display(arr: np.ndarray, mode: str) -> np.ndarray:
    """Turn an 8-band array into a displayable (H, W, 3) uint8 image."""
    if mode == 'true_color':
        rgb = np.stack([arr[..., B_RED], arr[..., B_GREEN], arr[..., B_BLUE]], axis=-1)
    else:  # nir_false_color — NIR / Red / Green
        rgb = np.stack([arr[..., B_NIR], arr[..., B_RED], arr[..., B_GREEN]], axis=-1)
    rgb = percentile_stretch(rgb)
    return (rgb * 255).astype(np.uint8)


def overlay_mask(img: np.ndarray, mask: np.ndarray,
                 color=(255, 240, 0), alpha: float = 0.75) -> np.ndarray:
    """Highlight changed pixels with a bright color that contrasts NIR red."""
    out = img.copy().astype(np.float32)
    m = mask.astype(bool)
    for c in range(3):
        out[..., c][m] = out[..., c][m] * (1 - alpha) + color[c] * alpha
    return out.clip(0, 255).astype(np.uint8)


def mask_as_rgb(mask: np.ndarray) -> np.ndarray:
    """Render binary mask as a black/white RGB image."""
    m = (mask.astype(bool).astype(np.uint8)) * 255
    return np.stack([m, m, m], axis=-1)


def build_grid(quads, titles, header,
               tile_size: int = 256, pad: int = 8,
               label_h: int = 22, header_h: int = 36,
               side_label_w: int = 180) -> Image.Image:
    """Compose an N x 4 image grid with per-column labels and side metadata."""
    n_cols = 4
    n_rows = len(quads)
    row_w = n_cols * tile_size + (n_cols + 1) * pad + side_label_w
    row_h = tile_size + label_h + pad
    total_h = header_h + n_rows * row_h + pad

    canvas = Image.new('RGB', (row_w, total_h), 'white')
    draw = ImageDraw.Draw(canvas)

    try:
        font       = ImageFont.truetype('arial.ttf', 14)
        font_small = ImageFont.truetype('arial.ttf', 11)
    except Exception:
        font       = ImageFont.load_default()
        font_small = font

    draw.text((pad, pad), header, fill='black', font=font)

    col_labels = [
        'image_a (before)',
        'image_b (after)',
        'overlay (change = yellow)',
        'binary mask',
    ]

    for i, (imgs, title) in enumerate(zip(quads, titles)):
        y = header_h + i * row_h
        for j, im in enumerate(imgs):
            x = pad + j * (tile_size + pad)
            canvas.paste(Image.fromarray(im).resize((tile_size, tile_size)), (x, y))
            draw.text((x, y + tile_size + 2), col_labels[j], fill='black', font=font_small)

        side_x = n_cols * tile_size + (n_cols + 1) * pad
        draw.text((side_x, y), title, fill='black', font=font_small)

    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--category', default='deforestation',
                    choices=['deforestation', 'urban', 'water', 'landuse'])
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    cat_dir   = DATA_ROOT / args.category
    meta_path = cat_dir / 'metadata.json'
    assert meta_path.exists(), f'No metadata at {meta_path} — sample this category first'

    meta = json.loads(meta_path.read_text())
    if not meta:
        raise RuntimeError('metadata.json is empty')

    random.seed(args.seed)
    picks = random.sample(meta, min(args.n, len(meta)))

    mode, mode_label = DISPLAY[args.category]

    quads, titles = [], []
    for m in picks:
        stem = m['id']
        a    = np.load(cat_dir / f'{stem}_a.npy')
        b    = np.load(cat_dir / f'{stem}_b.npy')
        mask = np.load(cat_dir / f'{stem}_mask.npy')

        disp_a  = make_display(a, mode)
        disp_b  = make_display(b, mode)
        overlay = overlay_mask(disp_b, mask)
        mrgb    = mask_as_rgb(mask)

        quads.append((disp_a, disp_b, overlay, mrgb))
        titles.append(
            f'{stem}\n'
            f'AOI: {m["aoi"]}\n'
            f'{m["year_a"]} -> {m["year_b"]}\n'
            f'change: {m["change_pct"]}%'
        )

    header = (f'TerraWatch preview — category="{args.category}"  |  '
              f'{mode_label}  |  {len(picks)} samples')
    grid = build_grid(quads, titles, header)

    out_path = cat_dir / '_preview.png'
    grid.save(out_path)
    print(f'Wrote preview: {out_path}')
    print('Column 3 (yellow highlight) should sit on visibly cleared / non-red patches.')


if __name__ == '__main__':
    main()
