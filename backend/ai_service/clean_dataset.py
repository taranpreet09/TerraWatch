"""
Post-hoc cleanup of an india dataset folder.

Applies the same quality gates as india_sampler.py to already-fetched samples:
  - reject water-heavy tiles      (mean NDWI(a) > MAX_WATER_NDWI)
  - reject cloud/shadow tiles     (mean NIR(a) < MIN_NIR_MEAN)
  - reject low-change tiles       (change_px < MIN_CHANGE_PX)

Deletes rejected samples from disk and rewrites metadata.json.

Run:
    python clean_dataset.py --category deforestation
"""

import argparse
import json
from pathlib import Path

import numpy as np

DATA_ROOT      = Path('D:/Projects/TerraWatch/data/india')
MIN_CHANGE_PX  = 300
MAX_WATER_NDWI = -0.05
MIN_NIR_MEAN   = 0.06


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--category', required=True,
                    choices=['deforestation', 'urban', 'water', 'landuse'])
    ap.add_argument('--dry-run', action='store_true',
                    help='Print what would be deleted without deleting.')
    args = ap.parse_args()

    cat_dir  = DATA_ROOT / args.category
    meta_path = cat_dir / 'metadata.json'
    meta = json.loads(meta_path.read_text())
    print(f'Loaded {len(meta)} samples from {meta_path}')

    kept, dropped = [], []
    for m in meta:
        stem = m['id']
        try:
            a    = np.load(cat_dir / f'{stem}_a.npy')
            mask = np.load(cat_dir / f'{stem}_mask.npy')
        except FileNotFoundError:
            dropped.append((stem, 'missing files'))
            continue

        ndwi_a    = float(a[..., 5].mean())
        nir_a     = float(a[..., 3].mean())
        change_px = int(mask.sum())

        reason = None
        if ndwi_a > MAX_WATER_NDWI:
            reason = f'water (NDWI={ndwi_a:.2f})'
        elif nir_a < MIN_NIR_MEAN:
            reason = f'dark (NIR={nir_a:.3f})'
        elif change_px < MIN_CHANGE_PX:
            reason = f'low change ({change_px} px)'

        if reason is None:
            kept.append(m)
        else:
            dropped.append((stem, reason))

    print(f'\nKept:    {len(kept)}')
    print(f'Dropped: {len(dropped)}')
    for stem, reason in dropped:
        print(f'  - {stem}: {reason}')

    if args.dry_run:
        print('\n(dry run — nothing deleted)')
        return

    for stem, _ in dropped:
        for suffix in ['_a.npy', '_b.npy', '_mask.npy']:
            f = cat_dir / f'{stem}{suffix}'
            if f.exists():
                f.unlink()

    # Renumber the survivors so IDs stay contiguous
    renumbered = []
    for i, m in enumerate(kept):
        old_stem = m['id']
        new_stem = f'sample_{i:05d}'
        if old_stem != new_stem:
            for suffix in ['_a.npy', '_b.npy', '_mask.npy']:
                src = cat_dir / f'{old_stem}{suffix}'
                dst = cat_dir / f'{new_stem}{suffix}'
                if src.exists():
                    src.rename(dst)
        m['id'] = new_stem
        renumbered.append(m)

    meta_path.write_text(json.dumps(renumbered, indent=2))
    print(f'\nWrote {len(renumbered)} clean samples to {meta_path}')
    print(f'You can now re-run the sampler to top up:')
    print(f'  python india_sampler.py --category {args.category} --n-tiles 100')


if __name__ == '__main__':
    main()
