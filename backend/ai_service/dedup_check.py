"""
Check for duplicate samples in a category directory by hashing each file's
raw bytes.  Prints pairs that share the same hash.

Run:
    python dedup_check.py --category deforestation
    python dedup_check.py --category deforestation --delete   # remove dupes
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

DATA_ROOT = Path('D:/Projects/TerraWatch/data/india')


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--category', required=True,
                    choices=['deforestation', 'urban', 'water', 'landuse'])
    ap.add_argument('--delete', action='store_true',
                    help='Delete duplicate samples (keeps the earliest one)')
    args = ap.parse_args()

    cat_dir  = DATA_ROOT / args.category
    meta_path = cat_dir / 'metadata.json'
    meta = json.loads(meta_path.read_text())
    print(f'Loaded {len(meta)} samples from {meta_path}')

    # Hash the "_a" file for each sample — that's the input, most likely to
    # collide if the sampler re-fetched the same tile.
    by_hash = defaultdict(list)
    for m in meta:
        stem = m['id']
        a_path = cat_dir / f'{stem}_a.npy'
        if not a_path.exists():
            print(f'  missing: {stem}_a.npy')
            continue
        h = md5(a_path)
        by_hash[h].append(m)

    dup_groups = [g for g in by_hash.values() if len(g) > 1]

    print(f'\nUnique hashes: {len(by_hash)}')
    print(f'Duplicate groups: {len(dup_groups)}')
    total_dupes = sum(len(g) - 1 for g in dup_groups)
    print(f'Extra (duplicate) samples: {total_dupes}')

    if not dup_groups:
        print('\nNo duplicates found — dataset is clean.')
        return

    print('\nDuplicate groups (keeping first, marking others for removal):')
    to_delete = []
    for i, group in enumerate(dup_groups, 1):
        kept = group[0]
        drops = group[1:]
        print(f'\n  Group {i} — {len(group)} copies of {kept["id"]} '
              f'(AOI={kept["aoi"]}, change={kept["change_pct"]}%, bbox={kept["bbox"][:2]}...)')
        print(f'    keep: {kept["id"]}')
        for d in drops:
            print(f'    drop: {d["id"]}  (AOI={d["aoi"]}, change={d["change_pct"]}%)')
            to_delete.append(d['id'])

    if not args.delete:
        print(f'\n(dry run — pass --delete to actually remove {len(to_delete)} duplicates)')
        return

    # Remove duplicates from disk and metadata
    for stem in to_delete:
        for suffix in ['_a.npy', '_b.npy', '_mask.npy']:
            f = cat_dir / f'{stem}{suffix}'
            if f.exists():
                f.unlink()

    delete_set = set(to_delete)
    kept_meta = [m for m in meta if m['id'] not in delete_set]

    # Renumber to keep IDs contiguous
    renumbered = []
    for i, m in enumerate(kept_meta):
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
    print(f'\nRemoved {len(to_delete)} duplicates. '
          f'{len(renumbered)} unique samples remain.')


if __name__ == '__main__':
    main()
