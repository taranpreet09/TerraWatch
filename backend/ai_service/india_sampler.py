"""
TerraWatch India Dataset Sampler
================================
Auto-generates change-detection training data by pulling Sentinel-2 imagery
and label masks from Google Earth Engine.  Everything stays consistent with
the 8-band layout that main.py + gee_fetch.py already expect:

    Band index  0: B2   1: B3   2: B4   3: B8
                4: NDVI 5: NDWI 6: NDBI 7: B11

Categories (all India-focused AOIs):
  deforestation - Sentinel-2 pair + Hansen Global Forest Change loss mask
  urban         - Sentinel-2 pair + ESA WorldCover tree/grass -> built-up change
  water         - Sentinel-2 pair + JRC Global Surface Water yearly change
  landuse       - Sentinel-2 pair + ESA WorldCover any-class change

Output layout:
    data/india/{category}/
        sample_00001_a.npy     (H, W, 8) float32
        sample_00001_b.npy     (H, W, 8) float32
        sample_00001_mask.npy  (H, W)    uint8  (0/1)
        metadata.json          list of {id, aoi, bbox, year_a, year_b, ...}

Run:
    conda activate terrawatch
    cd backend/ai_service
    python india_sampler.py --category deforestation --n-tiles 100
    python india_sampler.py --category urban        --n-tiles 60
    python india_sampler.py --category water        --n-tiles 40
    python india_sampler.py --category landuse      --n-tiles 60
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image as PILImage

try:
    import ee
except ImportError:
    print('ERROR: earthengine-api not installed. Run: pip install earthengine-api', file=sys.stderr)
    sys.exit(1)


# ── Config ────────────────────────────────────────────────────────────────
GEE_PROJECT   = 'terrawatch-489906'
IMG_SIZE      = 256
TILE_DEG      = 0.023   # ~2.56 km at the equator; a 256 px @ 10 m Sentinel-2 tile
MIN_CHANGE_PX = 300     # min labelled-change pixels to accept a tile (~0.46%)
MAX_WATER_NDWI = -0.05  # reject tile if mean NDWI(image_a) > this (water-heavy)
MIN_NIR_MEAN  = 0.06    # reject tile if mean B8(image_a) < this (cloud/shadow)
OUT_ROOT      = Path('D:/Projects/TerraWatch/data/india')

BAND_NAMES = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI', 'NDBI', 'B11']


# ── India Areas of Interest (min_lon, min_lat, max_lon, max_lat) ──────────
AOIS: Dict[str, List[Dict]] = {
    'deforestation': [
        {'name': 'NE_India',       'bbox': [91.5, 24.0, 96.0, 28.5]},   # Assam, Meghalaya, Nagaland, Arunachal
        {'name': 'Western_Ghats',  'bbox': [74.0,  9.5, 77.5, 15.5]},   # Kerala, Karnataka forests
        {'name': 'Central_Belt',   'bbox': [80.5, 19.0, 86.0, 24.0]},   # Chhattisgarh, Jharkhand, Odisha
    ],
    'urban': [
        {'name': 'Delhi_NCR',      'bbox': [76.85, 28.30, 77.55, 28.90]},
        {'name': 'Bengaluru',      'bbox': [77.45, 12.80, 77.85, 13.20]},
        {'name': 'Hyderabad',      'bbox': [78.25, 17.25, 78.70, 17.60]},
        {'name': 'Mumbai_Thane',   'bbox': [72.80, 18.95, 73.20, 19.35]},
        {'name': 'Ahmedabad',      'bbox': [72.45, 22.90, 72.80, 23.20]},
    ],
    'water': [
        {'name': 'Chennai_Reservoirs', 'bbox': [79.85, 12.95, 80.30, 13.30]},
        {'name': 'Chilika_Lake',       'bbox': [85.00, 19.35, 85.65, 19.95]},
        {'name': 'Sardar_Sarovar',     'bbox': [73.45, 21.65, 73.95, 22.15]},
        {'name': 'Assam_Floodplain',   'bbox': [90.50, 25.80, 94.50, 27.20]},   # Brahmaputra
        {'name': 'Bihar_Floodplain',   'bbox': [84.50, 25.30, 87.50, 26.80]},   # Ganges/Kosi
    ],
    'landuse': [
        {'name': 'Punjab_Haryana',     'bbox': [74.50, 29.50, 77.00, 31.50]},   # rice-wheat belt
        {'name': 'Nile_of_India_Cauvery', 'bbox': [76.50, 10.50, 79.00, 12.50]},
        {'name': 'Kerala_Plantations', 'bbox': [76.00,  9.00, 77.20, 10.80]},
    ],
}


# ── Logger ────────────────────────────────────────────────────────────────
def log(msg: str):
    ts = datetime.now().strftime('%H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)


# ── GEE helpers ───────────────────────────────────────────────────────────
def gee_init():
    log(f'Initializing GEE (project={GEE_PROJECT}) ...')
    ee.Initialize(project=GEE_PROJECT)
    log('GEE ready.')


def s2_composite(geometry: ee.Geometry, year: int) -> Optional[ee.Image]:
    """Median Sentinel-2 SR composite for a year, cloud-filtered progressively."""
    attempts = [
        {'start': f'{year}-01-01', 'end': f'{year}-12-31', 'cloud': 20},
        {'start': f'{year}-01-01', 'end': f'{year}-12-31', 'cloud': 45},
        {'start': f'{year-1}-06-01', 'end': f'{year+1}-06-30', 'cloud': 60},
    ]
    for a in attempts:
        col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
               .filterBounds(geometry)
               .filterDate(a['start'], a['end'])
               .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', a['cloud'])))
        if col.size().getInfo() > 0:
            return col.sort('CLOUDY_PIXEL_PERCENTAGE').median()
    return None


# Sentinel-2 native scale (meters).  We reproject everything to this so
# sampleRectangle returns a real IMG_SIZE x IMG_SIZE grid instead of a
# single-pixel fallback.
SCALE_METERS = 10


def to_8band_image(composite: ee.Image) -> ee.Image:
    """Return an image with our fixed 8-band layout, pinned to a 10 m grid."""
    ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndwi = composite.normalizedDifference(['B3', 'B8']).rename('NDWI')
    ndbi = composite.normalizedDifference(['B11', 'B8']).rename('NDBI')
    img = (composite.select(['B2', 'B3', 'B4', 'B8'])
           .addBands([ndvi, ndwi, ndbi, composite.select('B11')]))
    # Force a fixed projection.  Without this, sampleRectangle on a
    # composite returns a 1-pixel grid because the median has no CRS.
    return img.reproject(crs='EPSG:3857', scale=SCALE_METERS)


def _resample_2d(arr: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resample a 2D array to (size, size) using PIL."""
    if arr.ndim == 0 or arr.size == 1:
        return np.full((size, size), float(arr.flat[0]), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    pil = PILImage.fromarray(arr.astype(np.float32))
    pil = pil.resize((size, size), PILImage.BILINEAR)
    return np.array(pil, dtype=np.float32)


def sample_to_numpy(image: ee.Image, geometry: ee.Geometry,
                    bands: List[str],
                    reproject: bool = True) -> Optional[np.ndarray]:
    """
    Sample a rectangle to numpy (H, W, C).  Returns None if fetch fails or the
    returned grid is a single pixel (which indicates the projection wasn't set).
    """
    if reproject:
        image = image.reproject(crs='EPSG:3857', scale=SCALE_METERS)
    try:
        data = image.sampleRectangle(region=geometry, defaultValue=0).getInfo()
    except Exception as e:
        log(f'   sampleRectangle failed: {e}')
        return None

    channels = []
    for band in bands:
        raw = data['properties'].get(band)
        if raw is None:
            log(f'   band {band} missing from sample response')
            return None
        arr = np.array(raw, dtype=np.float32)

        # Reject "degenerate" fetches — 1 x 1 or 2 x 2 grids mean GEE
        # collapsed the tile to a single pixel.  We'd rather retry.
        if arr.ndim < 2 or min(arr.shape[:2]) < 8:
            log(f'   band {band} came back as shape {arr.shape} — degenerate, skipping tile')
            return None

        if arr.shape[:2] != (IMG_SIZE, IMG_SIZE):
            arr = _resample_2d(arr, IMG_SIZE)

        if band in ('B2', 'B3', 'B4', 'B8', 'B11'):
            arr = arr / 10000.0
        channels.append(arr)
    return np.stack(channels, axis=-1)


# ── Label builders per category ───────────────────────────────────────────
def label_deforestation(geometry: ee.Geometry, year_a: int, year_b: int) -> ee.Image:
    """Hansen loss mask: 1 where forest loss happened between year_a and year_b.

    Uses v1_13 (2025 release, covers 2000-2025) — the current asset.  The
    previous v1_11 (2023) is on the deprecation path.  See:
    https://developers.google.com/earth-engine/datasets/catalog/UMD_hansen_global_forest_change_2025_v1_13
    """
    hansen = ee.Image('UMD/hansen/global_forest_change_2025_v1_13')
    lossyear = hansen.select('lossyear')  # loss year encoded as 1..25 => 2001..2025
    ya = year_a - 2000
    yb = year_b - 2000
    return lossyear.gt(ya).And(lossyear.lte(yb)).rename('mask').toByte()


def label_urban(geometry: ee.Geometry, year_a: int, year_b: int) -> Optional[ee.Image]:
    """WorldCover tree/grass -> built-up between two years (only 2020 & 2021 exist)."""
    if year_a != 2020 or year_b != 2021:
        # fall back: use static 2021 built-up as a coarse proxy of urban footprint
        wc = ee.Image('ESA/WorldCover/v200/2021').select('Map')
        return wc.eq(50).rename('mask').toByte()
    wc_a = ee.Image('ESA/WorldCover/v100/2020').select('Map')
    wc_b = ee.Image('ESA/WorldCover/v200/2021').select('Map')
    was_veg  = wc_a.eq(10).Or(wc_a.eq(20)).Or(wc_a.eq(30))   # tree, shrub, grass
    now_urb  = wc_b.eq(50)
    return was_veg.And(now_urb).rename('mask').toByte()


def label_water(geometry: ee.Geometry, year_a: int, year_b: int) -> ee.Image:
    """JRC yearly water presence delta: 1 where water disappeared or appeared."""
    gsw = ee.ImageCollection('JRC/GSW1_4/YearlyHistory')
    def year_water(y):
        img = gsw.filter(ee.Filter.eq('year', y)).first()
        return img.select('waterClass').gte(2)  # seasonal or permanent water
    wa = year_water(year_a)
    wb = year_water(year_b)
    return wa.neq(wb).rename('mask').toByte()


def label_landuse(geometry: ee.Geometry, year_a: int, year_b: int) -> ee.Image:
    """WorldCover any-class change between 2020 (v100) and 2021 (v200)."""
    wc_a = ee.Image('ESA/WorldCover/v100/2020').select('Map')
    wc_b = ee.Image('ESA/WorldCover/v200/2021').select('Map')
    return wc_a.neq(wc_b).rename('mask').toByte()


LABEL_FN = {
    'deforestation': label_deforestation,
    'urban':         label_urban,
    'water':         label_water,
    'landuse':       label_landuse,
}


# ── Tile sampling ─────────────────────────────────────────────────────────
def random_tile_bbox(aoi_bbox: List[float]) -> List[float]:
    """Pick a random TILE_DEG square inside the AOI bbox."""
    lon_min, lat_min, lon_max, lat_max = aoi_bbox
    x = random.uniform(lon_min, lon_max - TILE_DEG)
    y = random.uniform(lat_min, lat_max - TILE_DEG)
    return [x, y, x + TILE_DEG, y + TILE_DEG]


def tile_geometry(tile_bbox: List[float]) -> ee.Geometry:
    x0, y0, x1, y1 = tile_bbox
    return ee.Geometry.Rectangle([x0, y0, x1, y1])


def _bbox_key(bbox: List[float], precision: int = 4) -> Tuple[float, ...]:
    """Round bbox coords to detect near-duplicate tile locations."""
    return tuple(round(v, precision) for v in bbox)


# ── Main sampling loop ────────────────────────────────────────────────────
def sample_category(category: str, n_tiles: int, year_a: int, year_b: int,
                    seed: int = 42):
    aois       = AOIS[category]
    label_fn   = LABEL_FN[category]
    out_dir    = OUT_ROOT / category
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / 'metadata.json'
    metadata  = json.loads(meta_path.read_text()) if meta_path.exists() else []
    start_idx = len(metadata)

    # Advance the RNG based on how many samples already exist so a resume
    # generates a fresh sequence of tile bboxes instead of re-fetching the
    # same ones. Also track already-sampled bboxes as a hard dedup guard.
    random.seed(seed + start_idx)
    seen_bboxes = {_bbox_key(m['bbox']) for m in metadata if 'bbox' in m}

    log(f'Sampling {n_tiles} tiles for [{category}]  years {year_a} -> {year_b}')
    log(f'  AOIs: {[a["name"] for a in aois]}')
    log(f'  Output: {out_dir}')
    log(f'  Resuming from index {start_idx}' if start_idx else '  Starting fresh')
    log(f'  RNG seed: {seed + start_idx}  |  Known bboxes: {len(seen_bboxes)}')

    accepted = 0
    attempts = 0
    max_attempts = n_tiles * 6   # allow up to 6x rejects (clouds, no change, etc.)

    while accepted < n_tiles and attempts < max_attempts:
        attempts += 1
        aoi        = random.choice(aois)
        tile_bbox  = random_tile_bbox(aoi['bbox'])
        key        = _bbox_key(tile_bbox)

        # Hard dedup — never fetch the same tile location twice.
        if key in seen_bboxes:
            if attempts % 20 == 0:
                log(f'   [{accepted}/{n_tiles}] attempt {attempts} — skipping duplicate bbox')
            continue
        seen_bboxes.add(key)

        geom       = tile_geometry(tile_bbox)

        # 1. Fetch S2 composites
        comp_a = s2_composite(geom, year_a)
        comp_b = s2_composite(geom, year_b)
        if comp_a is None or comp_b is None:
            continue

        img_a = to_8band_image(comp_a)
        img_b = to_8band_image(comp_b)

        # 2. Fetch label mask
        try:
            mask_img = label_fn(geom, year_a, year_b)
        except Exception as e:
            log(f'   label build failed: {e}')
            continue

        # 3. Materialize to numpy
        arr_a    = sample_to_numpy(img_a, geom, BAND_NAMES)
        arr_b    = sample_to_numpy(img_b, geom, BAND_NAMES)
        arr_mask = sample_to_numpy(mask_img, geom, ['mask'])

        if arr_a is None or arr_b is None or arr_mask is None:
            continue

        # ── Quality filters on the "before" image ─────────────────────────
        ndwi_a = arr_a[..., 5].mean()   # band index 5 = NDWI
        nir_a  = arr_a[..., 3].mean()   # band index 3 = B8 (NIR)

        if ndwi_a > MAX_WATER_NDWI:
            if attempts % 10 == 0:
                log(f'   [{accepted}/{n_tiles}] attempt {attempts} — rejecting water tile (NDWI={ndwi_a:.2f})')
            continue

        if nir_a < MIN_NIR_MEAN:
            if attempts % 10 == 0:
                log(f'   [{accepted}/{n_tiles}] attempt {attempts} — rejecting dark tile (NIR={nir_a:.3f}, likely cloud/shadow)')
            continue

        # ── Change coverage filter ────────────────────────────────────────
        mask_bin  = (arr_mask[..., 0] > 0).astype(np.uint8)
        change_px = int(mask_bin.sum())

        if change_px < MIN_CHANGE_PX:
            if attempts % 10 == 0:
                log(f'   [{accepted}/{n_tiles}] attempt {attempts} — skipping low-change tile ({change_px} px)')
            continue

        # 4. Save
        idx  = start_idx + accepted
        stem = f'sample_{idx:05d}'
        np.save(out_dir / f'{stem}_a.npy',    arr_a)
        np.save(out_dir / f'{stem}_b.npy',    arr_b)
        np.save(out_dir / f'{stem}_mask.npy', mask_bin)

        metadata.append({
            'id':          stem,
            'aoi':         aoi['name'],
            'bbox':        tile_bbox,
            'year_a':      year_a,
            'year_b':      year_b,
            'change_px':   change_px,
            'change_pct':  round(100 * change_px / mask_bin.size, 2),
        })
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        accepted += 1
        log(f'  [{accepted}/{n_tiles}] {stem}  aoi={aoi["name"]}  change={change_px}px ({metadata[-1]["change_pct"]}%)')

    log(f'Done. Accepted {accepted}/{n_tiles} tiles after {attempts} attempts.')
    log(f'Metadata written to {meta_path}')


# ── CLI ───────────────────────────────────────────────────────────────────
DEFAULT_YEARS = {
    'deforestation': (2018, 2023),
    'urban':         (2020, 2021),   # WorldCover only has these two years
    'water':         (2019, 2022),
    'landuse':       (2020, 2021),
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--category', required=True,
                   choices=list(AOIS.keys()),
                   help='Which category to sample')
    p.add_argument('--n-tiles', type=int, default=100,
                   help='Target number of tiles with change')
    p.add_argument('--year-a', type=int, help='Earlier year (default depends on category)')
    p.add_argument('--year-b', type=int, help='Later year (default depends on category)')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    ya, yb = DEFAULT_YEARS[args.category]
    year_a = args.year_a or ya
    year_b = args.year_b or yb

    gee_init()
    t0 = time.time()
    sample_category(args.category, args.n_tiles, year_a, year_b, seed=args.seed)
    log(f'Total time: {(time.time() - t0):.1f}s')


if __name__ == '__main__':
    main()
