"""
TerraWatch — GEE Fetch Script
Called by the Node.js worker to fetch satellite imagery for a given region.

Any user-drawn AOI is split into a grid of fixed-size sub-tiles at native
Sentinel-2 resolution (~10 m) so ground sampling distance stays constant
regardless of AOI size.  This is the fix for "big AOI → washed-out
hotspots" — see CONVLSTM_UPGRADE.md (Motivation section) and the tiling
discussion in the design chat.

Usage:
    python gee_fetch.py --region '{"type":"Polygon","coordinates":[...]}' \
                        --years 2018,2023 \
                        --output /path/to/results \
                        --analysis_type deforestation

Outputs JSON to stdout:
    {
      "grid":    [n_rows, n_cols],
      "bbox":    [lon_min, lat_min, lon_max, lat_max],
      "tile_km": 2.56,
      "years": {
        "2018": [
          {"row": 0, "col": 0, "path": "...", "bbox": [lo, la, lo, la]},
          ...
        ],
        "2023": [...]
      }
    }

Band layout in each saved .npy (axis=-1):
    Index  Name    Present for
    0      B2      all
    1      B3      all
    2      B4      all
    3      B8      all
    4      NDVI    all          (B8-B4)/(B8+B4)
    5      NDWI    all          (B3-B8)/(B3+B8)
    6      NDBI    urban only   (B11-B8)/(B11+B8)  — zeros for other types
    7      B11     urban only   SWIR1 — zeros for other types
"""

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import ee
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False


# All 8 band slots — indices are fixed so main.py can rely on position
BAND_NAMES = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI', 'NDBI', 'B11']

# Tile geometry — 256 px @ 10 m Sentinel-2 native = 2.56 km per side.
# This matches india_sampler.py TILE_DEG (0.023° ≈ 2.56 km at the equator),
# so the model sees inference tiles at the same GSD as its training tiles.
IMG_SIZE      = 256
NATIVE_M      = 10
TILE_KM       = (IMG_SIZE * NATIVE_M) / 1000.0        # 2.56 km

# Safety cap.  Bigger AOIs get an error, not silent under-sampling.
MAX_GRID_TILES = 100                                  # ~25.6 km × 25.6 km worst case

# Which analysis types need the SWIR bands (B11, B12)
NEEDS_SWIR = {'urban', 'landuse'}

# Parallel worker count for per-tile sampling.  GEE tolerates ~10 concurrent
# per project comfortably; 4 is well under the soft limit and gives ~4×
# speedup for I/O-bound sampleRectangle calls.
TILE_WORKERS = 4


# ─────────────────────────────────────────────────────────────────────────
# GEE init
# ─────────────────────────────────────────────────────────────────────────
def initialize_gee(project_id: str = 'terrawatch-489906'):
    ee.Initialize(project=project_id)


# ─────────────────────────────────────────────────────────────────────────
# Sentinel-2 composite — trimmed fallback ladder (2 attempts instead of 4)
# ─────────────────────────────────────────────────────────────────────────
def _s2_composite(geometry: ee.Geometry, year: int) -> ee.ImageCollection:
    """Median-composited Sentinel-2 SR image for a single year & bbox."""
    attempts = [
        # Full year, moderate cloud tolerance — covers the vast majority of AOIs
        {'start': f'{year}-01-01',   'end': f'{year}-12-31',   'cloud': 40},
        # Widened 3-year window, lax clouds — last-resort fallback for
        # persistently cloudy zones like Meghalaya during monsoon.
        {'start': f'{year-1}-06-01', 'end': f'{year+1}-06-30', 'cloud': 80},
    ]
    for attempt in attempts:
        candidate = (
            ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(geometry)
            .filterDate(attempt['start'], attempt['end'])
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', attempt['cloud']))
        )
        if candidate.size().getInfo() > 0:
            return candidate.sort('CLOUDY_PIXEL_PERCENTAGE')

    # TOA fallback — only if SR has literally nothing usable
    return (
        ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
        .filterBounds(geometry)
        .filterDate(f'{year}-01-01', f'{year}-12-31')
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80))
        .sort('CLOUDY_PIXEL_PERCENTAGE')
    )


def _build_image(composite: ee.Image, analysis_type: str) -> Tuple[ee.Image, List[str]]:
    """Compute NDVI/NDWI (all types) and NDBI/B11 (urban/landuse) once."""
    ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndwi = composite.normalizedDifference(['B3', 'B8']).rename('NDWI')
    image = composite.select(['B2', 'B3', 'B4', 'B8']).addBands([ndvi, ndwi])

    if analysis_type in NEEDS_SWIR:
        band_names = composite.bandNames().getInfo()
        if 'B11' in band_names:
            ndbi = composite.normalizedDifference(['B11', 'B8']).rename('NDBI')
            b11  = composite.select(['B11'])
            image = image.addBands([ndbi, b11])
            return image, BAND_NAMES              # all 8 bands present
    return image, BAND_NAMES[:6]                  # NDBI + B11 zero-padded on save


def _sample_tile(image: ee.Image, geometry: ee.Geometry,
                 fetch_bands: List[str]) -> np.ndarray:
    """
    Pull a single tile as a (IMG_SIZE, IMG_SIZE, 8) float32 array.
    reproject() forces native 10 m grid so GEE doesn't collapse the sample.
    """
    image = image.reproject(crs='EPSG:3857', scale=NATIVE_M)
    data  = image.sampleRectangle(region=geometry, defaultValue=0).getInfo()

    bands = []
    for band in fetch_bands:
        arr = np.array(data['properties'][band], dtype=np.float32)

        # GEE occasionally returns a slightly different grid — resample to fixed size
        if arr.shape != (IMG_SIZE, IMG_SIZE):
            from PIL import Image as PILImage
            pil = PILImage.fromarray(arr).resize((IMG_SIZE, IMG_SIZE), PILImage.BILINEAR)
            arr = np.array(pil, dtype=np.float32)

        if band in ('B2', 'B3', 'B4', 'B8', 'B11'):
            arr = arr / 10000.0

        bands.append(arr)

    while len(bands) < len(BAND_NAMES):
        bands.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32))

    return np.stack(bands, axis=-1)   # (256, 256, 8)


# ─────────────────────────────────────────────────────────────────────────
# Tiling
# ─────────────────────────────────────────────────────────────────────────
def _region_bbox(region_geojson: dict) -> List[float]:
    """Return [lon_min, lat_min, lon_max, lat_max] from a GeoJSON polygon."""
    coords = region_geojson['coordinates'][0]           # outer ring
    lons   = [c[0] for c in coords]
    lats   = [c[1] for c in coords]
    return [min(lons), min(lats), max(lons), max(lats)]


def compute_grid(bbox: List[float]) -> Tuple[int, int, float, float]:
    """
    Given [lon_min, lat_min, lon_max, lat_max], return
    (n_rows, n_cols, width_km, height_km).  Rows increase southward,
    columns eastward — matches image raster orientation.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    lat_c            = (lat_min + lat_max) / 2.0
    km_per_deg_lat   = 111.32
    km_per_deg_lon   = 111.32 * math.cos(math.radians(lat_c))
    width_km         = (lon_max - lon_min) * km_per_deg_lon
    height_km        = (lat_max - lat_min) * km_per_deg_lat

    n_cols = max(1, math.ceil(width_km  / TILE_KM))
    n_rows = max(1, math.ceil(height_km / TILE_KM))
    return n_rows, n_cols, width_km, height_km


def _tile_bboxes(bbox: List[float], n_rows: int, n_cols: int):
    """Yield (row, col, [lon_min, lat_min, lon_max, lat_max]) for each sub-tile."""
    lon_min, lat_min, lon_max, lat_max = bbox
    lon_step = (lon_max - lon_min) / n_cols
    lat_step = (lat_max - lat_min) / n_rows
    for r in range(n_rows):
        for c in range(n_cols):
            sub = [
                lon_min + c       * lon_step,
                lat_max - (r + 1) * lat_step,       # row 0 = top = north
                lon_min + (c + 1) * lon_step,
                lat_max - r       * lat_step,
            ]
            yield r, c, sub


# ─────────────────────────────────────────────────────────────────────────
# Public entry
# ─────────────────────────────────────────────────────────────────────────
def fetch_year_tiled(region_geojson: dict, year: int, analysis_type: str,
                     outdir: Path) -> Tuple[List[Dict], List[int], List[float]]:
    """
    Fetch one full AOI for one year as an N × M grid of native-resolution
    tiles.  Returns:
        (tile_records, [n_rows, n_cols], aoi_bbox)

    Speed strategy vs the naive per-tile-composite approach:
      1. Build the S2 median composite ONCE for the whole AOI bbox instead
         of re-running the filter+median chain per tile.  This is the
         biggest single win — it collapses N × (filter+size+sort+median)
         calls into 1.
      2. Sample tiles in parallel with a small thread pool.  Each
         sampleRectangle is I/O-bound so threads help; 4 workers stays
         well under GEE's soft concurrency limits.
      3. Trimmed cloud-filter fallback ladder in _s2_composite (see above).
    """
    bbox = _region_bbox(region_geojson)
    n_rows, n_cols, w_km, h_km = compute_grid(bbox)
    total = n_rows * n_cols

    if total > MAX_GRID_TILES:
        raise RuntimeError(
            f'AOI too large: needs {total} tiles ({n_rows}×{n_cols}), '
            f'max allowed is {MAX_GRID_TILES}. '
            f'AOI is roughly {w_km:.1f} × {h_km:.1f} km — please draw a smaller area.'
        )

    print(f'  Year {year}: AOI ≈ {w_km:.1f} × {h_km:.1f} km  →  '
          f'{n_rows}×{n_cols} = {total} tile(s) at {NATIVE_M} m native, '
          f'{TILE_WORKERS}× parallel',
          file=sys.stderr)

    # ── Build the composite ONCE for the whole AOI ───────────────────────
    t0 = time.time()
    aoi_geom = ee.Geometry.Rectangle(bbox)
    composite = _s2_composite(aoi_geom, year).median()
    image, fetch_bands = _build_image(composite, analysis_type)
    print(f'    composite built in {time.time() - t0:.1f}s', file=sys.stderr)

    tile_jobs = list(_tile_bboxes(bbox, n_rows, n_cols))
    records: List[Dict] = []

    def _fetch_one_tile(job):
        row, col, sub_bbox = job
        geom = ee.Geometry.Rectangle(sub_bbox)
        arr  = _sample_tile(image, geom, fetch_bands)
        path = outdir / f'fetch_{year}_{analysis_type}_r{row}c{col}.npy'
        np.save(path, arr)
        return {
            'row':  row,
            'col':  col,
            'path': str(path),
            'bbox': sub_bbox,
        }

    # ── Parallel per-tile sampling ────────────────────────────────────────
    t0 = time.time()
    completed = 0
    errors: List[str] = []

    with ThreadPoolExecutor(max_workers=TILE_WORKERS) as ex:
        futures = {ex.submit(_fetch_one_tile, job): job for job in tile_jobs}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                rec = fut.result()
                records.append(rec)
                completed += 1
                if completed % max(1, total // 10) == 0 or completed == total:
                    elapsed = time.time() - t0
                    eta     = elapsed / completed * (total - completed) if completed else 0
                    print(f'    progress: {completed}/{total} tiles '
                          f'({elapsed:.1f}s, ETA {eta:.0f}s)',
                          file=sys.stderr)
            except Exception as e:
                errors.append(f'r{job[0]}c{job[1]}: {e}')

    if errors:
        raise RuntimeError(
            f'{len(errors)}/{total} sub-tile fetches failed for {year}: '
            f'{errors[:3]}{"..." if len(errors) > 3 else ""}'
        )

    # Sort back into row-major order so mosaicking is deterministic
    records.sort(key=lambda r: (r['row'], r['col']))

    print(f'  Year {year}: {total} tiles fetched in {time.time() - t0:.1f}s',
          file=sys.stderr)
    return records, [n_rows, n_cols], bbox


# ─────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--region',        required=True,  help='GeoJSON polygon string')
    parser.add_argument('--years',         required=True,  help='Comma-separated years, e.g. 2018,2023')
    parser.add_argument('--output',        required=True,  help='Output directory for .npy files')
    parser.add_argument('--project',       default='terrawatch-489906')
    parser.add_argument('--analysis_type', default='vegetation',
                        choices=['vegetation', 'deforestation', 'water', 'urban', 'landuse'],
                        help='Drives which spectral indices are computed')
    args = parser.parse_args()

    if not GEE_AVAILABLE:
        print(json.dumps({'error': 'earthengine-api not installed'}), file=sys.stderr)
        sys.exit(1)

    region        = json.loads(args.region)
    years         = [int(y) for y in args.years.split(',')]
    analysis_type = args.analysis_type
    outdir        = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    initialize_gee(args.project)

    grid, aoi_bbox = None, None
    years_out: Dict[str, List[Dict]] = {}

    for year in years:
        try:
            print(f'Fetching {year} for analysis_type={analysis_type}', file=sys.stderr)
            records, g, bb = fetch_year_tiled(region, year, analysis_type, outdir)
            years_out[str(year)] = records
            grid, aoi_bbox = g, bb
        except Exception as e:
            print(json.dumps({'error': f'Failed to fetch {year}: {e}'}), file=sys.stderr)
            sys.exit(1)

    print(json.dumps({
        'grid':    grid,
        'bbox':    aoi_bbox,
        'tile_km': TILE_KM,
        'years':   years_out,
    }))


if __name__ == '__main__':
    main()
