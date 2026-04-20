"""
TerraWatch — GEE Fetch Script
Called by the Node.js worker to fetch satellite imagery for a given region.

Usage:
    python gee_fetch.py --region '{"type":"Polygon","coordinates":[...]}' \
                        --years 2016,2024 \
                        --output /path/to/results \
                        --analysis_type deforestation

Outputs JSON to stdout:
    {"2016": "/path/to/2016.npy", "2024": "/path/to/2024.npy"}

Band layout in saved .npy (axis=-1):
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
import sys
import numpy as np
from pathlib import Path

try:
    import ee
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False


# All 8 band slots — indices are fixed so main.py can rely on position
BAND_NAMES = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI', 'NDBI', 'B11']
IMG_SIZE   = 256

# Which analysis types need the SWIR bands (B11, B12)
NEEDS_SWIR = {'urban', 'landuse'}


def initialize_gee(project_id: str = 'terrawatch-489906'):
    ee.Initialize(project=project_id)


def fetch_year(region_geojson: dict, year: int, analysis_type: str = 'vegetation') -> np.ndarray:
    geometry   = ee.Geometry(region_geojson)
    needs_swir = analysis_type in NEEDS_SWIR

    # Progressive cloud filter relaxation
    attempts = [
        {'start': f'{year}-06-01', 'end': f'{year}-09-30', 'cloud': 20},
        {'start': f'{year}-01-01', 'end': f'{year}-12-31', 'cloud': 35},
        {'start': f'{year}-01-01', 'end': f'{year}-12-31', 'cloud': 80},
        {'start': f'{year-1}-01-01', 'end': f'{year+1}-12-31', 'cloud': 80},
    ]

    s2 = None
    for attempt in attempts:
        candidate = (
            ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(geometry)
            .filterDate(attempt['start'], attempt['end'])
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', attempt['cloud']))
        )
        count = candidate.size().getInfo()
        print(f'  Year {year}: {count} images with filter {attempt}', file=sys.stderr)
        if count > 0:
            s2 = candidate.sort('CLOUDY_PIXEL_PERCENTAGE')
            break

    if s2 is None or s2.size().getInfo() == 0:
        print(f'  Falling back to S2_HARMONIZED TOA for {year}', file=sys.stderr)
        s2 = (
            ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
            .filterBounds(geometry)
            .filterDate(f'{year}-01-01', f'{year}-12-31')
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80))
            .sort('CLOUDY_PIXEL_PERCENTAGE')
        )

    composite = s2.median()
    band_names = composite.bandNames().getInfo()
    print(f'  Available bands: {band_names}', file=sys.stderr)

    # ── Compute spectral indices ────────────────────────────────────────
    ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndwi = composite.normalizedDifference(['B3', 'B8']).rename('NDWI')

    # Base image — always include visible + NIR + indices
    base_bands = ['B2', 'B3', 'B4', 'B8']
    image = composite.select(base_bands).addBands([ndvi, ndwi])

    # Add NDBI + B11 for urban/land-use analysis (SWIR needed)
    if needs_swir and 'B11' in band_names:
        ndbi  = composite.normalizedDifference(['B11', 'B8']).rename('NDBI')
        b11   = composite.select(['B11'])
        image = image.addBands([ndbi, b11])
        fetch_bands = BAND_NAMES   # all 8
        print(f'  Including SWIR bands for {analysis_type}', file=sys.stderr)
    else:
        fetch_bands = BAND_NAMES[:6]  # only first 6; NDBI+B11 will be zero-filled

    # ── Sample to numpy ─────────────────────────────────────────────────
    data = image.sampleRectangle(
        region=geometry,
        defaultValue=0,
    ).getInfo()

    bands = []
    for band in fetch_bands:
        arr = np.array(data['properties'][band], dtype=np.float32)

        # Resize if not exactly IMG_SIZE x IMG_SIZE
        if arr.shape != (IMG_SIZE, IMG_SIZE):
            from PIL import Image as PILImage
            pil = PILImage.fromarray(arr).resize((IMG_SIZE, IMG_SIZE), PILImage.BILINEAR)
            arr = np.array(pil, dtype=np.float32)

        # Scale reflectance bands to [0, 1]
        if band in ('B2', 'B3', 'B4', 'B8', 'B11'):
            arr = arr / 10000.0

        bands.append(arr)

    # Zero-pad NDBI and B11 slots if SWIR was not fetched
    while len(bands) < len(BAND_NAMES):
        bands.append(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32))

    return np.stack(bands, axis=-1)   # (256, 256, 8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--region',        required=True,  help='GeoJSON polygon string')
    parser.add_argument('--years',         required=True,  help='Comma-separated years, e.g. 2016,2024')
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

    result = {}
    for year in years:
        try:
            print(f'Fetching {year} for analysis_type={analysis_type}', file=sys.stderr)
            arr  = fetch_year(region, year, analysis_type)
            path = outdir / f'fetch_{year}_{analysis_type}.npy'
            np.save(path, arr)
            result[year] = str(path)
            print(f'  Saved {arr.shape} array to {path}', file=sys.stderr)
        except Exception as e:
            print(json.dumps({'error': f'Failed to fetch {year}: {e}'}), file=sys.stderr)
            sys.exit(1)

    print(json.dumps(result))


if __name__ == '__main__':
    main()