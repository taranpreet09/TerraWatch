"""
TerraWatch — GEE Fetch Script
Called by the Node.js worker to fetch satellite imagery for a given region.

Usage:
    python gee_fetch.py --region '{"type":"Polygon","coordinates":[...]}' \
                        --years 2016,2024 \
                        --output /path/to/results

Outputs JSON to stdout:
    {"2016": "/path/to/2016.npy", "2024": "/path/to/2024.npy"}
"""

import argparse
import json
import sys
import numpy as np
from pathlib import Path

# Only import GEE if actually running
try:
    import ee
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False


BAND_NAMES = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI']
IMG_SIZE   = 256


def initialize_gee(project_id='terrawatch-489906'):
    ee.Initialize(project=project_id)


def fetch_year(region_geojson: dict, year: int) -> np.ndarray:
    geometry = ee.Geometry(region_geojson)

    # Try progressively relaxed filters until we get images
    attempts = [
        {'start': f'{year}-06-01', 'end': f'{year}-09-30', 'cloud': 20},
        {'start': f'{year}-01-01', 'end': f'{year}-12-31', 'cloud': 35},
        {'start': f'{year}-01-01', 'end': f'{year}-12-31', 'cloud': 80},
        # Try adjacent year if nothing found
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
        print(f'  Year {year}: {count} images found with filter {attempt}', file=sys.stderr)
        if count > 0:
            s2 = candidate.sort('CLOUDY_PIXEL_PERCENTAGE')
            break

    # Last resort — try Sentinel-2 TOA instead of SR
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

    # Verify bands exist before selecting
    band_names = composite.bandNames().getInfo()
    print(f'  Available bands: {band_names}', file=sys.stderr)

    # Add spectral indices
    ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndwi = composite.normalizedDifference(['B3', 'B8']).rename('NDWI')
    image = composite.select(['B2', 'B3', 'B4', 'B8']).addBands([ndvi, ndwi])

    # Export to numpy
    data = image.sampleRectangle(
        region=geometry,
        defaultValue=0,
    ).getInfo()

    bands = []
    for band in BAND_NAMES:
        arr = np.array(data['properties'][band], dtype=np.float32)
        if arr.shape != (IMG_SIZE, IMG_SIZE):
            from PIL import Image as PILImage
            pil = PILImage.fromarray(arr).resize((IMG_SIZE, IMG_SIZE))
            arr = np.array(pil, dtype=np.float32)
        if band in ['B2', 'B3', 'B4', 'B8']:
            arr = arr / 10000.0
        bands.append(arr)

    return np.stack(bands, axis=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--region',  required=True, help='GeoJSON polygon string')
    parser.add_argument('--years',   required=True, help='Comma-separated years e.g. 2016,2024')
    parser.add_argument('--output',  required=True, help='Output directory')
    parser.add_argument('--project', default='terrawatch-489906')
    args = parser.parse_args()

    if not GEE_AVAILABLE:
        print(json.dumps({'error': 'earthengine-api not installed'}), file=sys.stderr)
        sys.exit(1)

    region = json.loads(args.region)
    years  = [int(y) for y in args.years.split(',')]
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    initialize_gee(args.project)

    result = {}
    for year in years:
        try:
            arr  = fetch_year(region, year)
            path = outdir / f'fetch_{year}.npy'
            np.save(path, arr)
            result[year] = str(path)
        except Exception as e:
            print(json.dumps({'error': f'Failed to fetch {year}: {e}'}), file=sys.stderr)
            sys.exit(1)

    # Print result JSON to stdout — Node.js reads this
    print(json.dumps(result))


if __name__ == '__main__':
    main()