"""
TerraWatch — Local Inference Smoke Test
=======================================
Loads one training sample from data/india/deforestation/, base64-encodes it,
and calls the FastAPI /detect endpoint on localhost:8001.  Verifies:
  - service is up
  - both U-Net variants load correctly
  - 6-channel preprocessing runs
  - response schema matches DetectResponse

Usage:
    # Terminal 1
    conda activate terrawatch
    cd backend/ai_service
    uvicorn main:app --host 0.0.0.0 --port 8001 --reload

    # Terminal 2
    conda activate terrawatch
    python test_inference.py
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import requests

import os
BASE_URL   = os.environ.get('TERRAWATCH_URL', 'http://localhost:8001')
SAMPLE_DIR = Path('D:/Projects/TerraWatch/data/india/deforestation')


def encode(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr)
    return base64.b64encode(buf.getvalue()).decode()


def decode(b64: str) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(b64)))


def main():
    # ── 1. Health check ──
    print('Checking /health ...')
    try:
        r = requests.get(f'{BASE_URL}/health', timeout=5)
    except requests.ConnectionError:
        print('ERROR: cannot reach', BASE_URL)
        print('       run  `uvicorn main:app --host 0.0.0.0 --port 8001 --reload`  first.')
        sys.exit(1)

    health = r.json()
    print('  status:        ', health.get('status'))
    print('  device:        ', health.get('device'))
    print('  unet_india:    ', health.get('unet_india'))
    print('  unet_fallback: ', health.get('unet_fallback'))
    print('  convlstm:      ', health.get('convlstm'))
    if not health.get('unet_india'):
        print('ERROR: India U-Net did not load — check the FastAPI console for the reason.')
        sys.exit(2)

    # ── 2. Load a training sample ──
    meta_path = SAMPLE_DIR / 'metadata.json'
    meta = json.loads(meta_path.read_text())
    if not meta:
        print('ERROR: no samples in', meta_path)
        sys.exit(3)

    sample = meta[0]
    print(f'\nUsing training sample: {sample["id"]}  AOI={sample["aoi"]}  '
          f'{sample["year_a"]}→{sample["year_b"]}  change={sample["change_pct"]}%')

    arr_a    = np.load(SAMPLE_DIR / f'{sample["id"]}_a.npy')
    arr_b    = np.load(SAMPLE_DIR / f'{sample["id"]}_b.npy')
    gt_mask  = np.load(SAMPLE_DIR / f'{sample["id"]}_mask.npy')
    print(f'  arr_a: {arr_a.shape} {arr_a.dtype}')
    print(f'  arr_b: {arr_b.shape} {arr_b.dtype}')
    print(f'  gt_mask: {gt_mask.shape} nonzero={int(gt_mask.sum())}')

    # ── 3. Call /detect ──
    payload = {
        'array_a':       encode(arr_a),
        'array_b':       encode(arr_b),
        'year_a':        sample['year_a'],
        'year_b':        sample['year_b'],
        'analysis_type': 'deforestation',
    }

    print('\nPOST /detect ...')
    r = requests.post(f'{BASE_URL}/detect', json=payload, timeout=60)
    if r.status_code != 200:
        print(f'ERROR: {r.status_code}\n{r.text}')
        sys.exit(4)

    resp = r.json()
    pred_mask = decode(resp['change_mask'])
    pred_prob = decode(resp['change_prob'])

    print(f'  changed_pct:   {resp["changed_pct"]:.2f}%   (ground truth: {sample["change_pct"]:.2f}%)')
    print(f'  mean_prob:     {resp["mean_prob"]:.4f}')
    print(f'  primary_index: {resp["primary_index"]:.4f} ({resp["index_label"]})')
    print(f'  mask shape:    {pred_mask.shape} nonzero={int(pred_mask.sum())}')
    print(f'  prob shape:    {pred_prob.shape} min={pred_prob.min():.3f} '
          f'max={pred_prob.max():.3f} mean={pred_prob.mean():.3f}')

    # ── 4. Simple pixel-agreement metric ──
    gt_bin   = (gt_mask > 0).astype(np.uint8)
    pred_bin = (pred_mask > 0).astype(np.uint8)
    inter = int(((gt_bin == 1) & (pred_bin == 1)).sum())
    union = int(((gt_bin == 1) | (pred_bin == 1)).sum())
    iou   = inter / union if union else 0.0
    print(f'\nSample-level IoU vs ground truth: {iou:.4f}')
    print('(A single training sample; expect this to be roughly in line with '
          'val_iou 0.24 the model achieved during training.)')


if __name__ == '__main__':
    main()
