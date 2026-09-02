"""
TerraWatch — AI Inference Service (FastAPI)
Wraps Phase 2 (U-Net change detection) and Phase 3 (ConvLSTM prediction)
behind HTTP endpoints.

Run with:
    uvicorn main:app --host 0.0.0.0 --port 8001 --reload

Band layout expected in incoming arrays (axis=-1, 8 channels):
    0: B2    1: B3    2: B4    3: B8
    4: NDVI  5: NDWI  6: NDBI  7: B11
"""

import io
import base64
import numpy as np
import torch
import torch.nn as nn
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Tuple
import segmentation_models_pytorch as smp
from PIL import Image as PILImage
from scipy.ndimage import label as cc_label

# ── Config ───────────────────────────────────────────────────────────────
MODELS_DIR = Path('D:/Projects/TerraWatch/models')
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PATCH_SIZE = 64
STRIDE     = 32

# Band index map — must match gee_fetch.py BAND_NAMES order
BAND_IDX = {
    'B2':   0,
    'B3':   1,
    'B4':   2,
    'B8':   3,
    'NDVI': 4,
    'NDWI': 5,
    'NDBI': 6,
    'B11':  7,
}
N_BANDS = 8

# Bands fed to the new 6-channel India U-Net.  Must match train_india.py
# DEFAULT_CHANNELS = [0, 1, 2, 3, 4, 5]  →  B, G, R, NIR, NDVI, NDWI.
BANDS_INDIA_6 = [
    BAND_IDX['B2'],
    BAND_IDX['B3'],
    BAND_IDX['B4'],
    BAND_IDX['B8'],
    BAND_IDX['NDVI'],
    BAND_IDX['NDWI'],
]

# ── Per-category config ───────────────────────────────────────────────────
# primary_index: which band (index) to extract for prediction and mean reporting
# detect_bands:  which 3 channels to feed the legacy 3-channel fallback U-Net
# heatmap_color: (R, G, B) base color for the change heatmap
# threshold_default: Otsu fallback threshold

CATEGORY_CONFIG = {
    'vegetation': {
        'primary_index':   BAND_IDX['NDVI'],
        'detect_bands':    [BAND_IDX['B4'], BAND_IDX['B3'], BAND_IDX['B2']],   # true color
        'heatmap_color':   (57, 180, 74),     # green
        'threshold':       0.30,
        'label':           'NDVI',
    },
    'deforestation': {
        'primary_index':   BAND_IDX['NDVI'],
        'detect_bands':    [BAND_IDX['B8'], BAND_IDX['B4'], BAND_IDX['B3']],   # NIR false color
        'heatmap_color':   (200, 100, 30),    # amber/brown
        'threshold':       0.28,
        'label':           'NDVI (canopy)',
    },
    'water': {
        'primary_index':   BAND_IDX['NDWI'],
        'detect_bands':    [BAND_IDX['B3'], BAND_IDX['B8'], BAND_IDX['B4']],   # water-sensitive
        'heatmap_color':   (30, 120, 220),    # blue
        'threshold':       0.25,
        'label':           'NDWI',
    },
    'urban': {
        'primary_index':   BAND_IDX['NDBI'],
        'detect_bands':    [BAND_IDX['B11'], BAND_IDX['B8'], BAND_IDX['B4']], # SWIR false color
        'heatmap_color':   (160, 60, 220),    # purple
        'threshold':       0.28,
        'label':           'NDBI',
    },
    'landuse': {
        'primary_index':   BAND_IDX['NDVI'],
        'detect_bands':    [BAND_IDX['B8'], BAND_IDX['B3'], BAND_IDX['B2']],   # NIR color
        'heatmap_color':   (80, 160, 80),     # muted green
        'threshold':       0.30,
        'label':           'NDVI',
    },
}

print(f'🤖 TerraWatch AI Service — device: {DEVICE}')


# ── App ───────────────────────────────────────────────────────────────────
# Primary detection model: 6-channel India U-Net trained on Sentinel-2 +
# Hansen forest-loss labels (train_india.py).  Handles deforestation and
# general vegetation change.
unet_india_model    = None   # 6-channel: B, G, R, NIR, NDVI, NDWI
unet_fallback_model = None   # 3-channel LEVIR-CD, used for urban/water/landuse
convlstm_model      = None

# Analysis types routed to the India 6-channel model
DEFOREST_TYPES = {'deforestation', 'vegetation'}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup (replaces deprecated @app.on_event)."""
    global unet_india_model, unet_fallback_model, convlstm_model

    # 1. Load the 6-channel India deforestation/vegetation model
    #    Trained by train_india.py with `--encoder resnet34`.
    india_path = MODELS_DIR / 'unet_india_deforestation.pth'
    if india_path.exists():
        unet_india_model = SiameseUNet(
            in_channels=len(BANDS_INDIA_6),
            encoder_name='resnet34',
        ).to(DEVICE)
        unet_india_model.load_state_dict(
            torch.load(india_path, map_location=DEVICE, weights_only=True)
        )
        unet_india_model.eval()
        print(f'✅ India U-Net (6-ch, resnet34) loaded from {india_path}')
    else:
        print(f'⚠️  India U-Net not found at {india_path}')

    # 2. Load original LEVIR-CD model (3-channel, resnet18) as fallback for
    #    urban / water / landuse and if the India model is missing.
    fallback_path = MODELS_DIR / 'unet_change_detection.pth'
    if fallback_path.exists():
        unet_fallback_model = SiameseUNet(
            in_channels=3,
            encoder_name='resnet18',
        ).to(DEVICE)
        unet_fallback_model.load_state_dict(
            torch.load(fallback_path, map_location=DEVICE, weights_only=True)
        )
        unet_fallback_model.eval()
        print(f'✅ Fallback U-Net (3-ch, resnet18) loaded from {fallback_path}')
    else:
        print(f'⚠️  Fallback U-Net not found at {fallback_path}')

    # 4. ConvLSTM predictor (shared by all pipelines)
    convlstm_path = MODELS_DIR / 'convlstm_predictor.pth'
    if convlstm_path.exists():
        convlstm_model = ConvLSTMPredictor().to(DEVICE)
        convlstm_model.load_state_dict(
            torch.load(convlstm_path, map_location=DEVICE, weights_only=True)
        )
        convlstm_model.eval()
        print(f'✅ ConvLSTM loaded from {convlstm_path}')
    else:
        print(f'⚠️  ConvLSTM weights not found at {convlstm_path}')

    yield  # app runs here


app = FastAPI(title='TerraWatch AI Service', version='2.0.0', lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


# ── Model definitions ─────────────────────────────────────────────────────

class SiameseUNet(nn.Module):
    """
    Phase 2: Change detection between two satellite images.

    Two variants are used at runtime:
      6 channels, resnet34 encoder → new India model (B, G, R, NIR, NDVI, NDWI)
      3 channels, resnet18 encoder → legacy LEVIR-CD fallback (RGB / NIR)
    Architecture must match the checkpoint that will be loaded on top.
    """
    def __init__(self, in_channels: int = 6, encoder_name: str = 'resnet34'):
        super().__init__()
        base = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=in_channels,
            classes=1,
            activation=None,
        )
        self.in_channels  = in_channels
        self.encoder_name = encoder_name
        self.enc = base.encoder
        self.dec = base.decoder
        self.seg = base.segmentation_head

    def forward(self, a, b):
        fa, fb     = self.enc(a), self.enc(b)
        diff_feats = [torch.abs(x - y) for x, y in zip(fa, fb)]
        return self.seg(self.dec(diff_feats))


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        pad = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size, padding=pad
        )

    def forward(self, x, h, c):
        gates      = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = gates.chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

    def init_hidden(self, batch, H, W):
        z = lambda: torch.zeros(batch, self.hidden_channels, H, W, device=DEVICE)
        return z(), z()


class ConvLSTMPredictor(nn.Module):
    """Phase 3: Predict future satellite frame from a temporal sequence."""
    def __init__(self, in_channels=1, hidden=32, layers=2):
        super().__init__()
        # NOTE: "layers" name must match saved checkpoint keys — do not rename
        self.layers = nn.ModuleList([
            ConvLSTMCell(in_channels if i == 0 else hidden, hidden)
            for i in range(layers)
        ])
        self.head = nn.Sequential(
            nn.Conv2d(hidden, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        states = [layer.init_hidden(B, H, W) for layer in self.layers]
        for t in range(T):
            inp = x[:, t]
            for i, layer in enumerate(self.layers):
                h, c      = states[i]
                h, c      = layer(inp, h, c)
                states[i] = (h, c)
                inp        = h
        return self.head(states[-1][0])


# ── Helpers ───────────────────────────────────────────────────────────────

def decode_array(b64: str) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(b64)))


def encode_array(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr)
    return base64.b64encode(buf.getvalue()).decode()


def ensure_array(arr: np.ndarray) -> np.ndarray:
    """
    Normalize incoming array to (H, W, N_BANDS) float32.
    Handles structured arrays from old GEE fetch and plain ndarrays.
    """
    LEGACY_BANDS = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI']

    if arr.dtype.names:
        # Structured array — unpack named fields
        channels = []
        for name in LEGACY_BANDS:
            channels.append(arr[name].astype(np.float32))
        # Pad to N_BANDS with zeros if old 6-band format
        while len(channels) < N_BANDS:
            channels.append(np.zeros(channels[0].shape, dtype=np.float32))
        return np.stack(channels, axis=-1)

    arr = arr.astype(np.float32)

    if arr.ndim == 2:
        # Single band — replicate across all slots
        return np.stack([arr] * N_BANDS, axis=-1)

    if arr.ndim == 3:
        C = arr.shape[2]
        if C == N_BANDS:
            return arr
        if C < N_BANDS:
            # Pad missing bands with zeros (e.g. old 6-band arrays)
            pad = np.zeros((*arr.shape[:2], N_BANDS - C), dtype=np.float32)
            return np.concatenate([arr, pad], axis=-1)
        # More channels than expected — truncate
        return arr[:, :, :N_BANDS]

    raise ValueError(f'Unexpected array shape: {arr.shape}')


def extract_index(arr: np.ndarray, band_idx: int) -> np.ndarray:
    """Extract a single band from (H, W, N_BANDS) array and return (H, W)."""
    arr = ensure_array(arr)
    return arr[:, :, band_idx]


def preprocess_for_unet(arr: np.ndarray, band_indices: List[int]) -> torch.Tensor:
    """
    Pick N bands from (H, W, N_BANDS), apply per-channel 2/98 percentile
    stretch to [0, 1], and return a (1, N, H, W) float tensor on DEVICE.

    Stretch matches train_india.py IndiaDataset._stretch so inference sees
    the same statistics as training.  N is len(band_indices):
        6 →  new India model (indices [0,1,2,3,4,5] = B,G,R,NIR,NDVI,NDWI)
        3 →  legacy fallback (category-specific RGB / NIR triplet)
    """
    arr   = ensure_array(arr)
    stack = np.stack([arr[:, :, i] for i in band_indices], axis=-1).copy()  # (H, W, N)

    for i in range(stack.shape[-1]):
        ch    = stack[:, :, i]
        valid = ch[np.isfinite(ch)]
        if len(valid) == 0:
            continue
        p2, p98 = np.percentile(valid, (2, 98))
        if p98 <= p2:
            continue
        stack[:, :, i] = np.clip((ch - p2) / (p98 - p2 + 1e-8), 0, 1)

    stack = np.nan_to_num(stack, nan=0.0)
    return torch.from_numpy(stack).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)


def predict_full_frame_batched(
    model, frames: List[np.ndarray], batch_size: int = 64
) -> np.ndarray:
    """Patch-based sliding-window prediction with overlap averaging."""
    H, W = frames[0].shape
    patches, coords = [], []

    for y in range(0, H - PATCH_SIZE + 1, STRIDE):
        for x in range(0, W - PATCH_SIZE + 1, STRIDE):
            patches.append(np.stack([f[y:y+PATCH_SIZE, x:x+PATCH_SIZE] for f in frames]).astype(np.float32))
            coords.append((y, x))

    pred_map = np.zeros((H, W), dtype=np.float32)
    count    = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch = torch.from_numpy(np.stack(patches[i:i+batch_size])).unsqueeze(2).to(DEVICE)
            preds = model(batch).squeeze(1).cpu().numpy()
            for j, (y, x) in enumerate(coords[i:i+batch_size]):
                pred_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += preds[j]
                count   [y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1

    torch.cuda.empty_cache()
    return pred_map / np.maximum(count, 1)


def adaptive_threshold(prob: np.ndarray, default: float = 0.3) -> float:
    """Otsu's method on a [0,1] probability map; fallback to default."""
    try:
        hist, _ = np.histogram(prob.ravel(), bins=256, range=(0, 1))
        total      = prob.size
        sum_total  = np.dot(np.arange(256), hist)
        w0, s0, best_var, best_t = 0, 0, 0, default
        for t in range(256):
            w0 += hist[t]
            if w0 == 0: continue
            w1 = total - w0
            if w1 == 0: break
            s0  += t * hist[t]
            m0   = s0 / w0
            m1   = (sum_total - s0) / w1
            var  = w0 * w1 * (m0 - m1) ** 2
            if var > best_var:
                best_var = var
                best_t   = t / 255.0
        return best_t if 0.05 <= best_t <= 0.90 else default
    except Exception:
        return default


def make_heatmap_png(prob: np.ndarray, color_rgb: tuple) -> str:
    """
    Render a probability map as a colored semi-transparent PNG.
    color_rgb: (R, G, B) base color for high-probability pixels.
    """
    h, w = prob.shape
    r, g, b = color_rgb
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(prob * r * 2,    0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(prob * g * 2,    0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(prob * b * 2,    0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(prob * 220,      0, 220).astype(np.uint8)

    buf = io.BytesIO()
    PILImage.fromarray(rgba, 'RGBA').save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


# ── Schemas ───────────────────────────────────────────────────────────────

class DetectRequest(BaseModel):
    array_a:       str
    array_b:       str
    year_a:        int
    year_b:        int
    analysis_type: str = 'vegetation'

class DetectResponse(BaseModel):
    change_mask:    str
    change_prob:    str
    changed_pct:    float
    mean_prob:      float
    change_heatmap: str
    primary_index:  float   # mean value of the relevant index (NDVI / NDWI / NDBI)
    index_label:    str     # human label e.g. "NDWI"
    year_a:         int
    year_b:         int

class PredictRequest(BaseModel):
    frames:        List[str]
    years:         List[int]
    analysis_type: str = 'vegetation'

class PredictResponse(BaseModel):
    predicted_frame: str
    mean_index:      float   # mean of primary index in predicted frame
    trend:           str
    predicted_year:  int
    index_label:     str


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get('/health')
def health():
    return {
        'status':        'ok',
        'device':        str(DEVICE),
        'unet_india':    unet_india_model is not None,
        'unet_fallback': unet_fallback_model is not None,
        'convlstm':      convlstm_model is not None,
    }


@app.post('/detect', response_model=DetectResponse)
def detect_change(req: DetectRequest):
    # Route:
    #   deforestation / vegetation → 6-channel India model (preferred)
    #   everything else            → 3-channel LEVIR-CD fallback
    #   India model is also fallback-fallback for its own categories.
    cfg = CATEGORY_CONFIG.get(req.analysis_type, CATEGORY_CONFIG['vegetation'])

    if req.analysis_type in DEFOREST_TYPES and unet_india_model is not None:
        model       = unet_india_model
        model_name  = 'india_6ch'
        band_idxs   = BANDS_INDIA_6
    elif unet_fallback_model is not None:
        model       = unet_fallback_model
        model_name  = 'fallback_3ch'
        band_idxs   = cfg['detect_bands']
    elif unet_india_model is not None:
        # Last resort for non-veg categories when only the India model exists.
        model       = unet_india_model
        model_name  = 'india_6ch(forced)'
        band_idxs   = BANDS_INDIA_6
    else:
        raise HTTPException(503, 'No U-Net model available')

    print(f'  /detect  analysis_type={req.analysis_type}  model={model_name}  bands={band_idxs}')

    arr_a = ensure_array(decode_array(req.array_a))
    arr_b = ensure_array(decode_array(req.array_b))

    tensor_a = preprocess_for_unet(arr_a, band_idxs)
    tensor_b = preprocess_for_unet(arr_b, band_idxs)

    with torch.no_grad():
        logits = model(tensor_a, tensor_b)
        prob   = torch.sigmoid(logits).squeeze().cpu().numpy()

    torch.cuda.empty_cache()

    threshold   = adaptive_threshold(prob, default=cfg['threshold'])
    change_mask = (prob > threshold).astype(np.uint8)
    changed_pct = float(change_mask.mean() * 100)
    mean_prob   = float(prob.mean())

    # Compute mean of the primary index over the changed region for reporting
    idx_map_b      = extract_index(arr_b, cfg['primary_index'])
    primary_index  = float(idx_map_b[change_mask == 1].mean()) if change_mask.any() else float(idx_map_b.mean())

    print(f'  threshold={threshold:.3f}  changed={changed_pct:.1f}%  {cfg["label"]}={primary_index:.4f}')

    return DetectResponse(
        change_mask    = encode_array(change_mask),
        change_prob    = encode_array(prob),
        changed_pct    = changed_pct,
        mean_prob      = mean_prob,
        change_heatmap = make_heatmap_png(prob, cfg['heatmap_color']),
        primary_index  = primary_index,
        index_label    = cfg['label'],
        year_a         = req.year_a,
        year_b         = req.year_b,
    )


@app.post('/predict', response_model=PredictResponse)
def predict_future(req: PredictRequest):
    if convlstm_model is None:
        raise HTTPException(503, 'ConvLSTM model not loaded')
    if len(req.frames) < 3:
        raise HTTPException(400, 'Need at least 3 frames to predict')

    cfg = CATEGORY_CONFIG.get(req.analysis_type, CATEGORY_CONFIG['vegetation'])
    band_idx = cfg['primary_index']
    print(f'  /predict analysis_type={req.analysis_type}  band_idx={band_idx} ({cfg["label"]})')

    # Extract the primary index channel from each frame
    frames = []
    for raw in req.frames[-3:]:
        arr   = ensure_array(decode_array(raw))
        index = extract_index(arr, band_idx)               # (H, W)
        index = (np.clip(index, -1, 1) + 1) / 2           # normalize to [0, 1]
        frames.append(index.astype(np.float32))

    predicted = predict_full_frame_batched(convlstm_model, frames)

    # Convert back to [-1, 1] domain for meaningful mean reporting
    pred_native = predicted * 2 - 1
    last_native = frames[-1]  * 2 - 1
    mean_index  = float(pred_native.mean())
    delta       = mean_index - float(last_native.mean())

    trend = 'increasing' if delta > 0.02 else 'decreasing' if delta < -0.02 else 'stable'
    predicted_year = (max(req.years) + 2) if req.years else 0

    print(f'  mean_{cfg["label"]}={mean_index:.4f}  delta={delta:.4f}  trend={trend}')

    return PredictResponse(
        predicted_frame = encode_array(predicted),
        mean_index      = mean_index,
        trend           = trend,
        predicted_year  = predicted_year,
        index_label     = cfg['label'],
    )


# ═════════════════════════════════════════════════════════════════════════
# Tiled detection pipeline
#
# Fixes the "big AOI → blurred hotspot" problem: any AOI, no matter how
# large, is split by gee_fetch.py into a grid of native-resolution 256×256
# tiles.  Each tile is inferred independently with its own per-tile Otsu
# threshold, then stitched into a mosaic.  A connected-component pass on
# the binary mosaic identifies the single largest cleared cluster (the
# "hotspot") and reports its true area in hectares plus a geo-location —
# so a 3-hectare clear-cut inside a 100 km² AOI is no longer hidden by
# global averaging.
# ═════════════════════════════════════════════════════════════════════════

TILE_SIZE_PX      = 256
NATIVE_M_PER_PX   = 10                              # matches gee_fetch.py
HECTARE_PER_PX    = (NATIVE_M_PER_PX * NATIVE_M_PER_PX) / 10_000.0   # 100 m² / 10 000
MAX_HOTSPOTS_KEEP = 5


class TileInput(BaseModel):
    row:  int
    col:  int
    path_a: str
    path_b: str
    bbox:   List[float]                             # [lon_min, lat_min, lon_max, lat_max]


class HotspotInfo(BaseModel):
    area_hectares:   float
    area_pixels:     int
    changed_pct:     float                          # density inside the hotspot's bbox
    center_lat:      float
    center_lon:      float
    bbox:            List[float]                    # [lon_min, lat_min, lon_max, lat_max]


class DetectTiledRequest(BaseModel):
    tiles:         List[TileInput]
    grid:          List[int]                        # [n_rows, n_cols]
    bbox:          List[float]                      # AOI bbox [lon_min, lat_min, lon_max, lat_max]
    year_a:        int
    year_b:        int
    analysis_type: str = 'deforestation'


class DetectTiledResponse(BaseModel):
    # ── Fields kept identical to DetectResponse so the worker + frontend
    #    can consume both endpoints interchangeably.
    change_mask:    str
    change_prob:    str
    changed_pct:    float
    mean_prob:      float
    change_heatmap: str
    primary_index:  float
    index_label:    str
    year_a:         int
    year_b:         int
    # ── New fields
    tile_grid:      List[int]
    hotspot:        Optional[HotspotInfo] = None
    hotspots:       List[HotspotInfo]     = []


# ── Shared model routing ──────────────────────────────────────────────────
def _route_model(analysis_type: str):
    """
    Return (model, model_name, band_idxs, cfg) for the given analysis type.
    Extracted from /detect so /detect_tiled can reuse it verbatim.
    """
    cfg = CATEGORY_CONFIG.get(analysis_type, CATEGORY_CONFIG['vegetation'])

    if analysis_type in DEFOREST_TYPES and unet_india_model is not None:
        return unet_india_model,    'india_6ch',      BANDS_INDIA_6,     cfg
    if unet_fallback_model is not None:
        return unet_fallback_model, 'fallback_3ch',   cfg['detect_bands'], cfg
    if unet_india_model is not None:
        return unet_india_model,    'india_6ch(forced)', BANDS_INDIA_6,  cfg
    raise HTTPException(503, 'No U-Net model available')


# ── Per-tile inference ────────────────────────────────────────────────────
def _detect_one_tile(model, band_idxs: List[int], threshold_default: float,
                     arr_a: np.ndarray, arr_b: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Run the Siamese U-Net on one tile and return (prob, mask, threshold_used).
    Each tile gets its own Otsu split — this is what stops a single large
    homogeneous background from swallowing a small severe hotspot.
    """
    tensor_a = preprocess_for_unet(arr_a, band_idxs)
    tensor_b = preprocess_for_unet(arr_b, band_idxs)

    with torch.no_grad():
        logits = model(tensor_a, tensor_b)
        prob   = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)

    thr  = adaptive_threshold(prob, default=threshold_default)
    mask = (prob > thr).astype(np.uint8)
    return prob, mask, thr


# ── Mosaic stitching + hotspot ────────────────────────────────────────────
def _stitch_mosaic(tile_records: List[dict], n_rows: int, n_cols: int
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Build (H, W) mosaic arrays for probability and binary mask."""
    H = n_rows * TILE_SIZE_PX
    W = n_cols * TILE_SIZE_PX
    prob_mosaic = np.zeros((H, W), dtype=np.float32)
    mask_mosaic = np.zeros((H, W), dtype=np.uint8)

    for rec in tile_records:
        r, c = rec['row'], rec['col']
        y0   = r * TILE_SIZE_PX
        x0   = c * TILE_SIZE_PX
        prob_mosaic[y0:y0+TILE_SIZE_PX, x0:x0+TILE_SIZE_PX] = rec['prob']
        mask_mosaic[y0:y0+TILE_SIZE_PX, x0:x0+TILE_SIZE_PX] = rec['mask']

    return prob_mosaic, mask_mosaic


def _pixel_to_lonlat(x: float, y: float, W: int, H: int,
                     aoi_bbox: List[float]) -> Tuple[float, float]:
    """
    Convert mosaic pixel (x, y) → (lon, lat).
    x = 0 is the west edge, y = 0 is the north edge.
    """
    lon_min, lat_min, lon_max, lat_max = aoi_bbox
    frac_x = x / max(W, 1)
    frac_y = y / max(H, 1)
    lon    = lon_min + frac_x * (lon_max - lon_min)
    lat    = lat_max - frac_y * (lat_max - lat_min)
    return lon, lat


def _find_hotspots(mask: np.ndarray, prob: np.ndarray, aoi_bbox: List[float],
                   min_area_px: int = 25, top_k: int = MAX_HOTSPOTS_KEEP
                   ) -> List[HotspotInfo]:
    """
    Connected-component analysis on the binary change mask.  Returns
    hotspots sorted by pixel area descending.  min_area_px filters out
    salt-and-pepper noise (25 px @ 10 m ≈ 0.25 ha).
    """
    if mask.sum() == 0:
        return []

    # 8-connectivity (diagonals count) — matches how humans see a "patch"
    structure = np.ones((3, 3), dtype=np.uint8)
    labeled, n_components = cc_label(mask, structure=structure)
    if n_components == 0:
        return []

    H, W = mask.shape
    components = []
    for i in range(1, n_components + 1):
        component_mask = labeled == i
        area_px = int(component_mask.sum())
        if area_px < min_area_px:
            continue

        ys, xs = np.where(component_mask)
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())

        # Weighted centroid (heavier where prob is higher — more confident)
        weights = prob[component_mask]
        w_sum   = float(weights.sum()) or 1.0
        cy      = float((ys * weights).sum() / w_sum)
        cx      = float((xs * weights).sum() / w_sum)

        cx_lon, cy_lat = _pixel_to_lonlat(cx, cy, W, H, aoi_bbox)
        lon_w, lat_n   = _pixel_to_lonlat(x_min,     y_min,     W, H, aoi_bbox)
        lon_e, lat_s   = _pixel_to_lonlat(x_max + 1, y_max + 1, W, H, aoi_bbox)

        bbox_px_area = (y_max - y_min + 1) * (x_max - x_min + 1)
        density_pct  = float(area_px) / max(1, bbox_px_area) * 100.0

        components.append(HotspotInfo(
            area_hectares = round(area_px * HECTARE_PER_PX, 3),
            area_pixels   = area_px,
            changed_pct   = round(density_pct, 2),
            center_lat    = round(cy_lat, 6),
            center_lon    = round(cx_lon, 6),
            bbox          = [lon_w, lat_s, lon_e, lat_n],
        ))

    components.sort(key=lambda h: h.area_pixels, reverse=True)
    return components[:top_k]


# ── /detect_tiled endpoint ────────────────────────────────────────────────
@app.post('/detect_tiled', response_model=DetectTiledResponse)
def detect_change_tiled(req: DetectTiledRequest):
    if not req.tiles:
        raise HTTPException(400, 'No tiles supplied')

    n_rows, n_cols = req.grid[0], req.grid[1]
    model, model_name, band_idxs, cfg = _route_model(req.analysis_type)

    print(f'  /detect_tiled  analysis_type={req.analysis_type}  model={model_name}  '
          f'grid={n_rows}×{n_cols}  tiles={len(req.tiles)}  bands={band_idxs}')

    tile_records = []
    primary_idx_values = []   # aggregate primary-index reading over all changed pixels

    for tile in req.tiles:
        try:
            arr_a = ensure_array(np.load(tile.path_a))
            arr_b = ensure_array(np.load(tile.path_b))
        except Exception as e:
            raise HTTPException(400, f'Could not read tile r{tile.row}c{tile.col}: {e}')

        prob, mask, thr = _detect_one_tile(model, band_idxs, cfg['threshold'], arr_a, arr_b)

        # Primary index (NDVI for deforestation) sampled from the "after" tile,
        # confined to changed pixels — this preserves the semantic in the API.
        idx_b = extract_index(arr_b, cfg['primary_index'])
        if mask.any():
            primary_idx_values.append(idx_b[mask == 1])

        tile_records.append({
            'row':  tile.row,
            'col':  tile.col,
            'prob': prob,
            'mask': mask,
            'thr':  thr,
        })

    torch.cuda.empty_cache()

    # ── Stitch ────────────────────────────────────────────────────────────
    prob_mosaic, mask_mosaic = _stitch_mosaic(tile_records, n_rows, n_cols)

    changed_pct = float(mask_mosaic.mean() * 100)
    mean_prob   = float(prob_mosaic.mean())

    if primary_idx_values:
        joined = np.concatenate(primary_idx_values)
        primary_index = float(joined.mean())
    else:
        # No change anywhere — fall back to the whole-mosaic mean of the index
        # of the last tile we saw (representative enough for a "no change" result).
        idx_b_last = extract_index(ensure_array(np.load(req.tiles[-1].path_b)),
                                    cfg['primary_index'])
        primary_index = float(idx_b_last.mean())

    # ── Hotspot ───────────────────────────────────────────────────────────
    hotspots = _find_hotspots(mask_mosaic, prob_mosaic, req.bbox)

    # ── Heatmap PNG ───────────────────────────────────────────────────────
    heatmap_png = make_heatmap_png(prob_mosaic, cfg['heatmap_color'])

    thrs = [round(t['thr'], 3) for t in tile_records]
    print(f'  per-tile thresholds: {thrs}')
    print(f'  changed={changed_pct:.2f}%  {cfg["label"]}={primary_index:.4f}  '
          f'hotspots={len(hotspots)}')
    if hotspots:
        top = hotspots[0]
        print(f'  top hotspot: {top.area_hectares} ha @ '
              f'({top.center_lat:.4f}, {top.center_lon:.4f})')

    return DetectTiledResponse(
        change_mask    = encode_array(mask_mosaic),
        change_prob    = encode_array(prob_mosaic),
        changed_pct    = changed_pct,
        mean_prob      = mean_prob,
        change_heatmap = heatmap_png,
        primary_index  = primary_index,
        index_label    = cfg['label'],
        year_a         = req.year_a,
        year_b         = req.year_b,
        tile_grid      = [n_rows, n_cols],
        hotspot        = hotspots[0] if hotspots else None,
        hotspots       = hotspots,
    )
