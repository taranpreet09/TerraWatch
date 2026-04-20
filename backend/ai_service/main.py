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
from typing import List, Optional
import segmentation_models_pytorch as smp
from PIL import Image as PILImage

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

# ── Per-category config ───────────────────────────────────────────────────
# primary_index: which band (index) to extract for prediction and mean reporting
# detect_bands:  which 3 channels to feed the U-Net (RGB-like triplet)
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
unet_model     = None
convlstm_model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup (replaces deprecated @app.on_event)."""
    global unet_model, convlstm_model

    unet_path = MODELS_DIR / 'unet_change_detection.pth'
    if unet_path.exists():
        unet_model = SiameseUNet().to(DEVICE)
        unet_model.load_state_dict(
            torch.load(unet_path, map_location=DEVICE, weights_only=True)
        )
        unet_model.eval()
        print(f'✅ U-Net loaded from {unet_path}')
    else:
        print(f'⚠️  U-Net weights not found at {unet_path}')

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
    """Phase 2: Change detection between two satellite images."""
    def __init__(self):
        super().__init__()
        base = smp.Unet(
            encoder_name='resnet18',
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation=None,
        )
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
    Pick 3 bands from (H, W, N_BANDS), percentile-stretch, return (1, 3, H, W) tensor.
    """
    arr = ensure_array(arr)
    rgb = np.stack([arr[:, :, i] for i in band_indices], axis=-1).copy()  # (H, W, 3)

    for i in range(3):
        ch    = rgb[:, :, i]
        valid = ch[np.isfinite(ch)]
        if len(valid) == 0:
            continue
        p2, p98 = np.percentile(valid, (2, 98))
        rgb[:, :, i] = np.clip((ch - p2) / (p98 - p2 + 1e-8), 0, 1)

    rgb = np.nan_to_num(rgb, nan=0.0)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)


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
        'status':   'ok',
        'device':   str(DEVICE),
        'unet':     unet_model is not None,
        'convlstm': convlstm_model is not None,
    }


@app.post('/detect', response_model=DetectResponse)
def detect_change(req: DetectRequest):
    if unet_model is None:
        raise HTTPException(503, 'U-Net model not loaded')

    cfg = CATEGORY_CONFIG.get(req.analysis_type, CATEGORY_CONFIG['vegetation'])
    print(f'  /detect  analysis_type={req.analysis_type}  bands={cfg["detect_bands"]}')

    arr_a = ensure_array(decode_array(req.array_a))
    arr_b = ensure_array(decode_array(req.array_b))

    # Feed category-appropriate band triplet to U-Net
    tensor_a = preprocess_for_unet(arr_a, cfg['detect_bands'])
    tensor_b = preprocess_for_unet(arr_b, cfg['detect_bands'])

    with torch.no_grad():
        logits = unet_model(tensor_a, tensor_b)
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