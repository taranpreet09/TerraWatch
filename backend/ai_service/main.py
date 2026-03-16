"""
TerraWatch — AI Inference Service (FastAPI)
Wraps Phase 2 (U-Net change detection) and Phase 3 (ConvLSTM prediction)
behind HTTP endpoints.

Run with:
    uvicorn main:app --host 0.0.0.0 --port 8001 --reload
"""

import io
import base64
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import segmentation_models_pytorch as smp
from PIL import Image as PILImage

# ── Config ──────────────────────────────────────────────────────────────
MODELS_DIR  = Path('D:/Projects/TerraWatch/models')
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BAND_NAMES  = ['B2', 'B3', 'B4', 'B8', 'NDVI', 'NDWI']
PATCH_SIZE  = 64
STRIDE      = 32

print(f'🤖 AI Service starting on device: {DEVICE}')

# ── App ──────────────────────────────────────────────────────────────────
app = FastAPI(title='TerraWatch AI Service', version='1.0.0')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


# ── Model Definitions ────────────────────────────────────────────────────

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
        gates       = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g  = gates.chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

    def init_hidden(self, batch, H, W):
        return (
            torch.zeros(batch, self.hidden_channels, H, W, device=DEVICE),
            torch.zeros(batch, self.hidden_channels, H, W, device=DEVICE),
        )


class ConvLSTMPredictor(nn.Module):
    """Phase 3: Predict future satellite frame from sequence."""
    def __init__(self, in_channels=1, hidden=32, layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(layers):
            self.layers.append(
                ConvLSTMCell(in_channels if i == 0 else hidden, hidden)
            )
        self.head = nn.Sequential(
            nn.Conv2d(hidden, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        states = [l.init_hidden(B, H, W) for l in self.layers]
        for t in range(T):
            inp = x[:, t]
            for i, layer in enumerate(self.layers):
                h, c      = states[i]
                h, c      = layer(inp, h, c)
                states[i] = (h, c)
                inp        = h
        return self.head(states[-1][0])


# ── Load Models at Startup ───────────────────────────────────────────────

unet_model     = None
convlstm_model = None


@app.on_event('startup')
def load_models():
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


# ── Helper Functions ─────────────────────────────────────────────────────

def decode_array(b64_string: str) -> np.ndarray:
    raw = base64.b64decode(b64_string)
    return np.load(io.BytesIO(raw))


def encode_array(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def ensure_float32_array(arr: np.ndarray) -> np.ndarray:
    """
    Convert any GEE array to clean (H, W, 6) float32.
    Fixes the bug where structured array unpacking was lost in a loop.
    """
    if arr.dtype.names:
        # Structured numpy array — unpack named bands into channels
        return np.stack([arr[b].astype(np.float32) for b in BAND_NAMES], axis=-1)
    if arr.ndim == 2:
        # Single band — duplicate to 6 channels as fallback
        return np.stack([arr.astype(np.float32)] * 6, axis=-1)
    return arr.astype(np.float32)


def preprocess_rgb(arr: np.ndarray) -> torch.Tensor:
    """(H,W,6) array → (1,3,H,W) tensor using B4/B3/B2 as RGB."""
    arr = ensure_float32_array(arr)
    rgb = arr[:, :, [2, 1, 0]].copy()   # B4→R, B3→G, B2→B
    for i in range(3):
        valid = rgb[:, :, i][np.isfinite(rgb[:, :, i])]
        if len(valid) == 0:
            continue
        p2, p98 = np.percentile(valid, (2, 98))
        rgb[:, :, i] = np.clip((rgb[:, :, i] - p2) / (p98 - p2 + 1e-8), 0, 1)
    rgb = np.nan_to_num(rgb, nan=0.0)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float()


def predict_full_frame_batched(model, input_frames: List[np.ndarray],
                                batch_size: int = 64) -> np.ndarray:
    """Patch-based full frame prediction with batched inference."""
    H, W = input_frames[0].shape
    patches_list, coords = [], []

    for y in range(0, H - PATCH_SIZE + 1, STRIDE):
        for x in range(0, W - PATCH_SIZE + 1, STRIDE):
            patches = [f[y:y+PATCH_SIZE, x:x+PATCH_SIZE] for f in input_frames]
            patches_list.append(np.stack(patches).astype(np.float32))
            coords.append((y, x))

    pred_full = np.zeros((H, W), dtype=np.float32)
    count     = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, len(patches_list), batch_size):
            batch = patches_list[i:i+batch_size]
            inp   = torch.from_numpy(np.stack(batch)).unsqueeze(2).to(DEVICE)
            preds = model(inp).squeeze(1).cpu().numpy()
            for j, (y, x) in enumerate(coords[i:i+batch_size]):
                pred_full[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += preds[j]
                count[y:y+PATCH_SIZE, x:x+PATCH_SIZE]     += 1

    torch.cuda.empty_cache()
    return pred_full / np.maximum(count, 1)


# ── Schemas ───────────────────────────────────────────────────────────────

class DetectRequest(BaseModel):
    array_a: str
    array_b: str
    year_a:  int
    year_b:  int

class PredictRequest(BaseModel):
    frames: List[str]
    years:  List[int]

class DetectResponse(BaseModel):
    change_mask:  str
    change_prob:  str
    changed_pct:  float
    mean_prob:    float
    change_heatmap: str   # base64-encoded PNG heatmap
    year_a:       int
    year_b:       int

class PredictResponse(BaseModel):
    predicted_frame: str
    mean_ndvi:       float
    trend:           str
    predicted_year:  int


# ── Endpoints ────────────────────────────────────────────────────────────

@app.get('/health')
def health():
    return {
        'status':   'ok',
        'device':   str(DEVICE),
        'unet':     unet_model is not None,
        'convlstm': convlstm_model is not None,
    }


def adaptive_threshold(prob: np.ndarray, default: float = 0.3) -> float:
    """Use Otsu's method to find an optimal threshold; fall back to default."""
    try:
        hist, bin_edges = np.histogram(prob.ravel(), bins=256, range=(0, 1))
        total = prob.size
        sum_total = np.sum(np.arange(256) * hist)
        w0, sum0, max_var, best_t = 0, 0, 0, default
        for t in range(256):
            w0 += hist[t]
            if w0 == 0:
                continue
            w1 = total - w0
            if w1 == 0:
                break
            sum0 += t * hist[t]
            m0 = sum0 / w0
            m1 = (sum_total - sum0) / w1
            var = w0 * w1 * (m0 - m1) ** 2
            if var > max_var:
                max_var = var
                best_t = t / 255.0
        # Only use Otsu if it's reasonable; otherwise fall back
        if best_t < 0.05 or best_t > 0.9:
            return default
        return best_t
    except Exception:
        return default


def prob_to_heatmap_png(prob: np.ndarray) -> str:
    """Convert probability map to a red-yellow-transparent heatmap, return base64 PNG."""
    h, w = prob.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Red channel: high everywhere where there's change
    rgba[:, :, 0] = np.clip(prob * 255 * 2, 0, 255).astype(np.uint8)
    # Green channel: moderate for mid-probability (yellow tint)
    rgba[:, :, 1] = np.clip((prob * 255 * 0.6), 0, 160).astype(np.uint8)
    # Alpha: proportional to probability
    rgba[:, :, 3] = np.clip(prob * 220, 0, 220).astype(np.uint8)
    img = PILImage.fromarray(rgba, 'RGBA')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


@app.post('/detect', response_model=DetectResponse)
def detect_change(req: DetectRequest):
    if unet_model is None:
        raise HTTPException(503, 'U-Net model not loaded')

    arr_a = decode_array(req.array_a)
    arr_b = decode_array(req.array_b)

    arr_a = ensure_float32_array(arr_a)
    arr_b = ensure_float32_array(arr_b)

    tensor_a = preprocess_rgb(arr_a).to(DEVICE)
    tensor_b = preprocess_rgb(arr_b).to(DEVICE)

    with torch.no_grad():
        logits = unet_model(tensor_a, tensor_b)
        prob   = torch.sigmoid(logits).squeeze().cpu().numpy()

    torch.cuda.empty_cache()

    # Adaptive threshold (Otsu) with 0.3 fallback, lower floor than old 0.5
    threshold = adaptive_threshold(prob, default=0.3)
    change    = (prob > threshold).astype(np.uint8)
    changed_pct = float(change.mean() * 100)
    mean_prob   = float(prob.mean())

    print(f'  Detection: threshold={threshold:.3f}, changed={changed_pct:.1f}%, mean_prob={mean_prob:.4f}')

    # Generate heatmap PNG
    heatmap_b64 = prob_to_heatmap_png(prob)

    return DetectResponse(
        change_mask    = encode_array(change),
        change_prob    = encode_array(prob),
        changed_pct    = changed_pct,
        mean_prob      = mean_prob,
        change_heatmap = heatmap_b64,
        year_a         = req.year_a,
        year_b         = req.year_b,
    )


@app.post('/predict', response_model=PredictResponse)
def predict_future(req: PredictRequest):
    if convlstm_model is None:
        raise HTTPException(503, 'ConvLSTM model not loaded')

    if len(req.frames) < 3:
        raise HTTPException(400, 'Need at least 3 frames to predict')

    # Decode frames and extract NDVI (band index 4)
    frames = []
    for f in req.frames[-3:]:
        arr  = decode_array(f)
        arr  = ensure_float32_array(arr)

        if arr.ndim == 3 and arr.shape[2] >= 5:
            ndvi = arr[:, :, 4]
        elif arr.ndim == 2:
            ndvi = arr
        else:
            ndvi = arr[:, :, 0]

        # Normalize [-1,1] → [0,1]
        ndvi = (np.clip(ndvi, -1, 1) + 1) / 2
        frames.append(ndvi.astype(np.float32))

    predicted  = predict_full_frame_batched(convlstm_model, frames)

    ndvi_pred  = predicted * 2 - 1
    ndvi_last  = frames[-1] * 2 - 1
    mean_ndvi  = float(ndvi_pred.mean())
    delta      = mean_ndvi - float(ndvi_last.mean())

    trend = 'increasing' if delta > 0.02 else 'decreasing' if delta < -0.02 else 'stable'
    predicted_year = (max(req.years) + 2) if req.years else 0

    return PredictResponse(
        predicted_frame = encode_array(predicted),
        mean_ndvi       = mean_ndvi,
        trend           = trend,
        predicted_year  = predicted_year,
    )