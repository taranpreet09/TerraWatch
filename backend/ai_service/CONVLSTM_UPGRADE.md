# ConvLSTM Upgrade — India NDVI Time-Series (Design)

_Status: design only. No sampler code in this pass._

## 1. Motivation

The current `models/convlstm_predictor.pth` was trained on a single Amazon NDVI
patch (see `data/arrays/amazon/`), so its forecast quality collapses the moment
the input distribution shifts to Indian ecoregions. The change-detection
pipeline (`unet_india_deforestation.pth`) is already India-centric, so the
predictor needs the same treatment.

Goal: replace the Amazon-only predictor with an India-wide NDVI forecaster
trained on **MODIS MOD13Q1** long-baseline time series, without changing the
network architecture or the `/predict` API contract.

## 2. Data source

- Collection: `MODIS/061/MOD13Q1`
- Resolution: 250 m (native `NDVI` band)
- Cadence: 16-day composites
- Availability: 2000-02-18 → present
- QA band: `SummaryQA` (0 = good, 1 = marginal, 2 = snow/ice, 3 = cloudy)

We use `NDVI` scaled to the standard `[-1, 1]` domain
(`NDVI_raw * 0.0001`) and mask out any pixel with `SummaryQA >= 2`. Masked
pixels are gap-filled by temporal linear interpolation along the timestep axis
before cube assembly.

Rationale for MOD13Q1 vs Sentinel-2:
- 24-year baseline (S2 only starts 2015-06)
- 16-day cadence gives a clean, regular tensor axis
- 250 m is fine for coarse vegetation-cycle modelling; the U-Net still handles
  the 10 m spatial detail
- Cloud gaps are already handled by MODIS's built-in compositing

## 3. Areas of Interest

Same three deforestation AOIs from `india_sampler.py:AOIS['deforestation']`,
plus one agricultural AOI so the model learns seasonal cropping cycles instead
of only monotonic forest loss:

| AOI              | bbox (lon_min, lat_min, lon_max, lat_max) | Signal        |
|------------------|-------------------------------------------|---------------|
| NE_India         | 91.5, 24.0, 96.0, 28.5                    | Forest loss   |
| Western_Ghats    | 74.0,  9.5, 77.5, 15.5                    | Forest + plantations |
| Central_Belt     | 80.5, 19.0, 86.0, 24.0                    | Forest + mining |
| Punjab_Haryana   | 74.5, 29.5, 77.0, 31.5                    | Rice-wheat annual cycle |

Adding Punjab-Haryana is deliberate: without a strong seasonal signal in the
training set, a ConvLSTM tends to learn a smoothed mean and lose the ability
to reproduce annual peaks in forecast horizon.

## 4. Sampling strategy

For each AOI, sample **N_PATCHES = 80** random non-overlapping tiles of size
`64 × 64` pixels at MOD13Q1 native scale.

- Tile size: 64 × 64 px × 250 m ≈ 16 km × 16 km
- Total patches: 80 × 4 AOIs = **320 patches**
- Reject a candidate tile if:
  - > 30 % of timesteps are QA-masked after gap-fill (persistent cloud)
  - Mean NDVI over the full window `< 0.15` (bare rock, urban core, permanent water — nothing for the model to learn)
- Random seed: `42` (matches `india_sampler.py` for reproducibility)

## 5. Time window & tensor layout

- Start: `2001-01-01` (first full calendar year of MOD13Q1)
- End:   `2024-12-31`
- Composites per year: 23 (16-day cadence)
- Total timesteps `T`: **≈ 552** (24 years × 23 composites; a few will drop out at year boundaries — target ~530 after QA filtering)

Cube shape per AOI, stored on disk:

```
ndvi_cube_<aoi>.npy    shape=(N_PATCHES, T, H, W)  dtype=float32
                       H = W = 64
                       values in [-1, 1], NaN-free after gap-fill
```

Also written alongside each cube:

```
ndvi_cube_<aoi>_meta.json    # { aoi, bbox_list, tile_bboxes[], dates[], qa_mask_frac[] }
```

## 6. Storage location & disk usage

Root: `D:/Projects/TerraWatch/data/india/ndvi_cubes/`  _(directory already exists)_

Per-patch size: `T × H × W × 4 B = 552 × 64 × 64 × 4 ≈ 8.6 MB`
Per-AOI cube:   `80 × 8.6 MB ≈ 690 MB`
All four AOIs:  `≈ 2.7 GB` on disk (float32).

Optional compression path (design note, not implemented in this pass): NDVI
quantizes cleanly into `uint8` over `[-1, 1]` with `< 0.008` reconstruction
error. Switching to `uint8` would drop disk usage to `~700 MB` total. Keep
float32 for the first iteration to avoid conflating quantization with model
error while validating the upgrade.

## 7. Training data → model plumbing

The existing `ConvLSTMPredictor` in `main.py` is left untouched:

```python
ConvLSTMPredictor(in_channels=1, hidden=32, layers=2)   # input (B, T, 1, H, W)
```

Training tensor construction (windowed forecasting, matches the runtime
`/predict` call, which feeds the last 3 frames):

- Input sequence length `T_in = 3`
- Prediction horizon `Δ = 1` step (16 days)
- Sliding window over the time axis of each patch:
  - `X_i = cube[patch, i : i + T_in, :, :]`         → `(3, 64, 64)`
  - `y_i = cube[patch, i + T_in + Δ - 1, :, :]`     → `(64, 64)`
- Normalize the same way the runtime path does:
  `(clip(ndvi, -1, 1) + 1) / 2` → `[0, 1]` domain, matching the `Sigmoid` head.
- Loss: `MSELoss` in the `[0, 1]` domain (dominant regime is smooth NDVI drift).
- Optional auxiliary: `L1` on annual peak/trough timing per patch to preserve
  seasonality — worth benchmarking but not required for v1.

Per patch, with `T ≈ 530` and `T_in + Δ = 4`, we get ≈ 526 training examples,
× 320 patches ≈ **168k training samples**. Split 85 / 15 patch-wise (not
sample-wise) to avoid temporal leakage.

Because the model architecture, in/out shape, and normalization all match the
current runtime, the new weights drop into
`D:/Projects/TerraWatch/models/convlstm_predictor.pth` and the FastAPI
service picks them up on next restart with zero code change to `/predict`.

## 8. GEE fetch strategy

Naive `sampleRectangle` per timestep is prohibitive (`320 patches × 552
timesteps ≈ 176k round-trips`, each 1-2 s → 60-100 hours wall-clock).

Recommended fetch shape (to be implemented in the follow-up sampler):

1. For each patch, build a single `ee.ImageCollection` filtered by geometry
   and date range, applying the QA mask.
2. `ImageCollection.toBands()` collapses the collection into a multi-band
   image where band `N` is the NDVI at timestep `N`.
3. One `sampleRectangle` (or `getDownloadURL` with `format='NPY'`) call
   returns the full `(T, 64, 64)` cube for that patch.
4. Gap-fill on the client side, then stack patches into the AOI cube.

Under this pattern: **320 GEE calls total**, ~15-30 s each → **~2-3 hours**
wall-clock end-to-end, dominated by network I/O rather than quota. Fits
comfortably inside a single overnight run without hitting the daily quota
we're already spending on `india_sampler.py`.

## 9. Deliverables (for the follow-up session)

1. `backend/ai_service/india_ndvi_sampler.py` — implements §4-§8 above.
2. `backend/ai_service/train_convlstm_india.py` — sliding-window trainer with
   the format from §7; reuses the `ConvLSTMPredictor` class from `main.py`.
3. Fresh `models/convlstm_predictor.pth` (drop-in replacement).
4. Backtest script comparing India-model vs Amazon-model forecasts on 2023
   held-out timesteps across all four AOIs.

## 10. Open questions

- **Multivariate input?** The current predictor is NDVI-only. Adding NDWI or a
  precipitation covariate (CHIRPS) would help agricultural cycles but changes
  `in_channels`, breaking the drop-in property. Deferred to v2.
- **Longer input window?** `T_in = 3` is what `/predict` sends today; we could
  train with `T_in = 6` or `12` (state carries) but the API would need a
  contract change. Deferred until UI is ready to ship longer sequences.
- **Patch overlap?** Non-overlapping keeps evaluation clean; light overlap
  (25 %) roughly doubles training samples if we hit a data-hungry regime.
