# Machine Learning Weights & Parametric Artifacts

This directory stores the trained neural network weights, TFLite runtime artifacts, and calibrated hydrological model parameters for the **EcoPulse Multi-Sensor Hydrological Estimator (EMHE)**.

## Active Artifacts

| Artifact | Component | Format | Description |
| :--- | :--- | :--- | :--- |
| `flood_risk_geo_model.json` | Geo-Ridge-Int (25%) | JSON | Standardized L2-regularized polynomial Ridge regressor (`λ = 0.05`, 9 base GEE covariates + 4 physical interactions) trained on 98 geolocated Global Flood Database events (`Spatial CV R² = 0.6629`, `RMSE = 0.13691`). |
| `inundation2depth_model.json` | Depth Estimator / HIDE (15%) | JSON | Hydrodynamic inundation depth estimator (currently calibrated on 25,000 synthetic uniform proxy samples; `is_synthetic_calibration: true`, not gauge-calibrated). |
| `alert_thresholds.json` | Alert Calibration | JSON | Out-of-fold Spatial Block CV ROC / Youden's $J$ calibrated thresholds (`Watch >= 42.5`, `Warning >= 57.5`, `Emergency >= 75.5`, `J = 0.8434`, `F1 = 0.915`). |
| `weights_manifest.json` | Metadata Registry | JSON | Tracks active weights, datasets, and held-out validation metrics. |
| `unet_flood.weights.h5` | ConvLSTM2D U-Net | Keras 3 HDF5 | Trained bi-temporal flood segmentation weights (excluded from git via `.gitignore` due to size). |
| `unet_flood_compact_fp16.tflite` | ConvLSTM2D U-Net (Compact) | TFLite FP16 | Quantized compact (`32 -> 64 -> 128`, ConvLSTM2D `128`) model for low-memory CPU inference. |

## ConvLSTM2D U-Net Architecture Specs

- **Full Architecture (`--arch full`)**:
  - **Input Tensor**: `(Batch, Time=2, Height=256, Width=256, Channels=3)` (pre-event vs. post-event Sentinel-1/2 pairs)
  - **Encoder**: 3-level `TimeDistributed` Convolutional Pyramids (`64 -> 128 -> 256` filters)
  - **Temporal Bottleneck**: `ConvLSTM2D` (`512` filters)
  - **Decoder**: Transposed 2D Convolutions with skip connections from the post-event frame
  - **Output Tensor**: `(Batch, 256, 256, 1)` inundation probability mask
- **Compact Architecture (`--arch compact`)**:
  - **Input Tensor**: `(Batch, Time=2, Height=128, Width=128, Channels=3)`
  - **Encoder / Bottleneck**: `32 -> 64 -> 128` with `ConvLSTM2D` (`128` filters) — ~10.4× fewer parameters (`1.77M` vs. `18.32M`)

## Training & Exporting Weights

All training, feature extraction, calibration, and TFLite export are unified in `server/train.py`:

```powershell
# Full end-to-end pipeline (GFD events -> GEE features -> Geo-Ridge-Int -> Calibration -> U-Net -> TFLite)
$env:GEE_CREDENTIALS_PATH="d:\Projects\ecopulse\secrets\tidy-elf-448805-k4-b1d468833bde.json"
python -m server.train all --with-unet --compare-gbm
```

Individual U-Net training & TFLite export:

```powershell
python -m server.train train-unet --data-dir server/data/sen1floods11_npy --arch compact --epochs 30 --batch-size 4 --out server/weights/unet_flood.weights.h5
python -m server.train export-tflite --weights server/weights/unet_flood.weights.h5 --arch compact --out server/weights/unet_flood_compact_fp16.tflite
```
