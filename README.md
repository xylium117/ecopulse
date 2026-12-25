<div align="center">

# ECOPULSE

**A Multi-Sensor Hydrological Estimator & Spatio-Temporal Earth Observation Framework for Flash Flood Risk Intelligence**

[![CI](https://github.com/xylium117/ecopulse/actions/workflows/ci.yml/badge.svg)](https://github.com/xylium117/ecopulse/actions/workflows/ci.yml)
[![Deploy](https://github.com/xylium117/ecopulse/actions/workflows/deploy-gh-pages.yml/badge.svg)](https://github.com/xylium117/ecopulse/actions/workflows/deploy-gh-pages.yml)
[![CodeQL](https://github.com/xylium117/ecopulse/actions/workflows/codeql.yml/badge.svg)](https://github.com/xylium117/ecopulse/actions/workflows/codeql.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Live Dashboard](https://xylium117.github.io/ecopulse/) &bull; [Training CLI](./server/train.py) &bull; [Model Weights](./server/weights/README.md) &bull; [Security Policy](./.github/SECURITY.md)

</div>

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Core Engineering Philosophy](#2-core-engineering-philosophy)
3. [Core Capabilities](#3-core-capabilities)
4. [Mathematical Foundations](#4-mathematical-foundations)
5. [System Architecture](#5-system-architecture)
6. [Technology Stack](#6-technology-stack)
7. [Installation](#7-installation)
8. [Quick Start & Unified Training CLI](#8-quick-start--unified-training-cli)
9. [Performance & Hydrological Benchmark](#9-performance--hydrological-benchmark)
10. [Testing & Validation](#10-testing--validation)
11. [Contributing](#11-contributing)
12. [License](#12-license)

---

## 1. Introduction

**EcoPulse** is a multi-source hydrological risk intelligence and spatio-temporal remote sensing system built with a **FastAPI + Google Earth Engine (GEE) backend** (`server/`) and an interactive **2D/3D geospatial dashboard** (`client/`).

Flash floods develop rapidly in steep or saturated catchments where sparse river gauges and static empirical runoff tables fail to capture local terrain, antecedent soil moisture, and cloud-obscured surface water expansion. EcoPulse addresses this by fusing live **Google Earth Engine** satellite observations—**Sentinel-1 C-Band SAR**, **Sentinel-2 MSI**, **GPM IMERG V07**, **ERA5-Land**, **SRTM 30 m DEM**, **ESA WorldCover v200**, and **Hansen Global Forest Change**—into the **EcoPulse Multi-Sensor Hydrological Estimator (EMHE)** and a bi-temporal **ConvLSTM2D U-Net** inundation segmenter.

---

## 2. Core Engineering Philosophy

- **Live Satellite Grounding (Zero Silent Offline Mocks)**: Telemetry endpoints (`/api/flood/risk`, `/api/ndvi`) require live Google Earth Engine credentials and return explicit `HTTP 503` provenance when unavailable rather than fabricating synthetic time series.
- **Physical + Statistical + Deep Learning Ensemble**: Combines physically based runoff-threshold hydrology (`FFG-CREST`) with spatially cross-validated polynomial Ridge regression (`Geo-Ridge-Int`), hydrodynamic depth estimation (`HIDE`), and bi-temporal SAR–optical segmentation.
- **Spatial Block Cross-Validation & Out-of-Fold Calibration**: All geospatial regression weights and ROC/Youden's $J$ alert thresholds are fit strictly inside leave-one-basin-out spatial folds to prevent geographic data leakage.
- **Low-Latency Caching & Adaptive Reduction**: Thread-safe SQLite TTL caching (`server/data/cache.db`) and bounding-box-adaptive GEE reduction scales (`250 m` / `500 m` / `1000 m`) reduce repeat query latency from ~21 s (cold GEE) to ~66 ms (cached).
- **Portability & Lightweight Edge Inference**: Supports quantized **TFLite FP16** (`unet_flood_compact_fp16.tflite`) alongside Keras `.weights.h5` and a deterministic SAR/MNDWI fallback.

---

## 3. Core Capabilities

- **EcoPulse Multi-Sensor Hydrological Estimator (EMHE)**:
  - **FFG-CREST Core (50%)**: Continuous Antecedent Moisture Condition (AMC) Curve Number scaling, Flash Flood Guidance (6 h FFG) deficit, and excess runoff.
  - **Geo-Ridge-Int (25%)**: Standardized L2-regularized Ridge regression with 4 physical interaction terms (`P × SM`, `P × TWI`, `P × max(0, −Δσ⁰)`, `SM × MNDWI`) trained on 98 Global Flood Database events.
  - **Depth Estimator / HIDE (15%)**: Hydrodynamic inundation depth estimation from runoff, HAND, slope, and deforestation.
  - **SAR–Optical Segmentation (10%)**: Bi-temporal Sentinel-1 VV backscatter delta (`Δσ⁰ = VV_post − VV_pre_30d`) + Sentinel-2 MNDWI, or ConvLSTM2D U-Net inundation masks on `POST /api/inference/flood`.
- **Operational Modes**:
  - `Latest`: Real-time trailing 72 h IMERG + Sentinel-1/2 + ERA5-Land basin assessment.
  - `Event Replay`: Historical storm window evaluation (`start_date` to `end_date`).
  - `Forecast (6h / 24h / 72h)`: Live Open-Meteo hourly precipitation forecasts routed through EMHE.
- **Unified Training CLI (`server/train.py`)**: Single `argparse` entry point for `fetch-events`, `extract-features`, `prep-chips`, `train-geo`, `train-unet`, `export-tflite`, `calibrate`, and `all`.

---

## 4. Mathematical Foundations

### Multi-Source Flash Flood Susceptibility Index (FFSI)

The ensemble combines four normalized component scores $S \in [0, 100]$ into the **Flash Flood Susceptibility Index (FFSI)**:

$$\text{FFSI} = 0.50\,S_{\text{FFG-CREST}} + 0.25\,S_{\text{Geo-Ridge-Int}} + 0.15\,S_{\text{HIDE}} + 0.10\,S_{\text{Seg}}$$

### Bi-Temporal SAR Backscatter Delta & Water Index

Smooth floodwater causes specular radar reflection, producing a negative C-band backscatter change relative to a 30-day pre-storm baseline, paired with optical green-vs-SWIR contrast:

$$\Delta\sigma^0 = \sigma^0_{\text{post}} - \sigma^0_{\text{pre, 30d}} \quad [\text{dB}], \qquad \text{MNDWI} = \frac{\text{B3} - \text{B11}}{\text{B3} + \text{B11}}$$

### Hydrological Evaluation Metrics

Models are benchmarked using **Kling–Gupta Efficiency (KGE)**, **Nash–Sutcliffe Efficiency (NSE)**, **RMSE**, **ROC-AUC**, **F1**, **CSI**, and **FAR** at a uniform threshold ($\text{FFSI} \ge 50.0$):

$$\text{KGE} = 1 - \sqrt{(r - 1)^2 + (\alpha - 1)^2 + (\beta - 1)^2}, \qquad \alpha = \frac{\sigma_{\text{pred}}}{\sigma_{\text{obs}}}, \quad \beta = \frac{\mu_{\text{pred}}}{\mu_{\text{obs}}}$$

---

## 5. System Architecture

```mermaid
flowchart LR
    GEE["Google Earth Engine\nS1 SAR · S2 MSI · IMERG\nERA5 · SRTM · WorldCover"] --> CACHE["SQLite TTL Cache\nserver/data/cache.db"]
    OM["Open-Meteo\n6h–72h Forecast"] --> API["FastAPI Backend\nserver/app.py"]
    CACHE --> EMHE["EMHE 4-Component Fusion\nFFG-CREST · Geo-Ridge-Int\nHIDE · SAR-Optical Seg."]
    EMHE --> API
    UNET["ConvLSTM2D U-Net\nTFLite FP16 / Keras"] --> API
    API --> UI["2D Leaflet & 3D Globe.gl\nclient/index.html"]
```

---

## 6. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLite (WAL) |
| **Remote Sensing & ML** | Google Earth Engine (`earthengine-api`), NumPy, TensorFlow/Keras 3, TFLite FP16 |
| **Frontend Dashboard** | Vanilla JS, Leaflet 1.9, Globe.gl / Three.js, HTML5 Canvas, KaTeX |
| **CI & Security** | GitHub Actions (`CI`, `CodeQL`, `GitHub Pages`), Dependabot, `pytest` |

---

## 7. Installation

```bash
git clone https://github.com/xylium117/ecopulse.git
cd ecopulse
pip install -r server/requirements.txt
```

Copy `.env.example` to `.env` and set `GEE_CREDENTIALS_PATH` to your Google Earth Engine service account JSON.

---

## 8. Quick Start & Unified Training CLI

**Start the API server:**

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

**Run the complete training pipeline (`server/train.py`):**

```powershell
$env:GEE_CREDENTIALS_PATH="d:\Projects\ecopulse\secrets\tidy-elf-448805-k4-b1d468833bde.json"
python -m server.train all --with-unet --compare-gbm
```

---

## 9. Performance & Hydrological Benchmark

Evaluated on **10 live-GEE basins** with identical satellite covariates across all 8 models (uniform emergency threshold $\text{FFSI} \ge 50.0$, exported to [benchmark_results.json](./server/tests/benchmark_results.json)):

| Rank | Model Architecture | KGE | NSE | RMSE | ROC-AUC | F1 | FAR |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **EcoPulse Multi-Sensor Hydrological Estimator (EMHE)** | **0.835** | **0.715** | **13.57** | **1.000** | **0.889** | **0.000** |
| #2 | USDA SCS-CN Empirical (NEH-4) | 0.639 | 0.203 | 22.68 | 1.000 | 0.889 | 0.000 |
| #3 | TOPMODEL Topographic Wetness | 0.592 | 0.462 | 18.64 | 1.000 | 0.667 | 0.500 |
| #4 | Green-Ampt Physical Infiltration | 0.514 | -0.410 | 30.17 | 1.000 | 0.571 | 0.000 |

---

## 10. Testing & Validation

```bash
# Offline unit tests (CI default, no GEE credentials required)
python -m pytest -m "not live_gee" -v

# Live Google Earth Engine integration & benchmark suite
python -m pytest -m "live_gee" -v
python server/tests/test_model.py
```

---

## 11. Contributing

See [CONTRIBUTING.md](./.github/CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](./.github/CODE_OF_CONDUCT.md).

---

## 12. License

This project is licensed under the MIT License.
