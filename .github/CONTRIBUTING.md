# Contributing to EcoPulse

Thank you for your interest in contributing to **EcoPulse**.

## Local Setup
1. Install dependencies (API runtime, Google Earth Engine client, and optional training/CV packages):
   ```bash
   pip install -r server/requirements.txt
   ```
2. Copy `.env.example` to `.env` and configure `GEE_CREDENTIALS_PATH` (or `GEE_SERVICE_ACCOUNT_JSON`) for live Google Earth Engine endpoints.

## Unified Training CLI
All dataset preparation, GEE feature extraction, model training, TFLite export, and threshold calibration live in `server/train.py`:
```bash
python -m server.train --help
python -m server.train all --with-unet --compare-gbm
```

## Running Tests
- **Offline unit tests (CI default, no GEE credentials required):**
  ```bash
  python -m pytest -m "not live_gee" -v
  ```
- **Live GEE integration & benchmark suite (requires GEE credentials):**
  ```bash
  python -m pytest -m "live_gee" -v
  python server/tests/test_model.py
  ```

## Pull Request Guidelines
- Keep changes focused and verify `py_compile`, `pytest -m "not live_gee" -v`, and `node --check client/js/app.js` before opening a PR.
- Never commit credentials (`secrets/`, `.env`) or large binary weights (`*.weights.h5`).
