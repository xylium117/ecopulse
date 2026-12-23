"""
Geolocated Ridge Regression Training Pipeline (Roadmap Phase 2)
===============================================================
Trains `server/weights/flood_risk_geo_model.json` on spatially indexed flood
records (e.g., Global Flood Database / Dartmouth Flood Observatory / EM-DAT
joined with GEE covariates) using spatial block cross-validation by basin_id.

This script intentionally requires a real geolocated CSV input; it never
synthesizes fake flood labels or claims validation on non-spatial tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

GEO_FEATURES = [
    "gpm_imerg_precip_mm",
    "s1_vv_drop_db",
    "s2_mndwi_mean",
    "s2_ndvi_mean",
    "srtm_slope_deg",
    "twi",
    "hand_m",
    "soil_moisture_pct",
    "forest_loss_pct",
]

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "weights", "flood_risk_geo_model.json")


def load_geolocated_rows(csv_path: str) -> tuple[np.ndarray, np.ndarray, List[str]]:
    X_rows: List[List[float]] = []
    y_vals: List[float] = []
    basins: List[str] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = set(GEO_FEATURES) | {"basin_id", "target_ffsi_0_1"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required geolocated columns: {sorted(missing)}")

        for row in reader:
            X_rows.append([float(row[c]) for c in GEO_FEATURES])
            y_vals.append(float(row["target_ffsi_0_1"]))
            basins.append(row["basin_id"].strip())

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_vals, dtype=np.float64), basins


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 1e-2) -> tuple[float, np.ndarray]:
    Xb = np.hstack([np.ones((len(X), 1)), X])
    reg = lam * np.eye(Xb.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return float(w[0]), w[1:]


def spatial_block_cv(X: np.ndarray, y: np.ndarray, basins: List[str], lam: float = 1e-2) -> Dict[str, float]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, b in enumerate(basins):
        groups[b].append(idx)
    if len(groups) < 2:
        raise ValueError("Spatial block CV requires at least 2 distinct basin_id groups.")

    oof = np.zeros_like(y)
    for held_out, test_idx in groups.items():
        train_idx = [i for i in range(len(y)) if basins[i] != held_out]
        b, w = fit_ridge(X[train_idx], y[train_idx], lam=lam)
        oof[test_idx] = b + X[test_idx] @ w

    rmse = float(np.sqrt(np.mean((y - oof) ** 2)))
    mae = float(np.mean(np.abs(y - oof)))
    r2 = float(1.0 - np.sum((y - oof) ** 2) / (np.sum((y - np.mean(y)) ** 2) + 1e-12))
    return {"spatial_cv_rmse": round(rmse, 5), "spatial_cv_mae": round(mae, 5), "spatial_cv_r2": round(r2, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train geolocated Ridge model with spatial block CV.")
    parser.add_argument("--csv", required=True, help="Path to real geolocated flood inventory CSV.")
    parser.add_argument("--ridge-lambda", type=float, default=1e-2, help="L2 regularization strength.")
    args = parser.parse_args()

    X, y, basins = load_geolocated_rows(args.csv)
    cv_metrics = spatial_block_cv(X, y, basins, lam=args.ridge_lambda)
    intercept, coefs = fit_ridge(X, y, lam=args.ridge_lambda)

    payload = {
        "model_type": "Geolocated Hydrological Ridge Model (Spatial Block CV)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "source_csv": os.path.basename(args.csv),
        "n_samples": int(len(y)),
        "n_basins": int(len(set(basins))),
        "feature_names": GEO_FEATURES,
        "intercept": round(intercept, 6),
        "weights": {GEO_FEATURES[i]: round(float(coefs[i]), 6) for i in range(len(GEO_FEATURES))},
        "validation_metrics": cv_metrics,
        "status": "trained_geolocated",
    }
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved geolocated model to {OUTPUT_PATH} | CV={cv_metrics}")


if __name__ == "__main__":
    main()
