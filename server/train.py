"""
EcoPulse Unified Training & Data Pipeline CLI
=============================================
Single entry point for all dataset preparation, GEE feature extraction,
geolocated Ridge/GBM training, Sen1Floods11 U-Net training, TFLite export,
and ROC / Youden's J threshold calibration.

Usage:
    python -m server.train <subcommand> [options]

Subcommands:
    fetch-events       Fetch Global Flood Database (GFD) events + optional controls
    extract-features   Extract batched GEE covariates with checkpoint/resume
    prep-chips         Convert Sen1Floods11 GeoTIFFs to <chip_id>/{pre,post,mask}.npy
    train-geo          Train Standardized Ridge (+Interactions / optional LightGBM)
    train-unet         Train bi-temporal Flood U-Net (compact/full) with masked Dice+BCE
    export-tflite      Load trained U-Net weights and export FP16/float32 TFLite
    calibrate          Calibrate Watch/Warning/Emergency FFSI thresholds via Youden's J
    all                Run the end-to-end training DAG with --skip-existing
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SERVER_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(SERVER_DIR, "data")
WEIGHTS_DIR = os.path.join(SERVER_DIR, "weights")

BASE_FEATURES = [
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

INTERACTION_FEATURES = [
    "precip_x_soil_moisture",
    "precip_x_twi",
    "precip_x_neg_sar_delta",
    "soil_x_mndwi",
]

GEO_OUTPUT_COLUMNS = [
    "basin_id",
    "start_date",
    "end_date",
    "gpm_imerg_precip_mm",
    "s1_vv_drop_db",
    "s1_vv_pre_db",
    "s1_vv_post_db",
    "s2_mndwi_mean",
    "s2_ndvi_mean",
    "srtm_slope_deg",
    "twi",
    "hand_m",
    "soil_moisture_pct",
    "forest_loss_pct",
    "target_ffsi_0_1",
]

LAMBDA_GRID = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]


# ---------------------------------------------------------------------------
# 1. fetch-events
# ---------------------------------------------------------------------------
def cmd_fetch_events(args: argparse.Namespace) -> None:
    from server import gee_utils

    if not gee_utils._try_init_ee():
        raise RuntimeError("Google Earth Engine credentials are required for fetch-events.")

    import ee

    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    if args.base_csv and os.path.exists(args.base_csv):
        with open(args.base_csv, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                seen_ids.add(r["basin_id"].strip())

    gfd = ee.ImageCollection("GLOBAL_FLOOD_DB/MODIS_EVENTS/V1").filterDate(
        f"{args.min_year}-01-01", "2026-01-01"
    )
    meta = gfd.map(
        lambda img: ee.Feature(
            None,
            {
                "id": img.get("id"),
                "country": img.get("dfo_country"),
                "lon": img.get("dfo_centroid_x"),
                "lat": img.get("dfo_centroid_y"),
                "t_start": img.get("system:time_start"),
                "t_end": img.get("system:time_end"),
                "severity": img.get("dfo_severity"),
            },
        )
    ).getInfo()

    added = 0
    for feat in meta.get("features", []):
        if args.max_events > 0 and added >= args.max_events:
            break
        props = feat.get("properties") or {}
        lon_raw = props.get("lon")
        lat_raw = props.get("lat")
        t_start = props.get("t_start")
        t_end = props.get("t_end")
        if lon_raw is None or lat_raw is None or t_start is None or t_end is None:
            continue
        lon, lat = float(lon_raw), float(lat_raw)
        bid = f"gfd_{props.get('id', added)}"
        if bid in seen_ids:
            continue

        dt_b = datetime.fromtimestamp(float(t_start) / 1000.0, tz=timezone.utc)
        dt_e = datetime.fromtimestamp(float(t_end) / 1000.0, tz=timezone.utc)
        dt_e = min(dt_e, dt_b + timedelta(days=14))
        if dt_e <= dt_b:
            dt_e = dt_b + timedelta(days=7)

        sev = float(props.get("severity") or 1.5)
        target = round(min(0.95, max(0.65, 0.55 + (sev - 1.0) * 0.30)), 3)
        span = 0.45

        rows.append(
            {
                "basin_id": bid,
                "lon_min": round(lon - span, 3),
                "lat_min": round(lat - span, 3),
                "lon_max": round(lon + span, 3),
                "lat_max": round(lat + span, 3),
                "start_date": dt_b.strftime("%Y-%m-%d"),
                "end_date": dt_e.strftime("%Y-%m-%d"),
                "target_ffsi_0_1": target,
            }
        )
        seen_ids.add(bid)
        added += 1

        if args.add_controls:
            ctrl_id = f"{bid}_ctrl"
            if ctrl_id not in seen_ids:
                ctrl_start = dt_b - timedelta(days=60)
                ctrl_end = dt_e - timedelta(days=60)
                rows.append(
                    {
                        "basin_id": ctrl_id,
                        "lon_min": round(lon - span, 3),
                        "lat_min": round(lat - span, 3),
                        "lon_max": round(lon + span, 3),
                        "lat_max": round(lat + span, 3),
                        "start_date": ctrl_start.strftime("%Y-%m-%d"),
                        "end_date": ctrl_end.strftime("%Y-%m-%d"),
                        "target_ffsi_0_1": 0.08,
                    }
                )
                seen_ids.add(ctrl_id)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    fieldnames = [
        "basin_id",
        "lon_min",
        "lat_min",
        "lon_max",
        "lat_max",
        "start_date",
        "end_date",
        "target_ffsi_0_1",
    ]
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} events ({added} GFD events) to {args.out_csv}")


# ---------------------------------------------------------------------------
# 2. extract-features
# ---------------------------------------------------------------------------
def _extract_row_from_gee(row: Dict[str, str], scale_override: Optional[int] = None) -> Dict[str, Any]:
    import ee
    from server import gee_utils

    bbox = [
        float(row["lon_min"]),
        float(row["lat_min"]),
        float(row["lon_max"]),
        float(row["lat_max"]),
    ]
    scale = scale_override or gee_utils.compute_adaptive_scale(bbox[0], bbox[1], bbox[2], bbox[3])
    start_date = row["start_date"].strip()
    end_date = row["end_date"].strip()
    dt_start = datetime.fromisoformat(start_date)
    dt_end = datetime.fromisoformat(end_date)
    pre_start = (dt_start - timedelta(days=30)).strftime("%Y-%m-%d")
    pre_end = dt_start.strftime("%Y-%m-%d")
    w_start = (dt_start - timedelta(days=30)).strftime("%Y-%m-%d")
    w_end = (dt_end + timedelta(days=30)).strftime("%Y-%m-%d")

    aoi = ee.Geometry.Rectangle(bbox)

    s2_unfiltered = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)
    s2_cf_win = s2_unfiltered.filterDate(start_date, end_date).filter(
        ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 45)
    )
    s2_raw_win = s2_unfiltered.filterDate(start_date, end_date)
    s2_wide_win = s2_unfiltered.filterDate(w_start, w_end)
    s2_selected = ee.ImageCollection(
        ee.Algorithms.If(
            s2_cf_win.size().gt(0),
            s2_cf_win,
            ee.Algorithms.If(s2_raw_win.size().gt(0), s2_raw_win, s2_wide_win),
        )
    )
    s2_fallback = ee.Image.constant([0.0, 0.0, 0.0, 0.0]).rename(["B3", "B4", "B8", "B11"]).toFloat()
    s2_med = ee.Image(
        ee.Algorithms.If(
            s2_selected.size().gt(0),
            s2_selected.limit(5).median().select(["B3", "B4", "B8", "B11"]),
            s2_fallback,
        )
    )
    mndwi = s2_med.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    ndvi = s2_med.normalizedDifference(["B8", "B4"]).rename("NDVI")

    s1_all = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .select("VV")
    )
    s1_pre_win = s1_all.filterDate(pre_start, pre_end)
    s1_post_win = s1_all.filterDate(start_date, end_date)
    s1_pre_sel = ee.ImageCollection(ee.Algorithms.If(s1_pre_win.size().gt(0), s1_pre_win, s1_all))
    s1_post_sel = ee.ImageCollection(ee.Algorithms.If(s1_post_win.size().gt(0), s1_post_win, s1_all))

    imerg = (
        ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .select("precipitation")
        .sum()
        .multiply(0.5)
    )
    slope_img = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
    era5 = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .select("volumetric_soil_water_layer_1")
        .mean()
    )
    hansen = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("loss")

    batched = (
        ee.Dictionary(
            {
                "mndwi": mndwi.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=scale, bestEffort=True, maxPixels=1e7
                ).get("MNDWI"),
                "ndvi": ndvi.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=scale, bestEffort=True, maxPixels=1e7
                ).get("NDVI"),
                "vv_pre": s1_pre_sel.limit(6)
                .median()
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=aoi, scale=scale, bestEffort=True, maxPixels=1e7)
                .get("VV"),
                "vv_post": s1_post_sel.limit(6)
                .median()
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=aoi, scale=scale, bestEffort=True, maxPixels=1e7)
                .get("VV"),
                "precip": imerg.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=10000, bestEffort=True, maxPixels=1e6
                ).get("precipitation"),
                "slope": slope_img.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=scale, bestEffort=True, maxPixels=1e6
                ).get("slope"),
                "vsw": era5.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=10000, bestEffort=True, maxPixels=1e6
                ).get("volumetric_soil_water_layer_1"),
                "loss": hansen.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=scale, bestEffort=True, maxPixels=1e6
                ).get("loss"),
            }
        ).getInfo()
        or {}
    )

    mndwi_val = float(batched.get("mndwi") or 0.0)
    ndvi_val = float(batched.get("ndvi") or 0.0)
    vv_pre = float(batched.get("vv_pre") if batched.get("vv_pre") is not None else -12.0)
    vv_post = float(batched.get("vv_post") if batched.get("vv_post") is not None else vv_pre)
    vv_delta = float(np.clip(vv_post - vv_pre, -15.0, 15.0))
    precip_mm = float(batched.get("precip") or 0.0)
    slope_deg = float(batched.get("slope") if batched.get("slope") is not None else 5.0)
    twi = float(np.clip(15.5 - slope_deg * 0.28, 4.0, 17.5))
    hand_m = float(np.clip(8.0 - (twi / 18.0) * 6.5, 0.2, 12.0))
    vsw = float(batched.get("vsw") if batched.get("vsw") is not None else 0.22)
    sm_pct = float(np.clip((vsw / 0.45) * 100.0, 5.0, 98.0))
    forest_loss_pct = float(np.clip(float(batched.get("loss") or 0.0) * 100.0 * 1.8, 0.0, 85.0))

    target_key = "target_ffsi_0_1" if "target_ffsi_0_1" in row else "target_flood_risk"
    return {
        "basin_id": row["basin_id"].strip(),
        "start_date": start_date,
        "end_date": end_date,
        "gpm_imerg_precip_mm": round(precip_mm, 2),
        "s1_vv_drop_db": round(vv_delta, 3),
        "s1_vv_pre_db": round(vv_pre, 3),
        "s1_vv_post_db": round(vv_post, 3),
        "s2_mndwi_mean": round(mndwi_val, 4),
        "s2_ndvi_mean": round(ndvi_val, 4),
        "srtm_slope_deg": round(slope_deg, 2),
        "twi": round(twi, 2),
        "hand_m": round(hand_m, 2),
        "soil_moisture_pct": round(sm_pct, 2),
        "forest_loss_pct": round(forest_loss_pct, 2),
        "target_ffsi_0_1": round(float(row[target_key]), 4),
    }


def cmd_extract_features(args: argparse.Namespace) -> None:
    from server import gee_utils

    if not gee_utils._try_init_ee():
        raise RuntimeError(
            "Google Earth Engine is not initialized. Set GEE_CREDENTIALS_PATH or GEE_SERVICE_ACCOUNT_JSON first."
        )

    with open(args.events_csv, "r", encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f))

    done_ids = set()
    file_exists = os.path.exists(args.out_csv) and os.path.getsize(args.out_csv) > 0
    if file_exists:
        with open(args.out_csv, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("basin_id"):
                    done_ids.add(r["basin_id"].strip())

    pending = [r for r in events if r.get("basin_id", "").strip() not in done_ids]
    if args.limit and args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"Events total={len(events)} | already_extracted={len(done_ids)} | pending={len(pending)}",
        flush=True,
    )

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    mode = "a" if file_exists else "w"
    written = 0
    with open(args.out_csv, mode, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GEO_OUTPUT_COLUMNS)
        if not file_exists:
            writer.writeheader()
            f.flush()

        for i, row in enumerate(pending, 1):
            t0 = time.perf_counter()
            try:
                rec = _extract_row_from_gee(row, scale_override=args.scale)
                writer.writerow(rec)
                f.flush()
                written += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"[{i:03d}/{len(pending)}] {rec['basin_id']:24s} "
                    f"P={rec['gpm_imerg_precip_mm']:6.1f}mm dVV={rec['s1_vv_drop_db']:+6.2f}dB "
                    f"SM={rec['soil_moisture_pct']:5.1f}% ({dt_ms:.0f}ms)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[{i:03d}/{len(pending)}] SKIP {row.get('basin_id')}: {exc}", flush=True)

    print(f"Extracted {written} new rows -> {args.out_csv}")


# ---------------------------------------------------------------------------
# 3. prep-chips
# ---------------------------------------------------------------------------
def cmd_prep_chips(args: argparse.Namespace) -> None:
    try:
        import rasterio
    except ImportError as exc:
        raise RuntimeError(
            "rasterio is required for prep-chips. Install via: pip install -r server/requirements-train.txt"
        ) from exc
    from PIL import Image

    s1_dir = os.path.join(args.raw_dir, "S1Hand")
    s2_dir = os.path.join(args.raw_dir, "S2Hand")
    lbl_dir = os.path.join(args.raw_dir, "LabelHand")
    for d in (s1_dir, s2_dir, lbl_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Expected Sen1Floods11 directory not found: {d}")

    os.makedirs(args.out_dir, exist_ok=True)
    s1_files = sorted(f for f in os.listdir(s1_dir) if f.endswith(".tif"))
    converted = 0
    skipped = 0

    for fname in s1_files:
        # Sen1Floods11 naming: <Region>_<ID>_S1Hand.tif -> _S2Hand.tif / _LabelHand.tif
        chip_id = fname.replace("_S1Hand.tif", "").replace(".tif", "")
        s2_path = os.path.join(s2_dir, f"{chip_id}_S2Hand.tif")
        lbl_path = os.path.join(lbl_dir, f"{chip_id}_LabelHand.tif")
        if not (os.path.exists(s2_path) and os.path.exists(lbl_path)):
            continue

        chip_out = os.path.join(args.out_dir, chip_id)
        if args.skip_existing and os.path.exists(os.path.join(chip_out, "mask.npy")):
            skipped += 1
            continue

        with rasterio.open(os.path.join(s1_dir, fname)) as src:
            s1 = src.read().astype(np.float32)  # (C, H, W)
        with rasterio.open(s2_path) as src:
            s2 = src.read().astype(np.float32)
        with rasterio.open(lbl_path) as src:
            lbl = src.read(1).astype(np.int8)  # preserve -1 nodata, 0 non-water, 1 water

        # Normalize S1 VV/VH (dB -> [0, 1]) and S2 (reflectance/10000 -> [0, 1])
        vv = np.clip((np.nan_to_num(s1[0], nan=-15.0) + 30.0) / 30.0, 0.0, 1.0)
        vh = np.clip((np.nan_to_num(s1[1] if s1.shape[0] > 1 else s1[0], nan=-20.0) + 35.0) / 35.0, 0.0, 1.0)
        b3 = np.clip(np.nan_to_num(s2[2] if s2.shape[0] > 2 else s2[0], nan=0.0) / 4000.0, 0.0, 1.0)
        b4 = np.clip(np.nan_to_num(s2[3] if s2.shape[0] > 3 else s2[0], nan=0.0) / 4000.0, 0.0, 1.0)
        b8 = np.clip(np.nan_to_num(s2[7] if s2.shape[0] > 7 else s2[0], nan=0.0) / 4000.0, 0.0, 1.0)
        b11 = np.clip(np.nan_to_num(s2[11] if s2.shape[0] > 11 else s2[-1], nan=0.0) / 4000.0, 0.0, 1.0)

        mndwi = np.clip(((b3 - b11) / (b3 + b11 + 1e-6) + 1.0) * 0.5, 0.0, 1.0)
        pre = np.stack([b4, b3, vv], axis=-1).astype(np.float32)
        post = np.stack([vv, vh, mndwi], axis=-1).astype(np.float32)

        size = int(args.size)
        if pre.shape[0] != size or pre.shape[1] != size:
            pre = np.stack(
                [np.array(Image.fromarray(pre[..., c]).resize((size, size), Image.BILINEAR)) for c in range(3)],
                axis=-1,
            ).astype(np.float32)
            post = np.stack(
                [np.array(Image.fromarray(post[..., c]).resize((size, size), Image.BILINEAR)) for c in range(3)],
                axis=-1,
            ).astype(np.float32)
            lbl = np.array(Image.fromarray(lbl).resize((size, size), Image.NEAREST), dtype=np.int8)

        os.makedirs(chip_out, exist_ok=True)
        np.save(os.path.join(chip_out, "pre.npy"), pre)
        np.save(os.path.join(chip_out, "post.npy"), post)
        np.save(os.path.join(chip_out, "mask.npy"), lbl[..., np.newaxis].astype(np.int8))
        converted += 1

    print(f"Prepared {converted} chips (skipped {skipped}) in {args.out_dir}")


# ---------------------------------------------------------------------------
# 4. train-geo
# ---------------------------------------------------------------------------
def add_interactions(X_base: np.ndarray) -> np.ndarray:
    idx = {name: i for i, name in enumerate(BASE_FEATURES)}
    p = X_base[:, idx["gpm_imerg_precip_mm"]]
    sm = X_base[:, idx["soil_moisture_pct"]]
    twi = X_base[:, idx["twi"]]
    dvv = X_base[:, idx["s1_vv_drop_db"]]
    mndwi = X_base[:, idx["s2_mndwi_mean"]]
    inter = np.column_stack(
        [
            p * sm / 100.0,
            p * twi / 18.0,
            p * np.maximum(0.0, -dvv),
            sm * mndwi / 100.0,
        ]
    )
    return np.hstack([X_base, inter])


def load_geolocated_rows(csv_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    X_rows: List[List[float]] = []
    y_vals: List[float] = []
    basins: List[str] = []

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = set(BASE_FEATURES) | {"basin_id", "target_ffsi_0_1"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required geolocated columns: {sorted(missing)}")

        for row in reader:
            X_rows.append([float(row[c]) for c in BASE_FEATURES])
            y_vals.append(float(row["target_ffsi_0_1"]))
            basins.append(row["basin_id"].strip())

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_vals, dtype=np.float64), basins


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> Tuple[float, np.ndarray]:
    Xb = np.hstack([np.ones((len(X), 1)), X])
    reg = lam * np.eye(Xb.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
    return float(w[0]), w[1:]


def _canonical_basin_group(basin_id: str) -> str:
    """Strip _ctrl suffix so flood/control pairs sharing a bbox stay in the same spatial CV fold."""
    bid = basin_id.strip()
    return bid[:-5] if bid.endswith("_ctrl") else bid


def _update_weights_manifest(updates: Dict[str, Any]) -> None:
    manifest_path = os.path.join(WEIGHTS_DIR, "weights_manifest.json")
    manifest: Dict[str, Any] = {}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}
    manifest.update(updates)
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def compute_oof_predictions(
    X: np.ndarray, y: np.ndarray, basins: List[str], lam: float, standardize: bool = True
) -> Tuple[np.ndarray, Dict[str, float]]:
    canon = [_canonical_basin_group(b) for b in basins]
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, b in enumerate(canon):
        groups[b].append(idx)
    if len(groups) < 2:
        raise ValueError("Spatial block CV requires at least 2 distinct basin_id groups.")

    oof = np.zeros_like(y)
    for held_out, test_idx in groups.items():
        train_idx = [i for i in range(len(y)) if canon[i] != held_out]
        X_tr, X_te = X[train_idx], X[test_idx]
        if standardize:
            mu = np.mean(X_tr, axis=0)
            sd = np.std(X_tr, axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            X_tr = (X_tr - mu) / sd
            X_te = (X_te - mu) / sd
        b, w = fit_ridge(X_tr, y[train_idx], lam=lam)
        oof[test_idx] = b + X_te @ w

    rmse = float(np.sqrt(np.mean((y - oof) ** 2)))
    mae = float(np.mean(np.abs(y - oof)))
    r2 = float(1.0 - np.sum((y - oof) ** 2) / (np.sum((y - np.mean(y)) ** 2) + 1e-12))
    metrics = {"spatial_cv_rmse": round(rmse, 5), "spatial_cv_mae": round(mae, 5), "spatial_cv_r2": round(r2, 4)}
    return oof, metrics


def spatial_cv_eval(
    X: np.ndarray, y: np.ndarray, basins: List[str], lam: float, standardize: bool = True
) -> Dict[str, float]:
    _, metrics = compute_oof_predictions(X, y, basins, lam=lam, standardize=standardize)
    return metrics


def tune_lambda(
    X: np.ndarray, y: np.ndarray, basins: List[str], standardize: bool
) -> Tuple[float, Dict[str, float]]:
    best_lam = LAMBDA_GRID[0]
    best_metrics = None
    for lam in LAMBDA_GRID:
        m = spatial_cv_eval(X, y, basins, lam=lam, standardize=standardize)
        if best_metrics is None or m["spatial_cv_rmse"] < best_metrics["spatial_cv_rmse"]:
            best_lam, best_metrics = lam, m
    return best_lam, best_metrics or {}


def _eval_lightgbm_spatial_cv(X: np.ndarray, y: np.ndarray, basins: List[str]) -> Optional[Dict[str, float]]:
    try:
        import lightgbm as lgb
    except ImportError:
        print("LightGBM not installed; skipping --compare-gbm benchmark.")
        return None

    canon = [_canonical_basin_group(b) for b in basins]
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, b in enumerate(canon):
        groups[b].append(idx)

    oof = np.zeros_like(y)
    for held_out, test_idx in groups.items():
        train_idx = [i for i in range(len(y)) if canon[i] != held_out]
        model = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=max(3, len(train_idx) // 15),
            subsample=0.8,
            random_state=42,
            verbose=-1,
        )
        model.fit(X[train_idx], y[train_idx])
        oof[test_idx] = model.predict(X[test_idx])

    rmse = float(np.sqrt(np.mean((y - oof) ** 2)))
    mae = float(np.mean(np.abs(y - oof)))
    r2 = float(1.0 - np.sum((y - oof) ** 2) / (np.sum((y - np.mean(y)) ** 2) + 1e-12))
    return {"spatial_cv_rmse": round(rmse, 5), "spatial_cv_mae": round(mae, 5), "spatial_cv_r2": round(r2, 4)}


def cmd_train_geo(args: argparse.Namespace) -> None:
    X_base, y, basins = load_geolocated_rows(args.csv)
    X_inter = add_interactions(X_base)

    m_plain = spatial_cv_eval(X_base, y, basins, lam=1e-2, standardize=False)
    lam_std, m_std = tune_lambda(X_base, y, basins, standardize=True)
    lam_int, m_int = tune_lambda(X_inter, y, basins, standardize=True)

    print(f"Plain Ridge (raw, lam=0.01)              : {m_plain}")
    print(f"Standardized Ridge (lam={lam_std:<5})           : {m_std}")
    print(f"Standardized Ridge + Inter (lam={lam_int:<5})   : {m_int}")

    comparison: Dict[str, Any] = {
        "plain_ridge": m_plain,
        "standardized_ridge": {"lambda": lam_std, **m_std},
        "standardized_ridge_interactions": {"lambda": lam_int, **m_int},
    }
    if args.compare_gbm:
        m_lgb = _eval_lightgbm_spatial_cv(X_inter, y, basins)
        if m_lgb is not None:
            print(f"LightGBM + Interactions                  : {m_lgb}")
            comparison["lightgbm_interactions"] = m_lgb

    candidates = [
        ("Standardized Ridge", X_base, BASE_FEATURES, lam_std, m_std),
        ("Standardized Ridge + Interactions", X_inter, BASE_FEATURES + INTERACTION_FEATURES, lam_int, m_int),
    ]
    best_name, X_best, feat_names, best_lam, best_cv = min(
        candidates, key=lambda c: c[4]["spatial_cv_rmse"]
    )

    mu = np.mean(X_best, axis=0)
    sd = np.std(X_best, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_scaled = (X_best - mu) / sd
    intercept, coefs = fit_ridge(X_scaled, y, lam=best_lam)

    payload = {
        "model_type": f"Geolocated {best_name} (Spatial Block CV)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "source_csv": os.path.basename(args.csv),
        "n_samples": int(len(y)),
        "n_basins": int(len({_canonical_basin_group(b) for b in basins})),
        "standardized": True,
        "uses_interactions": best_name.endswith("Interactions"),
        "best_lambda": best_lam,
        "feature_names": feat_names,
        "feature_means": {feat_names[i]: round(float(mu[i]), 6) for i in range(len(feat_names))},
        "feature_stds": {feat_names[i]: round(float(sd[i]), 6) for i in range(len(feat_names))},
        "intercept": round(intercept, 6),
        "weights": {feat_names[i]: round(float(coefs[i]), 6) for i in range(len(feat_names))},
        "validation_metrics": best_cv,
        "comparison": comparison,
        "status": "trained_geolocated_upgraded",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _update_weights_manifest({
        "geo_ridge_model": os.path.basename(args.out),
        "geo_model_source_csv": os.path.basename(args.csv),
        "geo_model_n_samples": int(len(y)),
        "geo_model_uses_interactions": bool(best_name.endswith("Interactions")),
        "geo_model_cv_metrics": best_cv,
    })
    print(f"SELECTED: {best_name} (lam={best_lam}) -> {args.out} | CV={best_cv}")


# ---------------------------------------------------------------------------
# 5. train-unet (masked Dice + BCE, country-grouped split, streaming tf.data)
# ---------------------------------------------------------------------------
def masked_bce_dice_loss(y_true, y_pred):
    """
    Binary Cross-Entropy + Soft Dice loss ignoring Sen1Floods11 `-1` nodata pixels.
    """
    import tensorflow as tf

    y_true_f = tf.cast(y_true, tf.float32)
    y_pred_f = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-6, 1.0 - 1e-6)
    valid = tf.cast(tf.greater_equal(y_true_f, 0.0), tf.float32)
    yt_clean = tf.where(valid > 0.5, y_true_f, tf.zeros_like(y_true_f))

    bce_elem = -(yt_clean * tf.math.log(y_pred_f) + (1.0 - yt_clean) * tf.math.log(1.0 - y_pred_f))
    bce = tf.reduce_sum(bce_elem * valid) / (tf.reduce_sum(valid) + 1e-6)

    yt_masked = yt_clean * valid
    yp_masked = y_pred_f * valid
    inter = tf.reduce_sum(yt_masked * yp_masked)
    dice_loss = 1.0 - (2.0 * inter + 1.0) / (tf.reduce_sum(yt_masked) + tf.reduce_sum(yp_masked) + 1.0)
    return bce + dice_loss


def masked_iou_metric(y_true, y_pred):
    import tensorflow as tf

    y_true_f = tf.cast(y_true, tf.float32)
    valid = tf.cast(tf.greater_equal(y_true_f, 0.0), tf.float32)
    yt = tf.cast(tf.greater_equal(y_true_f, 0.5), tf.float32) * valid
    yp = tf.cast(tf.greater_equal(tf.cast(y_pred, tf.float32), 0.5), tf.float32) * valid
    inter = tf.reduce_sum(yt * yp)
    union = tf.reduce_sum(yt) + tf.reduce_sum(yp) - inter
    return (inter + 1e-6) / (union + 1e-6)


def compute_masked_segmentation_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    valid = y_true >= 0.0
    yt = (y_true >= 0.5) & valid
    yp = (y_prob >= threshold) & valid
    tp = float(np.sum(yt & yp))
    fp = float(np.sum((~yt) & valid & yp))
    fn = float(np.sum(yt & (~yp)))
    iou = tp / (tp + fp + fn + 1e-8)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    return {
        "iou": round(iou, 4),
        "dice_f1": round(dice, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "threshold": round(float(threshold), 2),
    }


def _discover_chip_ids(data_dir: str) -> List[str]:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Chip dataset directory not found: {data_dir}")
    chip_ids = sorted(
        d
        for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
        and os.path.exists(os.path.join(data_dir, d, "pre.npy"))
        and os.path.exists(os.path.join(data_dir, d, "post.npy"))
        and os.path.exists(os.path.join(data_dir, d, "mask.npy"))
    )
    if len(chip_ids) < 3:
        raise ValueError(f"Found only {len(chip_ids)} valid chips in {data_dir}; need at least 3.")
    return chip_ids


def _country_grouped_split(
    chip_ids: Sequence[str], seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    for cid in chip_ids:
        prefix = cid.split("_")[0]
        groups[prefix].append(cid)

    rng = np.random.default_rng(seed)
    group_names = sorted(groups.keys())
    rng.shuffle(group_names)

    n = len(chip_ids)
    train_ids: List[str] = []
    val_ids: List[str] = []
    test_ids: List[str] = []

    if len(group_names) >= 3:
        for g in group_names:
            cids = groups[g]
            if len(train_ids) < 0.70 * n:
                train_ids.extend(cids)
            elif len(val_ids) < 0.15 * n:
                val_ids.extend(cids)
            else:
                test_ids.extend(cids)
    else:
        shuffled = list(chip_ids)
        rng.shuffle(shuffled)
        n_tr = max(1, int(0.70 * n))
        n_va = max(1, int(0.15 * n))
        train_ids = shuffled[:n_tr]
        val_ids = shuffled[n_tr : n_tr + n_va]
        test_ids = shuffled[n_tr + n_va :]

    if not val_ids:
        val_ids = [train_ids.pop()]
    if not test_ids:
        test_ids = list(val_ids)
    return train_ids, val_ids, test_ids


def _load_single_chip(data_dir: str, chip_id: str, target_size: int) -> Tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    cdir = os.path.join(data_dir, chip_id)
    pre = np.load(os.path.join(cdir, "pre.npy")).astype(np.float32)
    post = np.load(os.path.join(cdir, "post.npy")).astype(np.float32)
    mask = np.load(os.path.join(cdir, "mask.npy")).astype(np.float32)
    if mask.ndim == 2:
        mask = mask[..., np.newaxis]

    if pre.shape[0] != target_size or pre.shape[1] != target_size:
        pre = np.stack(
            [np.array(Image.fromarray(pre[..., c]).resize((target_size, target_size), Image.BILINEAR)) for c in range(pre.shape[-1])],
            axis=-1,
        ).astype(np.float32)
        post = np.stack(
            [np.array(Image.fromarray(post[..., c]).resize((target_size, target_size), Image.BILINEAR)) for c in range(post.shape[-1])],
            axis=-1,
        ).astype(np.float32)
        m2d = np.array(Image.fromarray(mask[..., 0]).resize((target_size, target_size), Image.NEAREST), dtype=np.float32)
        mask = m2d[..., np.newaxis]

    return np.stack([pre, post], axis=0).astype(np.float32), mask.astype(np.float32)


def cmd_train_unet(args: argparse.Namespace) -> None:
    import tensorflow as tf
    from server.model import build_lightweight_spatiotemporal_unet, build_spatiotemporal_unet

    chip_ids = _discover_chip_ids(args.data_dir)
    train_ids, val_ids, test_ids = _country_grouped_split(chip_ids, seed=args.seed)
    target_size = 128 if args.arch == "compact" else 256
    sample_x, _ = _load_single_chip(args.data_dir, chip_ids[0], target_size)
    bands = int(sample_x.shape[-1])
    time_steps = int(sample_x.shape[0])

    def make_dataset(ids: Sequence[str], augment: bool) -> tf.data.Dataset:
        def gen():
            rng = np.random.default_rng(args.seed)
            order = list(ids)
            if augment:
                rng.shuffle(order)
            for cid in order:
                x, y = _load_single_chip(args.data_dir, cid, target_size)
                if augment:
                    if rng.random() > 0.5:
                        x = x[:, :, ::-1, :]
                        y = y[:, ::-1, :]
                    if rng.random() > 0.5:
                        x = x[:, ::-1, :, :]
                        y = y[::-1, :, :]
                    k = int(rng.integers(0, 4))
                    if k:
                        x = np.rot90(x, k=k, axes=(1, 2))
                        y = np.rot90(y, k=k, axes=(0, 1))
                yield x.copy(), y.copy()

        sig = (
            tf.TensorSpec(shape=(time_steps, target_size, target_size, bands), dtype=tf.float32),
            tf.TensorSpec(shape=(target_size, target_size, 1), dtype=tf.float32),
        )
        ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
        return ds.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(train_ids, augment=True)
    val_ds = make_dataset(val_ids, augment=False)
    test_ds = make_dataset(test_ids, augment=False)

    if args.arch == "compact":
        model = build_lightweight_spatiotemporal_unet(input_size=target_size, bands=bands, time_steps=time_steps)
    else:
        model = build_spatiotemporal_unet(input_size=target_size, bands=bands, time_steps=time_steps)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4 if args.arch == "full" else 3e-4),
        loss=masked_bce_dice_loss,
        metrics=[masked_iou_metric],
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            args.out,
            monitor="val_masked_iou_metric",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_masked_iou_metric",
            mode="max",
            patience=6,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        ),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Optimize binary classification threshold on the validation split prior to held-out test evaluation
    val_y = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
    val_p = model.predict(val_ds, verbose=0)
    best_thresh = max(
        np.arange(0.25, 0.76, 0.05),
        key=lambda t: compute_masked_segmentation_metrics(val_y, val_p, float(t))["dice_f1"],
    )

    test_y = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    test_p = model.predict(test_ds, verbose=0)
    metrics = compute_masked_segmentation_metrics(test_y, test_p, threshold=float(best_thresh))
    metrics.update(
        {
            "arch": args.arch,
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            "n_test": len(test_ids),
        }
    )

    model.save_weights(args.out)
    manifest_path = os.path.join(WEIGHTS_DIR, "weights_manifest.json")
    manifest: Dict[str, Any] = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest["unet_flood_weights"] = os.path.basename(args.out)
    manifest["unet_trained_at"] = datetime.now(timezone.utc).isoformat()
    manifest["n_chips_total"] = len(chip_ids)
    manifest["validation_metrics"] = metrics
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved {args.out} | held-out test metrics: {metrics}")


# ---------------------------------------------------------------------------
# 6. export-tflite
# ---------------------------------------------------------------------------
def cmd_export_tflite(args: argparse.Namespace) -> None:
    if not os.path.exists(args.weights):
        raise FileNotFoundError(
            f"Trained U-Net weights file not found: {args.weights}. Train weights before exporting TFLite."
        )

    import tensorflow as tf
    from server.model import build_lightweight_spatiotemporal_unet, build_spatiotemporal_unet

    input_size = 128 if args.arch == "compact" else 256
    if args.arch == "compact":
        model = build_lightweight_spatiotemporal_unet(input_size=input_size, bands=3, time_steps=2)
    else:
        model = build_spatiotemporal_unet(input_size=input_size, bands=3, time_steps=2)

    model.load_weights(args.weights)
    print(f"Loaded weights from {args.weights} ({model.count_params():,} params)")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if args.quant == "fp16":
        converter.target_spec.supported_types = [tf.float16]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter._experimental_lower_tensor_list_ops = False

    tflite_model = converter.convert()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(tflite_model)

    # Verify single-sample numerical parity between Keras and TFLite; skip if the runtime lacks Flex delegate support
    try:
        sample = np.random.default_rng(0).random((1, 2, input_size, input_size, 3), dtype=np.float32)
        keras_out = model.predict(sample, verbose=0)

        interp = tf.lite.Interpreter(model_content=tflite_model)
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        interp.set_tensor(in_det["index"], sample)
        interp.invoke()
        tflite_out = interp.get_tensor(out_det["index"])
        max_diff = float(np.max(np.abs(keras_out - tflite_out)))
        parity_note = f"Keras parity max_abs_diff={max_diff:.6f}"
    except RuntimeError as exc:
        parity_note = f"parity check skipped (local interpreter lacks Flex delegate: {exc.__class__.__name__})"

    print(
        f"Saved TFLite ({args.quant}): {args.out} ({os.path.getsize(args.out):,} bytes) | {parity_note}"
    )


# ---------------------------------------------------------------------------
# 7. calibrate
# ---------------------------------------------------------------------------
def compute_roc_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = scores >= threshold
    tp = int(np.sum(preds & (labels == 1)))
    fp = int(np.sum(preds & (labels == 0)))
    fn = int(np.sum((~preds) & (labels == 1)))
    tn = int(np.sum((~preds) & (labels == 0)))
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * prec * tpr) / (prec + tpr) if (prec + tpr) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 2),
        "tpr": round(tpr, 4),
        "fpr": round(fpr, 4),
        "youden_j": round(tpr - fpr, 4),
        "precision": round(prec, 4),
        "recall": round(tpr, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def calibrate_thresholds(scores: np.ndarray, labels: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
    grid = np.linspace(10.0, 95.0, 171)
    best = max(
        (compute_roc_metrics(scores, labels, float(t)) for t in grid),
        key=lambda m: (m["youden_j"], m["f1"]),
    )
    warning_t = best["threshold"]
    watch_t = round(max(20.0, warning_t - 15.0), 1)
    emergency_t = round(min(92.0, warning_t + 18.0), 1)
    bands = {
        "watch_min_ffsi": watch_t,
        "warning_min_ffsi": warning_t,
        "emergency_min_ffsi": emergency_t,
    }
    return bands, best


def cmd_calibrate(args: argparse.Namespace) -> None:
    scores_list: List[float] = []
    labels_list: List[int] = []
    calibration_mode = "pre_scored_csv"
    uses_interactions: Optional[bool] = None
    best_lam: Optional[float] = None
    with open(args.csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])

    if "predicted_ffsi" in fields and "is_emergency" in fields:
        with open(args.csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                scores_list.append(float(row["predicted_ffsi"]))
                labels_list.append(int(float(row["is_emergency"])))
        scores = np.asarray(scores_list, dtype=np.float64)
        labels = np.asarray(labels_list, dtype=np.int64)
    elif set(BASE_FEATURES).issubset(fields) and "basin_id" in fields and "target_ffsi_0_1" in fields:
        calibration_mode = "out_of_fold_spatial_block_cv"
        X_base, y, basins = load_geolocated_rows(args.csv)
        X_inter = add_interactions(X_base)
        lam_std, m_std = tune_lambda(X_base, y, basins, standardize=True)
        lam_int, m_int = tune_lambda(X_inter, y, basins, standardize=True)
        if m_int["spatial_cv_rmse"] < m_std["spatial_cv_rmse"]:
            X_sel, best_lam, uses_interactions = X_inter, lam_int, True
        else:
            X_sel, best_lam, uses_interactions = X_base, lam_std, False
        oof, _ = compute_oof_predictions(X_sel, y, basins, lam=best_lam, standardize=True)
        scores = np.clip(oof * 100.0, 5.0, 98.0)
        labels = (y >= 0.50).astype(np.int64)
    elif "target_ffsi_0_1" in fields:
        with open(args.csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                val = float(row["target_ffsi_0_1"])
                scores_list.append(val * 100.0)
                labels_list.append(1 if val >= 0.50 else 0)
        scores = np.asarray(scores_list, dtype=np.float64)
        labels = np.asarray(labels_list, dtype=np.int64)
    else:
        raise ValueError("CSV must contain (predicted_ffsi, is_emergency), geolocated features, or target_ffsi_0_1.")

    bands, best = calibrate_thresholds(scores, labels)

    payload: Dict[str, Any] = {
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "source_csv": os.path.basename(args.csv),
        "calibration_mode": calibration_mode,
        "uses_interactions": uses_interactions,
        "best_lambda": best_lam,
        "n_events": int(len(labels)),
        "n_emergencies": int(np.sum(labels == 1)),
        "thresholds": bands,
        "optimal_operating_point": best,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _update_weights_manifest({
        "alert_thresholds": os.path.basename(args.out),
        "alert_thresholds_source_csv": os.path.basename(args.csv),
        "alert_thresholds_uses_interactions": uses_interactions,
    })
    print(f"Saved calibrated thresholds ({calibration_mode}) to {args.out}: {bands} | J={best['youden_j']} F1={best['f1']}")


# ---------------------------------------------------------------------------
# 8. all (DAG runner)
# ---------------------------------------------------------------------------
def cmd_all(args: argparse.Namespace) -> None:
    events_csv = args.events_csv
    features_csv = args.features_csv
    geo_out = os.path.join(WEIGHTS_DIR, "flood_risk_geo_model.json")
    thresh_out = os.path.join(WEIGHTS_DIR, "alert_thresholds.json")

    if not (args.skip_existing and os.path.exists(events_csv)):
        cmd_fetch_events(
            argparse.Namespace(
                base_csv=args.base_csv,
                out_csv=events_csv,
                min_year=args.min_year,
                max_events=args.max_events,
                add_controls=True,
            )
        )
    if not (args.skip_existing and os.path.exists(features_csv)):
        cmd_extract_features(
            argparse.Namespace(
                events_csv=events_csv,
                out_csv=features_csv,
                limit=0,
                scale=None,
            )
        )
    if not (args.skip_existing and os.path.exists(geo_out)):
        cmd_train_geo(argparse.Namespace(csv=features_csv, out=geo_out, compare_gbm=args.compare_gbm))

    if not (args.skip_existing and os.path.exists(thresh_out)):
        cmd_calibrate(argparse.Namespace(csv=features_csv, out=thresh_out))

    if args.with_unet:
        unet_out = os.path.join(WEIGHTS_DIR, "unet_flood.weights.h5")
        tflite_out = os.path.join(WEIGHTS_DIR, "unet_flood_compact_fp16.tflite")
        if not (args.skip_existing and os.path.exists(unet_out)):
            cmd_train_unet(
                argparse.Namespace(
                    data_dir=args.chips_dir,
                    arch="compact",
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    out=unet_out,
                    seed=42,
                )
            )
        if not (args.skip_existing and os.path.exists(tflite_out)):
            cmd_export_tflite(
                argparse.Namespace(
                    weights=unet_out,
                    arch="compact",
                    out=tflite_out,
                    quant="fp16",
                )
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m server.train",
        description="EcoPulse Unified Training & Data Pipeline CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-events", help="Fetch GFD flood events (+ optional pre-storm controls)")
    p_fetch.add_argument("--base-csv", default=os.path.join(DATA_DIR, "events_30basins.csv"))
    p_fetch.add_argument("--out-csv", default=os.path.join(DATA_DIR, "gfd_events.csv"))
    p_fetch.add_argument("--min-year", type=int, default=2016)
    p_fetch.add_argument("--max-events", type=int, default=500)
    p_fetch.add_argument("--add-controls", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch_events)

    p_ext = sub.add_parser("extract-features", help="Extract batched GEE covariates with checkpoint/resume")
    p_ext.add_argument("--events-csv", required=True)
    p_ext.add_argument("--out-csv", default=os.path.join(DATA_DIR, "geo_features.csv"))
    p_ext.add_argument("--limit", type=int, default=0)
    p_ext.add_argument("--scale", type=int, default=None)
    p_ext.set_defaults(func=cmd_extract_features)

    p_prep = sub.add_parser("prep-chips", help="Convert Sen1Floods11 GeoTIFFs into .npy chip directories")
    p_prep.add_argument("--raw-dir", required=True)
    p_prep.add_argument("--out-dir", default=os.path.join(DATA_DIR, "sen1floods11_npy"))
    p_prep.add_argument("--size", type=int, default=256)
    p_prep.add_argument("--skip-existing", action="store_true", default=True)
    p_prep.set_defaults(func=cmd_prep_chips)

    p_geo = sub.add_parser("train-geo", help="Train Standardized Ridge (+Interactions) with spatial block CV")
    p_geo.add_argument("--csv", default=os.path.join(DATA_DIR, "geo_features.csv"))
    p_geo.add_argument("--out", default=os.path.join(WEIGHTS_DIR, "flood_risk_geo_model.json"))
    p_geo.add_argument("--compare-gbm", action="store_true")
    p_geo.set_defaults(func=cmd_train_geo)

    p_unet = sub.add_parser("train-unet", help="Train bi-temporal Flood U-Net with masked Dice+BCE loss")
    p_unet.add_argument("--data-dir", required=True)
    p_unet.add_argument("--arch", choices=["compact", "full"], default="compact")
    p_unet.add_argument("--epochs", type=int, default=30)
    p_unet.add_argument("--batch-size", type=int, default=4)
    p_unet.add_argument("--out", default=os.path.join(WEIGHTS_DIR, "unet_flood.weights.h5"))
    p_unet.add_argument("--seed", type=int, default=42)
    p_unet.set_defaults(func=cmd_train_unet)

    p_tfl = sub.add_parser("export-tflite", help="Load trained U-Net weights and export TFLite model")
    p_tfl.add_argument("--weights", default=os.path.join(WEIGHTS_DIR, "unet_flood.weights.h5"))
    p_tfl.add_argument("--arch", choices=["compact", "full"], default="compact")
    p_tfl.add_argument("--out", default=os.path.join(WEIGHTS_DIR, "unet_flood_compact_fp16.tflite"))
    p_tfl.add_argument("--quant", choices=["fp16", "none"], default="fp16")
    p_tfl.set_defaults(func=cmd_export_tflite)

    p_cal = sub.add_parser("calibrate", help="Calibrate Watch/Warning/Emergency thresholds via Youden's J")
    p_cal.add_argument("--csv", default=os.path.join(DATA_DIR, "geo_features.csv"))
    p_cal.add_argument("--out", default=os.path.join(WEIGHTS_DIR, "alert_thresholds.json"))
    p_cal.set_defaults(func=cmd_calibrate)

    p_all = sub.add_parser("all", help="Run full training DAG with --skip-existing")
    p_all.add_argument("--base-csv", default=os.path.join(DATA_DIR, "events_30basins.csv"))
    p_all.add_argument("--events-csv", default=os.path.join(DATA_DIR, "gfd_events.csv"))
    p_all.add_argument("--features-csv", default=os.path.join(DATA_DIR, "geo_features.csv"))
    p_all.add_argument("--chips-dir", default=os.path.join(DATA_DIR, "sen1floods11_npy"))
    p_all.add_argument("--min-year", type=int, default=2016)
    p_all.add_argument("--max-events", type=int, default=500)
    p_all.add_argument("--compare-gbm", action="store_true")
    p_all.add_argument("--with-unet", action="store_true")
    p_all.add_argument("--epochs", type=int, default=30)
    p_all.add_argument("--batch-size", type=int, default=4)
    p_all.add_argument("--skip-existing", action="store_true", default=True)
    p_all.set_defaults(func=cmd_all)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
