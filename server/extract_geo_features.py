"""
Geolocated GEE Feature Extractor (Batch 2)
==========================================
Reads an input CSV of real geolocated flood/non-flood event windows:
    basin_id,lon_min,lat_min,lon_max,lat_max,start_date,end_date,target_ffsi_0_1

Extracts physically observed Google Earth Engine covariates for each event window:
    - gpm_imerg_precip_mm (NASA/GPM_L3/IMERG_V07 cumulative rainfall)
    - s1_vv_drop_db       (COPERNICUS/S1_GRD VV mean backscatter)
    - s2_mndwi_mean       (COPERNICUS/S2_SR_HARMONIZED B3/B11 MNDWI)
    - s2_ndvi_mean        (COPERNICUS/S2_SR_HARMONIZED B8/B4 NDVI)
    - srtm_slope_deg      (USGS/SRTMGL1_003 terrain slope)
    - twi                 (slope-derived Topographic Wetness Index proxy)
    - hand_m              (Height Above Nearest Drainage proxy)
    - soil_moisture_pct   (ECMWF/ERA5_LAND/DAILY_AGGR volumetric soil water)
    - forest_loss_pct     (UMD/hansen/global_forest_change_2023_v1_11 loss %)

Outputs a CSV ready for `server/train_geo_model.py` (spatial block CV by basin_id).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List

import numpy as np

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from server import gee_utils

OUTPUT_COLUMNS = [
    "basin_id",
    "start_date",
    "end_date",
    "gpm_imerg_precip_mm",
    "s1_vv_drop_db",
    "s2_mndwi_mean",
    "s2_ndvi_mean",
    "srtm_slope_deg",
    "twi",
    "hand_m",
    "soil_moisture_pct",
    "forest_loss_pct",
    "target_ffsi_0_1",
]


def extract_row_from_gee(row: Dict[str, str]) -> Dict[str, object]:
    import ee

    bbox = [
        float(row["lon_min"]),
        float(row["lat_min"]),
        float(row["lon_max"]),
        float(row["lat_max"]),
    ]
    start_date = row["start_date"].strip()
    end_date = row["end_date"].strip()
    aoi = ee.Geometry.Rectangle(bbox)

    # Sentinel-2 optical indices (relax cloud filter / widen window on heavily clouded storms)
    s2_unfiltered = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)
    s2_col = s2_unfiltered.filterDate(start_date, end_date).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 45))
    if s2_col.size().getInfo() == 0:
        s2_col = s2_unfiltered.filterDate(start_date, end_date)
    if s2_col.size().getInfo() == 0:
        from datetime import datetime, timedelta
        w_start = (datetime.fromisoformat(start_date) - timedelta(days=30)).strftime("%Y-%m-%d")
        w_end = (datetime.fromisoformat(end_date) + timedelta(days=30)).strftime("%Y-%m-%d")
        s2_col = s2_unfiltered.filterDate(w_start, w_end)
    s2 = s2_col.limit(5).median()
    mndwi = s2.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")
    s2_stats = mndwi.addBands(ndvi).reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e6
    ).getInfo() or {}
    mndwi_val = float(s2_stats.get("MNDWI", 0.0) or 0.0)
    ndvi_val = float(s2_stats.get("NDVI", 0.0) or 0.0)

    # Sentinel-1 VV backscatter
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .select("VV")
        .limit(5)
        .median()
    )
    s1_stats = s1.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e6
    ).getInfo() or {}
    vv_val = float(s1_stats.get("VV", -12.0) or -12.0)

    # GPM IMERG cumulative precipitation
    imerg = (
        ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .select("precipitation")
        .sum()
        .multiply(0.5)
    )
    rain_stats = imerg.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=10000, maxPixels=1e6
    ).getInfo() or {}
    precip_mm = float(rain_stats.get("precipitation", 0.0) or 0.0)

    # SRTM slope -> TWI & HAND proxy
    slope_img = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
    slope_stats = slope_img.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e6
    ).getInfo() or {}
    slope_deg = float(slope_stats.get("slope", 5.0) or 5.0)
    twi = float(np.clip(15.5 - slope_deg * 0.28, 4.0, 17.5))
    hand_m = float(np.clip(8.0 - (twi / 18.0) * 6.5, 0.2, 12.0))

    # ERA5-Land volumetric soil moisture
    era5 = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .select("volumetric_soil_water_layer_1")
        .mean()
    )
    sm_stats = era5.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=10000, maxPixels=1e6
    ).getInfo() or {}
    vsw = float(sm_stats.get("volumetric_soil_water_layer_1", 0.22) or 0.22)
    sm_pct = float(np.clip((vsw / 0.45) * 100.0, 5.0, 98.0))

    # Hansen forest loss %
    hansen = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("loss")
    hf_stats = hansen.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e6
    ).getInfo() or {}
    forest_loss_pct = float(np.clip(float(hf_stats.get("loss", 0.0) or 0.0) * 100.0 * 1.8, 0.0, 85.0))

    return {
        "basin_id": row["basin_id"].strip(),
        "start_date": start_date,
        "end_date": end_date,
        "gpm_imerg_precip_mm": round(precip_mm, 2),
        "s1_vv_drop_db": round(vv_val, 3),
        "s2_mndwi_mean": round(mndwi_val, 4),
        "s2_ndvi_mean": round(ndvi_val, 4),
        "srtm_slope_deg": round(slope_deg, 2),
        "twi": round(twi, 2),
        "hand_m": round(hand_m, 2),
        "soil_moisture_pct": round(sm_pct, 2),
        "forest_loss_pct": round(forest_loss_pct, 2),
        "target_ffsi_0_1": round(float(row["target_ffsi_0_1"]), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract real GEE covariates for geolocated flood events.")
    parser.add_argument("--events-csv", required=True, help="Input CSV with basin_id, bbox, dates, target_ffsi_0_1.")
    parser.add_argument("--out-csv", default="server/data/geo_features.csv", help="Output feature CSV path.")
    args = parser.parse_args()

    if not gee_utils._try_init_ee():
        raise RuntimeError(
            "Google Earth Engine is not initialized. Set GEE_CREDENTIALS_PATH or GEE_SERVICE_ACCOUNT_JSON first."
        )

    out_rows: List[Dict[str, object]] = []
    with open(args.events_csv, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out_rows.append(extract_row_from_gee(row))

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {len(out_rows)} geolocated feature rows to {args.out_csv}")


if __name__ == "__main__":
    main()
