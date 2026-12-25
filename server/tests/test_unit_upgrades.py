import time
import numpy as np
import pytest

from server import gee_utils
from server.model import FloodSegmenter


def test_sqlite_ttl_cache_roundtrip_and_expiry(tmp_path):
    db_path = str(tmp_path / "test_cache.db")
    cache = gee_utils.SQLiteTTLCache(db_path)

    cache.set("flood_risk", "basin_a", {"ffsi": 72.5, "ok": True}, ttl_sec=60.0)
    got = cache.get("flood_risk", "basin_a")
    assert got == {"ffsi": 72.5, "ok": True}

    cache.set("flood_risk", "basin_expired", {"ffsi": 12.0}, ttl_sec=-1.0)
    assert cache.get("flood_risk", "basin_expired") is None


def test_compute_adaptive_scale():
    assert gee_utils.compute_adaptive_scale(85.0, 27.0, 85.2, 27.2) == 250
    assert gee_utils.compute_adaptive_scale(85.0, 27.0, 85.5, 27.5) == 500
    assert gee_utils.compute_adaptive_scale(85.0, 27.0, 86.2, 28.0) == 1000


def test_flood_segmenter_status_includes_inference_backend():
    seg = FloodSegmenter(
        weights_path="nonexistent_weights.weights.h5",
        tflite_path="nonexistent_model.tflite",
    )
    status = seg.get_status()
    assert "inference_backend" in status
    assert status["inference_backend"] in ("tflite", "keras", "spectral_algorithmic")


def test_masked_bce_dice_loss_ignores_nodata_pixels():
    tf = pytest.importorskip("tensorflow")
    from server.train import masked_bce_dice_loss

    y_true = np.array([[[[1.0], [0.0]], [[-1.0], [-1.0]]]], dtype=np.float32)
    y_pred_a = np.array([[[[0.9], [0.1]], [[0.01], [0.01]]]], dtype=np.float32)
    y_pred_b = np.array([[[[0.9], [0.1]], [[0.99], [0.99]]]], dtype=np.float32)

    loss_a = float(masked_bce_dice_loss(tf.constant(y_true), tf.constant(y_pred_a)).numpy())
    loss_b = float(masked_bce_dice_loss(tf.constant(y_true), tf.constant(y_pred_b)).numpy())
    assert abs(loss_a - loss_b) < 1e-5


def test_canonical_basin_group_prevents_ctrl_leakage():
    from server.train import _canonical_basin_group, compute_oof_predictions

    assert _canonical_basin_group("gfd_101_ctrl") == "gfd_101"
    assert _canonical_basin_group("gfd_101") == "gfd_101"

    X = np.array([[10.0], [10.0], [20.0], [20.0], [30.0], [30.0]], dtype=np.float64)
    y = np.array([0.8, 0.1, 0.85, 0.1, 0.9, 0.1], dtype=np.float64)
    basins = ["b1", "b1_ctrl", "b2", "b2_ctrl", "b3", "b3_ctrl"]
    oof, _ = compute_oof_predictions(X, y, basins, lam=1.0, standardize=True)
    assert oof.shape == (6,)


def test_calibration_matches_geo_model_interaction_choice(tmp_path):
    import json
    import argparse
    from server import train as train_mod

    geo_out = str(tmp_path / "geo.json")
    cal_out = str(tmp_path / "cal.json")
    csv_path = "server/data/geo_features_120.csv"
    train_mod.cmd_train_geo(argparse.Namespace(csv=csv_path, out=geo_out, compare_gbm=False))
    train_mod.cmd_calibrate(argparse.Namespace(csv=csv_path, out=cal_out))
    with open(geo_out, "r", encoding="utf-8") as f:
        geo_cfg = json.load(f)
    with open(cal_out, "r", encoding="utf-8") as f:
        cal_cfg = json.load(f)
    assert cal_cfg["uses_interactions"] == geo_cfg["uses_interactions"]


def test_flood_segmenter_detects_compact_weights_without_skip_warnings(recwarn):
    import os
    weights_path = "server/weights/unet_flood.weights.h5"
    if not os.path.exists(weights_path):
        pytest.skip("unet_flood.weights.h5 not present")
    seg = FloodSegmenter(weights_path=weights_path, tflite_path="nonexistent.tflite")
    assert seg._weights_loaded is True
    assert seg._inference_backend == "keras"
    assert seg._keras_input_size == 128
    skipped = [w for w in recwarn if "Skipping nested container" in str(w.message)]
    assert len(skipped) == 0


def test_infer_flood_skips_circular_fusion_on_synthetic_scene():
    from fastapi.testclient import TestClient
    from server.app import app

    client = TestClient(app)
    resp = client.post("/api/inference/flood?preset=nepal")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_synthetic_scene"] is True
    assert data["fused_ffsi"] is None
    assert "circular feedback" in data["note"].lower()


def test_tile_cache_bounded_and_provenance_headers():
    from fastapi.testclient import TestClient
    from server import app as app_mod

    client = TestClient(app_mod.app)
    resp = client.get("/api/tiles/flood_risk/4/10/6.png")
    assert resp.status_code == 200
    assert resp.headers.get("x-ecopulse-tile-source") == "procedural-synthetic-preview"
    assert resp.headers.get("x-ecopulse-live-satellite") == "false"

    for i in range(app_mod._TILE_CACHE_MAX_ITEMS + 20):
        app_mod._tile_cache_set(f"test/0/0/{i}", b"x")
    assert len(app_mod._TILE_CACHE) == app_mod._TILE_CACHE_MAX_ITEMS


def test_hide_depth_model_flags_synthetic_provenance():
    res = gee_utils.compute_flash_flood_guidance_engine(
        precipitation_mm=80.0,
        saturation_pct=65.0,
        curve_number=78.0,
        twi=12.0,
        deforestation_pct=20.0,
        monsoon_intensity=6.0,
    )
    assert res["fusion_breakdown"]["depth_model_is_synthetic"] is True
