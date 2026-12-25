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
