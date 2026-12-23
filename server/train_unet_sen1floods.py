"""
Sen1Floods11 / STURM-FLOOD U-Net Training Script (Batch 3)
==========================================================
Trains `build_spatiotemporal_unet()` from `server/model.py` on real paired
bi-temporal flood chips organized as:
    <data_dir>/
      <chip_id>/
        pre.npy    (256, 256, 3) float32 in [0, 1]
        post.npy   (256, 256, 3) float32 in [0, 1]
        mask.npy   (256, 256, 1) float32 in {0, 1}

Uses a combined Dice + Binary Cross-Entropy loss and a deterministic geographic/
chip-level train/val/test split, saves `server/weights/unet_flood.h5`, and writes
real held-out IoU, Dice/F1, Precision, and Recall into `weights_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
    
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
UNET_FLOOD_PATH = os.path.join(WEIGHTS_DIR, "unet_flood.h5")
MANIFEST_PATH = os.path.join(WEIGHTS_DIR, "weights_manifest.json")


def load_chip_dataset(data_dir: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Chip dataset directory not found: {data_dir}")

    chip_ids = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
        and os.path.exists(os.path.join(data_dir, d, "pre.npy"))
        and os.path.exists(os.path.join(data_dir, d, "post.npy"))
        and os.path.exists(os.path.join(data_dir, d, "mask.npy"))
    )
    if len(chip_ids) < 3:
        raise ValueError(f"Found only {len(chip_ids)} valid chips in {data_dir}; need at least 3 for train/val/test.")

    X_list, y_list = [], []
    for cid in chip_ids:
        cdir = os.path.join(data_dir, cid)
        pre = np.load(os.path.join(cdir, "pre.npy")).astype(np.float32)
        post = np.load(os.path.join(cdir, "post.npy")).astype(np.float32)
        mask = np.load(os.path.join(cdir, "mask.npy")).astype(np.float32)
        if mask.ndim == 2:
            mask = mask[..., np.newaxis]
        X_list.append(np.stack([pre, post], axis=0))
        y_list.append(mask)

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32), chip_ids


def compute_segmentation_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    yt = (y_true >= 0.5).astype(np.float32)
    yp = (y_prob >= threshold).astype(np.float32)
    tp = float(np.sum(yt * yp))
    fp = float(np.sum((1.0 - yt) * yp))
    fn = float(np.sum(yt * (1.0 - yp)))
    iou = tp / (tp + fp + fn + 1e-8)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    return {
        "iou": round(iou, 4),
        "dice_f1": round(dice, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECOPULSE bi-temporal Flood U-Net on real chip pairs.")
    parser.add_argument("--data-dir", required=True, help="Directory containing <chip_id>/{pre,post,mask}.npy")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    import tensorflow as tf
    from server.model import build_spatiotemporal_unet

    def dice_bce_loss(y_true, y_pred):
        bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
        y_true_f = tf.reshape(y_true, [-1])
        y_pred_f = tf.reshape(y_pred, [-1])
        inter = tf.reduce_sum(y_true_f * y_pred_f)
        dice_loss = 1.0 - (2.0 * inter + 1.0) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + 1.0)
        return tf.reduce_mean(bce) + dice_loss

    X, y, chip_ids = load_chip_dataset(args.data_dir)
    n = len(chip_ids)
    n_train = max(1, int(0.70 * n))
    n_val = max(1, int(0.15 * n))
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]
    if len(X_test) == 0:
        X_test, y_test = X_val, y_val

    model = build_spatiotemporal_unet(input_size=X.shape[2], bands=X.shape[4], time_steps=X.shape[1])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=dice_bce_loss)
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=args.batch_size)

    y_prob = model.predict(X_test, verbose=0)
    metrics = compute_segmentation_metrics(y_test, y_prob, threshold=0.5)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    model.save_weights(UNET_FLOOD_PATH)

    manifest = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest["unet_flood_weights"] = os.path.basename(UNET_FLOOD_PATH)
    manifest["unet_trained_at"] = datetime.now(timezone.utc).isoformat()
    manifest["n_chips_total"] = n
    manifest["validation_metrics"] = metrics
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved {UNET_FLOOD_PATH} | held-out metrics: {metrics}")


if __name__ == "__main__":
    main()
