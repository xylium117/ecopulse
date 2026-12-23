"""
ROC / Youden's J Alert Threshold Calibration (Batch 2)
======================================================
Calibrates Watch / Warning / Emergency FFSI thresholds from real scored events
and saves them to `server/weights/alert_thresholds.json`.

Input CSV columns:
    predicted_ffsi,is_emergency
where `predicted_ffsi` is in [0, 100] and `is_emergency` is 0 or 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "weights", "alert_thresholds.json")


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


def calibrate(scores: np.ndarray, labels: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
    grid = np.linspace(10.0, 95.0, 171)
    best = max((compute_roc_metrics(scores, labels, t) for t in grid), key=lambda m: (m["youden_j"], m["f1"]))
    warning_t = best["threshold"]
    watch_t = round(max(20.0, warning_t - 15.0), 1)
    emergency_t = round(min(92.0, warning_t + 18.0), 1)
    bands = {
        "watch_min_ffsi": watch_t,
        "warning_min_ffsi": warning_t,
        "emergency_min_ffsi": emergency_t,
    }
    return bands, best


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate FFSI alert thresholds via ROC / Youden's J.")
    parser.add_argument("--csv", required=True, help="CSV with predicted_ffsi,is_emergency columns.")
    args = parser.parse_args()

    scores_list: List[float] = []
    labels_list: List[int] = []
    with open(args.csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scores_list.append(float(row["predicted_ffsi"]))
            labels_list.append(int(float(row["is_emergency"])))

    scores = np.asarray(scores_list, dtype=np.float64)
    labels = np.asarray(labels_list, dtype=np.int64)
    bands, best = calibrate(scores, labels)

    payload = {
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "source_csv": os.path.basename(args.csv),
        "n_events": int(len(labels)),
        "n_emergencies": int(np.sum(labels == 1)),
        "thresholds": bands,
        "optimal_operating_point": best,
    }
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved calibrated thresholds to {OUTPUT_PATH}: {bands} | J={best['youden_j']} F1={best['f1']}")


if __name__ == "__main__":
    main()
