"""
Live GDACS Flood Alert Feed Integration (Batch 3)
=================================================
Fetches active global flood events from the public GDACS GeoJSON API with a
short timeout and 10-minute in-memory TTL cache. Returns normalized alert dicts
compatible with `/api/alerts`.
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

GDACS_FLOOD_URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/MAP?eventtype=FL"
_CACHE_TTL_SEC = 600.0
_CACHE: Tuple[float, List[Dict[str, Any]]] = (0.0, [])


def fetch_gdacs_flood_alerts(timeout_sec: float = 8.0, max_items: int = 12) -> List[Dict[str, Any]]:
    global _CACHE
    now_mono = time.monotonic()
    if _CACHE[1] and (now_mono - _CACHE[0]) < _CACHE_TTL_SEC:
        return list(_CACHE[1])

    try:
        req = urllib.request.Request(GDACS_FLOOD_URL, headers={"User-Agent": "EcoPulse-Research/1.1"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    features = payload.get("features") or []
    alerts: List[Dict[str, Any]] = []
    for feat in features[:max_items]:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        if not coords or not isinstance(coords, list) or len(coords) < 2:
            continue
        alert_level = str(props.get("alertlevel") or "Green").upper()
        severity = "CRITICAL" if alert_level == "RED" else ("HIGH" if alert_level == "ORANGE" else "MODERATE")
        alerts.append({
            "id": f"GDACS-{props.get('eventid', 'FL')}",
            "title": props.get("name") or props.get("eventname") or "GDACS Active Flood Event",
            "type": "GDACS Live Flood Alert",
            "hazard_category": "flood",
            "region": props.get("country") or "Global",
            "coordinates": [round(float(coords[0]), 4), round(float(coords[1]), 4)],
            "severity": severity,
            "confidence": "Official GDACS Feed",
            "sensor": "GDACS Multi-Agency Feed",
            "detected_at": props.get("fromdate") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "timestamp_iso": props.get("fromdate") or datetime.now(timezone.utc).isoformat(),
            "loss_hectares": 0.0,
            "co2_emissions_kt": 0.0,
            "description": props.get("description") or "Active flood event reported by GDACS.",
            "live_active": True,
        })

    if alerts:
        _CACHE = (now_mono, alerts)
    return list(alerts)
