import io
import pytest
from PIL import Image
from fastapi .testclient import TestClient

from server.app import app
from server import gee_utils
from server.model import FloodSegmenter, WildfireSegmenter

client =TestClient (app )

def test_health_endpoint ():
    response =client .get ("/health")
    assert response .status_code ==200
    data =response .json ()
    assert data ["status"]=="healthy"
    assert data ["service"]=="ecopulse-api"

def test_config_endpoint ():
    response =client .get ("/api/config")
    assert response .status_code ==200
    data =response .json ()
    assert "earth_engine"in data
    assert "segmentation_model"in data
    assert "flood_segmentation_model"in data
    assert "mapbox_token_configured"in data
    assert "flash_flood"in data ["supported_hazards"]

@pytest.mark.live_gee
def test_metrics_endpoint_global ():
    response =client .get ("/api/metrics")
    assert response .status_code ==200
    data =response .json ()
    assert "spatial_resolution"in data
    assert any ("Sentinel-2"in s for s in data ["sensors"])
    assert any ("Sentinel-1 SAR"in s for s in data ["sensors"])
    assert "tile_stream_ms"in data
    assert "carbon_flux_rate"in data
    assert "planetary_flood_risk_index"in data
    assert "active_anomalies_flagged"in data

@pytest.mark.live_gee
def test_metrics_endpoint_with_viewport_bounds ():
    params ={
    "lon_min":-65.0 ,
    "lat_min":-10.0 ,
    "lon_max":-50.0 ,
    "lat_max":0.0 ,
    }
    response =client .get ("/api/metrics",params =params )
    assert response .status_code ==200
    data =response .json ()
    assert data ["active_anomalies_flagged"]>=0
    assert float (data ["carbon_flux_rate"])is not None

@pytest.mark.live_gee
def test_ndvi_endpoint_valid ():
    params ={
    "lon_min":-63.2 ,
    "lat_min":-5.2 ,
    "lon_max":-61.8 ,
    "lat_max":-3.8 ,
    "start_date":"2025-01-01",
    "end_date":"2026-01-01",
    }
    response =client .get ("/api/ndvi",params =params )
    assert response .status_code ==200
    data =response .json ()
    assert len (data ["series"])>0
    assert "mean_ndvi"in data
    assert "carbon_flux_status"in data
    assert "source"in data
    assert data ["anomaly_count"]>=0

    first_pt =data ["series"][0 ]
    assert "date"in first_pt
    assert "ndvi"in first_pt
    assert "ndwi"in first_pt
    assert "carbon_flux"in first_pt

def test_ndvi_endpoint_invalid_bbox ():
    params ={
    "lon_min":-60.0 ,
    "lat_min":-5.0 ,
    "lon_max":-65.0 ,
    "lat_max":-3.0 ,
    "start_date":"2025-01-01",
    "end_date":"2026-01-01",
    }
    response =client .get ("/api/ndvi",params =params )
    assert response .status_code ==400
    assert "Invalid bounding box"in response .json ()["detail"]

def test_ndvi_endpoint_inverted_dates ():
    params ={
    "lon_min":-63.0 ,
    "lat_min":-5.0 ,
    "lon_max":-60.0 ,
    "lat_max":-3.0 ,
    "start_date":"2026-01-01",
    "end_date":"2025-01-01",
    }
    response =client .get ("/api/ndvi",params =params )
    assert response .status_code ==400
    assert "start_date must be before end_date"in response .json ()["detail"]

@pytest.mark.live_gee
def test_drought_endpoint_valid ():
    params ={
    "lon_min":-63.2 ,
    "lat_min":-5.2 ,
    "lon_max":-61.8 ,
    "lat_max":-3.8 ,
    }
    response =client .get ("/api/drought",params =params )
    assert response .status_code ==200
    data =response .json ()
    assert "vci_percentage"in data
    assert "drought_class"in data
    assert "risk_level"in data
    assert "soil_moisture_proxy_kpa"in data
    assert "recommended_action"in data
    assert 0 <=data ["vci_percentage"]<=100

def test_drought_endpoint_invalid_coords ():
    params ={
    "lon_min":10.0 ,
    "lat_min":20.0 ,
    "lon_max":5.0 ,
    "lat_max":25.0 ,
    }
    response =client .get ("/api/drought",params =params )
    assert response .status_code ==400

@pytest.mark.live_gee
def test_flood_risk_endpoint_valid ():
    params ={
    "lon_min":85.0 ,
    "lat_min":27.0 ,
    "lon_max":86.0 ,
    "lat_max":28.0 ,
    }
    response =client .get ("/api/flood/risk",params =params )
    assert response .status_code ==200
    data =response .json ()
    assert "flash_flood_susceptibility_pct"in data
    assert "soil_saturation_pct"in data
    assert "runoff_factor_cn"in data
    assert "precipitation_anomaly_mm"in data
    assert "flood_class"in data
    assert "risk_level"in data
    assert "recommended_action"in data
    assert 0 <=data ["flash_flood_susceptibility_pct"]<=100

def test_flood_risk_endpoint_invalid_coords ():
    params ={
    "lon_min":86.0 ,
    "lat_min":28.0 ,
    "lon_max":85.0 ,
    "lat_max":27.0 ,
    }
    response =client .get ("/api/flood/risk",params =params )
    assert response .status_code ==400

def test_alerts_endpoint_global ():
    response =client .get ("/api/alerts")
    assert response .status_code ==200
    alerts =response .json ()
    assert isinstance (alerts ,list )
    assert len (alerts )>=6
    first =alerts [0 ]
    assert "id"in first
    assert "title"in first
    assert "severity"in first
    assert "loss_hectares"in first
    assert "detected_at"in first
    assert "live_active"in first

    assert any ("Nepal"in a ["title"]or "Nepal"in a ["region"]for a in alerts )

def test_alerts_endpoint_with_viewport ():
    params ={
    "lon_min":-60.0 ,
    "lat_min":-10.0 ,
    "lon_max":-50.0 ,
    "lat_max":0.0 ,
    }
    response =client .get ("/api/alerts",params =params )
    assert response .status_code ==200
    alerts =response .json ()
    assert len (alerts )>=7
    assert "Active AOI"in alerts [0 ]["title"]or "Live Viewport"in alerts [0 ]["region"]

def test_alerts_endpoint_flood_mode ():
    response =client .get ("/api/alerts?hazard_mode=flood")
    assert response .status_code ==200
    alerts =response .json ()
    assert len (alerts )>=6
    assert alerts [0 ]["hazard_category"]=="flood"
    assert any ("Flash Flood"in a ["type"]or "Inundation"in a ["type"]for a in alerts )

def test_alerts_endpoint_flood_viewport ():
    params ={
    "hazard_mode":"flood",
    "lon_min":84.0 ,
    "lat_min":26.0 ,
    "lon_max":88.0 ,
    "lat_max":29.0 ,
    }
    response =client .get ("/api/alerts",params =params )
    assert response .status_code ==200
    alerts =response .json ()
    assert alerts [0 ]["hazard_category"]=="flood"
    assert "Flash Flood"in alerts [0 ]["title"]or "Inundation"in alerts [0 ]["title"]

@pytest .mark .parametrize ("preset_name",["california","amazon","borneo"])
def test_wildfire_inference_presets (preset_name ):
    response =client .post (f"/api/inference/wildfire?preset={preset_name }")
    assert response .status_code ==200
    data =response .json ()
    assert data ["preset"]==preset_name
    assert "spatial_resolution"in data
    assert "severity_level"in data
    assert data ["burned_area_hectares"]>0
    assert "visuals"in data
    assert "pre_scene_b64"in data ["visuals"]
    assert "post_scene_b64"in data ["visuals"]
    assert "overlay_b64"in data ["visuals"]
    assert "geojson"in data

def test_wildfire_inference_viewport_scan ():
    params ={
    "preset":"viewport",
    "lon_min":-56.0 ,
    "lat_min":-8.0 ,
    "lon_max":-54.0 ,
    "lat_max":-6.0 ,
    "region_name":"Custom Viewport Zone",
    }
    response =client .post ("/api/inference/wildfire",params =params )
    assert response .status_code ==200
    data =response .json ()
    assert "Custom Viewport Zone"in data ["title"]or "Amazon Rainforest"in data ["title"]
    assert "severity_level"in data
    assert data ["burned_area_hectares"]>0

@pytest.mark.live_gee
@pytest .mark .parametrize ("preset_name",["nepal","indo_gangetic","indian_subcontinent","valencia","bangladesh"])
def test_flood_inference_presets (preset_name ):
    response =client .post (f"/api/inference/flood?preset={preset_name }")
    assert response .status_code ==200
    data =response .json ()
    assert data ["preset"]in [preset_name ,"indo_gangetic"]
    assert "spatial_resolution"in data
    assert "severity_level"in data
    assert data ["inundated_area_hectares"]>0
    assert data ["water_expansion_ratio"]>=1.0
    assert "model_anomaly_metrics"in data
    assert "spectral_anomaly_zscore"in data ["model_anomaly_metrics"]
    assert "sar_attenuation_db"in data ["model_anomaly_metrics"]
    assert "visuals"in data
    assert "pre_scene_b64"in data ["visuals"]
    assert "post_scene_b64"in data ["visuals"]
    assert "overlay_b64"in data ["visuals"]
    assert "geojson"in data

@pytest.mark.live_gee
def test_flood_risk_deforestation_parameter ():
    params ={
    "lon_min":85.0 ,
    "lat_min":27.0 ,
    "lon_max":86.0 ,
    "lat_max":28.0 ,
    }
    response =client .get ("/api/flood/risk",params =params )
    assert response .status_code ==200
    data =response .json ()
    assert "deforestation_pct"in data
    assert 0 <=data ["deforestation_pct"]<=100
    assert "flash_flood_susceptibility_pct"in data

def test_ocean_exclusion_zero_risk ():

    params ={
    "lon_min":-145.0 ,
    "lat_min":-2.0 ,
    "lon_max":-140.0 ,
    "lat_max":2.0 ,
    }
    flood_res =client .get ("/api/flood/risk",params =params )
    assert flood_res .status_code ==200
    flood_data =flood_res .json ()
    assert flood_data ["flash_flood_susceptibility_pct"]==0.0
    assert flood_data ["risk_level"]=="NONE"

    drought_res =client .get ("/api/drought",params =params )
    assert drought_res .status_code ==200
    drought_data =drought_res .json ()
    assert drought_data ["vci_percentage"]==100.0
    assert drought_data ["risk_level"]=="NONE"

    ocean_infer_params ={
    "preset":"viewport",
    "lon_min":-145.0 ,
    "lat_min":-2.0 ,
    "lon_max":-140.0 ,
    "lat_max":2.0 ,
    "region_name":"Pacific Ocean Deep Water",
    }
    infer_res =client .post ("/api/inference/wildfire",params =ocean_infer_params )
    assert infer_res .status_code ==200
    assert infer_res .json ()["burned_area_hectares"]==0.0

@pytest.mark.live_gee
def test_flood_inference_viewport_scan ():
    params ={
    "preset":"viewport",
    "lon_min":85.2 ,
    "lat_min":27.6 ,
    "lon_max":85.5 ,
    "lat_max":27.8 ,
    "region_name":"Kathmandu Valley Inundation Zone",
    }
    response =client .post ("/api/inference/flood",params =params )
    assert response .status_code ==200
    data =response .json ()
    assert "Kathmandu Valley"in data ["title"]or "AOI"in data ["title"]
    assert data ["inundated_area_hectares"]>0
    assert data ["water_expansion_ratio"]>1.0

@pytest .mark .parametrize ("layer",["ndvi","carbon","drought","burn","flood_risk","inundation","heatmap"])
def test_tile_layers_valid (layer ):
    response =client .get (f"/api/tiles/{layer }/4/4/7.png")
    assert response .status_code ==200
    assert response .headers ["content-type"]=="image/png"
    assert len (response .content )>100

    img =Image .open (io .BytesIO (response .content ))
    assert img .size ==(256 ,256 )
    assert img .mode =="RGBA"

def test_default_tile_route ():
    response =client .get ("/api/tiles/4/4/7.png")
    assert response .status_code ==200
    assert response .headers ["content-type"]=="image/png"

@pytest.mark.live_gee
def test_export_endpoint ():
    response =client .get ("/api/export?region=Bagmati%20Basin")
    assert response .status_code ==200
    data =response .json ()
    assert "report_title"in data
    assert "Bagmati Basin"in data ["report_title"]
    assert "drought_assessment"in data
    assert "flash_flood_assessment"in data
    assert "total_observations"in data
    assert "total_anomalies"in data
    assert "timeseries_sample"in data

def test_is_land_region_classification ():
    assert gee_utils .is_land_region (-3.4 ,-62.2 )is True
    assert gee_utils .is_land_region (37.7 ,-119.5 )is True
    assert gee_utils .is_land_region (27.7 ,85.3 )is True
    assert gee_utils .is_land_region (48.8 ,2.3 )is True
    assert gee_utils .is_land_region (62.0 ,129.7 )is True

    assert gee_utils .is_land_region (0.0 ,-140.0 )is False
    assert gee_utils .is_land_region (0.0 ,-30.0 )is False

def test_flag_anomalies_zscore ():
    sample_series =[
    {"date":f"2025-{i :02d}-01","ndvi":0.75 +(0.01 if i %2 ==0 else -0.01 ),"ndwi":0.40 ,"carbon_flux":-0.8 }
    for i in range (1 ,12 )
    ]
    sample_series .append ({"date":"2025-12-01","ndvi":0.10 ,"ndwi":-0.30 ,"carbon_flux":5.2 })

    flagged =gee_utils .flag_anomalies (sample_series ,z_threshold =1.8 )
    assert len (flagged )==12
    assert flagged [-1 ]["anomaly"]is True
    assert flagged [0 ]["anomaly"]is False

@pytest.mark.live_gee
def test_distinct_severity_levels ():

    nepal_res =client .post ("/api/inference/flood?preset=nepal")
    assert nepal_res .status_code ==200
    assert "CRITICAL"in nepal_res .json ()["severity_level"]

    india_res =client .post ("/api/inference/flood?preset=india")
    assert india_res .status_code ==200
    assert "HIGH"in india_res .json ()["severity_level"]

    bangladesh_res =client .post ("/api/inference/flood?preset=bangladesh")
    assert bangladesh_res .status_code ==200
    assert "MEDIUM"in bangladesh_res .json ()["severity_level"]

    ocean_res =client .post ("/api/inference/flood?preset=viewport&lon_min=-145.0&lat_min=-2.0&lon_max=-140.0&lat_max=2.0")
    assert ocean_res .status_code ==200
    assert "NONE"in ocean_res .json ()["severity_level"]


@pytest.mark.live_gee
def test_live_gee_event_replay_4engine_fusion_and_sqlite_cache():
    params = {
        "lon_min": 85.2,
        "lat_min": 26.8,
        "lon_max": 86.1,
        "lat_max": 27.6,
        "mode": "event_replay",
        "start_date": "2024-09-25",
        "end_date": "2024-10-05",
    }
    r1 = client.get("/api/flood/risk", params=params)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["is_live"] is True
    assert d1["data_source"] == "live_google_earth_engine"
    fb = d1["fusion_breakdown"]
    assert fb["ffg_raw_score"] is not None
    assert fb["ridge_score"] is not None
    assert fb["depth_score"] is not None
    assert fb["segmentation_score"] is not None
    assert fb["segmentation_source"] == "gee_sar_mndwi_basin"

    r2 = client.get("/api/flood/risk", params=params)
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True


@pytest.mark.live_gee
def test_live_gee_flood_forecast_endpoint():
    params = {
        "lon_min": 85.2,
        "lat_min": 26.8,
        "lon_max": 86.1,
        "lat_max": 27.6,
        "lead_hours": 24,
    }
    res = client.get("/api/flood/forecast", params=params)
    assert res.status_code == 200
    data = res.json()
    assert data["lead_hours"] == 24
    assert "assessment" in data
    assert 0.0 <= data["assessment"]["flash_flood_susceptibility_pct"] <= 100.0


@pytest.mark.live_gee
def test_live_gee_sar_delta_monsoon_vs_arid_contrast():
    nepal = client.get(
        "/api/flood/risk",
        params={
            "lon_min": 85.2,
            "lat_min": 26.8,
            "lon_max": 86.1,
            "lat_max": 27.6,
            "mode": "event_replay",
            "start_date": "2024-09-25",
            "end_date": "2024-10-05",
        },
    )
    sahara = client.get(
        "/api/flood/risk",
        params={
            "lon_min": 2.0,
            "lat_min": 26.0,
            "lon_max": 3.0,
            "lat_max": 27.0,
            "mode": "event_replay",
            "start_date": "2024-01-10",
            "end_date": "2024-01-20",
        },
    )
    assert nepal.status_code == 200 and sahara.status_code == 200
    dn, ds = nepal.json(), sahara.json()
    assert dn["is_live"] is True and ds["is_live"] is True
    assert dn["flash_flood_susceptibility_pct"] > ds["flash_flood_susceptibility_pct"] + 20.0


def test_sqlite_ttl_cache_roundtrip_and_expiry(tmp_path):
    db_path = str(tmp_path / "test_cache.db")
    cache = gee_utils.SQLiteTTLCache(db_path)

    cache.set("flood_risk", "basin_a", {"ffsi": 72.5, "ok": True}, ttl_sec=60.0)
    assert cache.get("flood_risk", "basin_a") == {"ffsi": 72.5, "ok": True}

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
    import numpy as np

    tf = pytest.importorskip("tensorflow")
    from server.train import masked_bce_dice_loss

    y_true = np.array([[[[1.0], [0.0]], [[-1.0], [-1.0]]]], dtype=np.float32)
    y_pred_a = np.array([[[[0.9], [0.1]], [[0.01], [0.01]]]], dtype=np.float32)
    y_pred_b = np.array([[[[0.9], [0.1]], [[0.99], [0.99]]]], dtype=np.float32)

    loss_a = float(masked_bce_dice_loss(tf.constant(y_true), tf.constant(y_pred_a)).numpy())
    loss_b = float(masked_bce_dice_loss(tf.constant(y_true), tf.constant(y_pred_b)).numpy())
    assert abs(loss_a - loss_b) < 1e-5
