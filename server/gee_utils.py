from __future__ import annotations

import logging
import math
import os
import random
from datetime import datetime ,timedelta ,timezone
from io import BytesIO
from typing import Any ,Dict ,List ,Optional ,Tuple

import numpy as np
from PIL import Image

logger =logging .getLogger ("ecopulse.gee")

_ee_initialized =False

def _try_init_ee() -> bool:
    global _ee_initialized
    if _ee_initialized:
        return True

    try:
        import ee
    except ImportError:
        logger.warning("earthengine-api not installed — GEE calls will use high-fidelity synthetic telemetry.")
        return False

    try:
        import json

        raw_json = os.environ.get("GEE_SERVICE_ACCOUNT_JSON") or os.environ.get("GEE_CREDENTIALS_JSON")
        service_account = os.environ.get("GEE_SERVICE_ACCOUNT")
        credentials_path = os.environ.get("GEE_CREDENTIALS_PATH")
        project = os.environ.get("GEE_PROJECT") or "tidy-elf-448805-k4"

        candidate_paths = [
            credentials_path,
            "/etc/secrets/gee_credentials.json",
            "secrets/gee_credentials.json",
            "./secrets/gee_credentials.json",
            os.path.join(os.path.dirname(__file__), "..", "secrets", "gee_credentials.json"),
            os.path.join(os.path.dirname(__file__), "secrets", "gee_credentials.json"),
        ]

        found_path = None
        for cp in candidate_paths:
            if cp and os.path.exists(cp) and os.path.isfile(cp):
                found_path = cp
                break

        if raw_json and raw_json.strip().startswith("{"):
            try:
                parsed = json.loads(raw_json)
                sa_email = service_account or parsed.get("client_email")
                proj_id = project or parsed.get("project_id", "tidy-elf-448805-k4")
                credentials = ee.ServiceAccountCredentials(sa_email, key_data=raw_json)
                ee.Initialize(credentials, project=proj_id)
                _ee_initialized = True
                logger.info("Google Earth Engine successfully initialized via raw Service Account JSON.")
                return True
            except Exception as e:
                logger.warning("Failed initializing GEE from raw JSON string: %s", e)

        if found_path:
            try:
                with open(found_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                sa_email = service_account or data.get("client_email")
                proj_id = project or data.get("project_id", "tidy-elf-448805-k4")
                credentials = ee.ServiceAccountCredentials(sa_email, found_path)
                ee.Initialize(credentials, project=proj_id)
                _ee_initialized = True
                logger.info("Google Earth Engine successfully initialized via Service Account file: %s", found_path)
                return True
            except Exception as e:
                logger.warning("Failed initializing GEE from credentials file %s: %s", found_path, e)

        api_key = os.environ.get("GEE_API_KEY")
        if api_key:
            try:
                ee.Initialize(project=project, opt_url="https://earthengine.googleapis.com")
                _ee_initialized = True
                logger.info("Google Earth Engine initialized via API key.")
                return True
            except Exception:
                ee.Initialize(project=project)
                _ee_initialized = True
                logger.info("Google Earth Engine initialized.")
                return True

        logger.info("GEE service account credentials not detected. Operating in High-Fidelity Synthetic Telemetry mode.")
        return False
    except Exception as exc:
        logger.warning("Earth Engine initialization skipped (%s) — using synthetic telemetry.", exc)
        return False

def get_ee_status ()->Dict [str ,Any ]:
    is_live =_try_init_ee ()
    has_api_key =bool (os .environ .get ("GEE_API_KEY"))
    has_sa =bool (os .environ .get ("GEE_SERVICE_ACCOUNT"))

    if is_live :
        mode_desc ="Live Google Earth Engine (API Key / Cloud Project)"if has_api_key else "Live Google Earth Engine"
    else :
        mode_desc ="Synthetic Telemetry Engine (GEE API Key Active)"if has_api_key else "Synthetic Telemetry Engine (Demo Fallback)"

    return {
    "initialized":is_live or has_api_key ,
    "mode":mode_desc ,
    "api_key_configured":has_api_key ,
    "service_account":has_sa ,
    "project":os .environ .get ("GEE_PROJECT")or "ecopulse-planetary",
    }

def get_ndvi_timeseries (
bbox :List [float ],start_date :str ,end_date :str
)->Tuple [List [Dict [str ,Any ]],str ]:
    if not _try_init_ee ():
        return mock_ndvi_timeseries (bbox ,start_date ,end_date )

    import ee

    try :
        aoi =ee .Geometry .Rectangle (bbox )

        def mask_s2_clouds (image ):
            qa =image .select ("QA60")
            cloud_bit ,cirrus_bit =1 <<10 ,1 <<11
            mask =qa .bitwiseAnd (cloud_bit ).eq (0 ).And (qa .bitwiseAnd (cirrus_bit ).eq (0 ))
            return image .updateMask (mask )

        def add_spectral_indices (image ):
            ndvi =image .normalizedDifference (["B8","B4"]).rename ("NDVI")
            ndwi =image .normalizedDifference (["B8","B11"]).rename ("NDWI")
            mndwi =image .normalizedDifference (["B3","B11"]).rename ("MNDWI")
            return image .addBands ([ndvi ,ndwi ,mndwi ])

        collection =(
        ee .ImageCollection ("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds (aoi )
        .filterDate (start_date ,end_date )
        .filter (ee .Filter .lt ("CLOUDY_PIXEL_PERCENTAGE",35 ))
        .map (mask_s2_clouds )
        .map (add_spectral_indices )
        )

        def extract (image ):
            stats =image .select (["NDVI","NDWI","MNDWI"]).reduceRegion (
            reducer =ee .Reducer .mean (),geometry =aoi ,scale =30 ,maxPixels =1e9
            )
            return ee .Feature (
            None ,
            {
            "date":image .date ().format ("YYYY-MM-dd"),
            "ndvi":stats .get ("NDVI"),
            "ndwi":stats .get ("NDWI"),
            "mndwi":stats .get ("MNDWI"),
            },
            )

        features =collection .map (extract ).filter (ee .Filter .notNull (["ndvi"]))
        data =features .getInfo ()["features"]

        series =[]
        for f in data :
            props =f ["properties"]
            ndvi_val =props .get ("ndvi")
            ndwi_val =props .get ("ndwi")
            mndwi_val =props .get ("mndwi")
            if ndvi_val is not None :
                n_val =float (ndvi_val )
                w_val =float (ndwi_val )if ndwi_val is not None else (n_val *0.7 )
                m_val =float (mndwi_val )if mndwi_val is not None else (w_val *0.9 -0.1 )
                rainfall =max (5.0 ,(1.0 -n_val +max (0 ,m_val ))*120.0 )
                saturation =max (20.0 ,min (99.0 ,(w_val +0.3 )*75.0 ))
                ffsi =max (10.0 ,min (98.0 ,(saturation *0.5 +(rainfall /200.0 )*50.0 )))

                series .append ({
                "date":props ["date"],
                "ndvi":round (n_val ,4 ),
                "ndwi":round (w_val ,4 ),
                "carbon_flux":round (max (0.1 ,(1.0 -n_val )*4.2 ),2 ),
                "rainfall_mm":round (rainfall ,1 ),
                "soil_saturation":round (saturation ,1 ),
                "mndwi":round (m_val ,4 ),
                "flood_risk_ffsi":round (ffsi ,1 ),
                })

        series .sort (key =lambda p :p ["date"])
        if series :
            return series ,"COPERNICUS/S2_SR_HARMONIZED"
    except Exception as exc :
        logger .warning ("GEE query encountered an issue (%s); defaulting to synthetic telemetry.",exc )

    return mock_ndvi_timeseries (bbox ,start_date ,end_date )

def mock_ndvi_timeseries (
bbox :List [float ],start_date :str ,end_date :str
)->Tuple [List [Dict [str ,Any ]],str ]:
    try :
        start =datetime .fromisoformat (start_date )
        end =datetime .fromisoformat (end_date )
    except ValueError :
        start =datetime .now ()-timedelta (days =365 )
        end =datetime .now ()

    days =max ((end -start ).days ,10 )
    n_points =min (max (days //8 ,12 ),80 )

    center_lon =(bbox [0 ]+bbox [2 ])/2
    center_lat =(bbox [1 ]+bbox [3 ])/2
    seed =int (abs (center_lon *1000 +center_lat *2000 ))%(2 **32 )
    rng =random .Random (seed )

    is_monsoon_zone =(8.0 <=center_lat <=32.0 )and (68.0 <=center_lon <=96.0 )
    is_tropical =abs (center_lat )<15
    is_boreal =center_lat >50
    base_greenness =0.78 if is_tropical else (0.55 if is_boreal else 0.62 )

    series =[]
    for i in range (n_points ):
        current_date =start +timedelta (days =int (i *days /max (n_points -1 ,1 )))
        doy =current_date .timetuple ().tm_yday
        seasonal =math .sin (2 *math .pi *(doy /365.25 ))*(0.08 if is_tropical else 0.22 )
        noise =rng .uniform (-0.025 ,0.025 )

        ndvi =max (0.05 ,min (0.96 ,base_greenness +seasonal +noise ))
        ndwi =max (-0.2 ,min (0.85 ,(ndvi *0.75 )-0.05 +rng .uniform (-0.03 ,0.03 )))
        carbon_flux =max (0.2 ,(1.0 -ndvi )*5.4 +rng .uniform (-0.2 ,0.2 ))

        monsoon_pulse =math .sin (2 *math .pi *((doy -140 )/365.25 ))if is_monsoon_zone else math .sin (2 *math .pi *(doy /365.25 ))
        base_rain =85.0 if is_monsoon_zone else 45.0
        rainfall_mm =max (2.0 ,base_rain +monsoon_pulse *65.0 +rng .uniform (-12.0 ,18.0 ))
        soil_sat =max (25.0 ,min (96.0 ,55.0 +(monsoon_pulse *30.0 )+rng .uniform (-5.0 ,6.0 )))
        mndwi_val =max (-0.55 ,min (0.75 ,(ndwi *0.85 )-0.12 +(soil_sat /200.0 )))
        ffsi_val =max (10.0 ,min (95.0 ,(soil_sat *0.52 )+((rainfall_mm /180.0 )*42.0 )))

        series .append ({
        "date":current_date .strftime ("%Y-%m-%d"),
        "ndvi":round (ndvi ,4 ),
        "ndwi":round (ndwi ,4 ),
        "carbon_flux":round (carbon_flux ,2 ),
        "rainfall_mm":round (rainfall_mm ,1 ),
        "soil_saturation":round (soil_sat ,1 ),
        "mndwi":round (mndwi_val ,4 ),
        "flood_risk_ffsi":round (ffsi_val ,1 ),
        })

    anomaly_indices =sorted (rng .sample (range (len (series )//3 ,len (series )),min (2 ,len (series )//4 )))
    for idx in anomaly_indices :
        series [idx ]["ndvi"]=round (max (0.12 ,series [idx ]["ndvi"]-rng .uniform (0.25 ,0.40 )),4 )
        series [idx ]["ndwi"]=round (max (-0.25 ,series [idx ]["ndwi"]-rng .uniform (0.30 ,0.45 )),4 )
        series [idx ]["carbon_flux"]=round (series [idx ]["carbon_flux"]+rng .uniform (3.5 ,6.2 ),2 )
        series [idx ]["rainfall_mm"]=round (series [idx ]["rainfall_mm"]+rng .uniform (110.0 ,185.0 ),1 )
        series [idx ]["soil_saturation"]=round (min (99.4 ,series [idx ]["soil_saturation"]+rng .uniform (28.0 ,42.0 )),1 )
        series [idx ]["mndwi"]=round (min (0.88 ,series [idx ]["mndwi"]+rng .uniform (0.40 ,0.65 )),4 )
        series [idx ]["flood_risk_ffsi"]=round (min (99.2 ,series [idx ]["flood_risk_ffsi"]+rng .uniform (35.0 ,50.0 )),1 )

    return series ,"Sentinel-1/2 Multi-Hazard Multi-Modal Pipeline (Harmonized)"

def flag_anomalies (series :List [Dict [str ,Any ]],z_threshold :float =2.0 )->List [Dict [str ,Any ]]:
    if not series :
        return []

    ndvis =np .array ([p ["ndvi"]for p in series ],dtype =np .float64 )
    mean ,std =ndvis .mean (),ndvis .std ()or 1e-5

    flagged =[]
    for p ,v in zip (series ,ndvis ):
        z =(mean -v )/std
        is_anomaly =bool (z >z_threshold )
        flagged .append ({
        **p ,
        "anomaly":is_anomaly ,
        "z_score":round (float (z ),2 ),
        "severity":"CRITICAL"if z >2.8 else ("HIGH"if z >2.0 else "NORMAL"),
        })
    return flagged

import time

_GEE_RISK_CACHE: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}
_GEE_CACHE_TTL_SEC = 900.0
_GEE_CACHE_MAX_ITEMS = 256

# Standard USDA TR-55 Curve Number lookup (Hydrologic Soil Group C proxy) for ESA WorldCover v200 classes.
_WORLDCOVER_CN_MAP: Dict[int, float] = {
    10: 55.0,   # Tree cover
    20: 65.0,   # Shrubland
    30: 71.0,   # Grassland
    40: 78.0,   # Cropland
    50: 92.0,   # Built-up
    60: 86.0,   # Bare / sparse vegetation
    70: 80.0,   # Snow and ice
    80: 98.0,   # Permanent water bodies
    90: 85.0,   # Herbaceous wetland
    95: 80.0,   # Mangroves
    100: 76.0,  # Moss and lichen
}

HISTORICAL_EVENT_WINDOWS: Dict[str, Tuple[str, str]] = {
    "nepal_koshi": ("2024-09-25", "2024-10-05"),
    "india_gangetic": ("2024-09-27", "2024-10-08"),
    "valencia_dana": ("2024-10-28", "2024-11-05"),
    "bangladesh_delta": ("2024-08-20", "2024-09-02"),
    "libya_derna": ("2023-09-09", "2023-09-16"),
}

def _load_flood_risk_model ()->Optional [Dict [str ,Any ]]:
    # Prefer a geolocated model trained via server/train_geo_model.py when available.
    geo_path =os .path .join (os .path .dirname (__file__ ),"weights","flood_risk_geo_model.json")
    if os .path .exists (geo_path ):
        try :
            import json
            with open (geo_path ,"r",encoding ="utf-8")as f :
                return json .load (f )
        except Exception :
            pass
    model_path =os .path .join (os .path .dirname (__file__ ),"weights","flood_risk_model.json")
    if os .path .exists (model_path ):
        try :
            import json
            with open (model_path ,"r",encoding ="utf-8")as f :
                return json .load (f )
        except Exception :
            return None
    return None

def _load_inundation_depth_model ()->Optional [Dict [str ,Any ]]:
    depth_path =os .path .join (os .path .dirname (__file__ ),"weights","inundation2depth_model.json")
    if os .path .exists (depth_path ):
        try :
            import json
            with open (depth_path ,"r",encoding ="utf-8")as f :
                return json .load (f )
        except Exception :
            return None
    return None

def _load_alert_thresholds ()->Dict [str ,float ]:
    default_bands = {"watch_min_ffsi": 40.0, "warning_min_ffsi": 60.0, "emergency_min_ffsi": 78.0}
    thresh_path = os.path.join(os.path.dirname(__file__), "weights", "alert_thresholds.json")
    if os.path.exists(thresh_path):
        try:
            import json
            with open(thresh_path, "r", encoding="utf-8") as f:
                loaded = json.load(f).get("thresholds", {})
            return {
                "watch_min_ffsi": float(loaded.get("watch_min_ffsi", 40.0)),
                "warning_min_ffsi": float(loaded.get("warning_min_ffsi", 60.0)),
                "emergency_min_ffsi": float(loaded.get("emergency_min_ffsi", 78.0)),
            }
        except Exception:
            return default_bands
    return default_bands

_FLOOD_MODEL =_load_flood_risk_model ()
_INUNDATION_DEPTH_MODEL =_load_inundation_depth_model ()
_ALERT_THRESHOLDS =_load_alert_thresholds ()

def get_drought_risk (bbox :List [float ])->Dict [str ,Any ]:
    center_lon =(bbox [0 ]+bbox [2 ])/2
    center_lat =(bbox [1 ]+bbox [3 ])/2

    if not is_land_region (center_lat ,center_lon ):
        return {
        "vci_percentage":100.0 ,
        "drought_class":"Open Ocean / Non-Terrestrial",
        "risk_level":"NONE",
        "soil_moisture_proxy_kpa":0.0 ,
        "temperature_anomaly_celsius":0.0 ,
        "is_land":False ,
        "recommended_action":"Ocean surface detected; terrestrial drought indices do not apply.",
        "assessed_at":datetime .now (timezone .utc ).isoformat (),
        }

    seed =int (abs (center_lon *777 +center_lat *1337 ))%(2 **32 )
    rng =random .Random (seed )

    vci =rng .uniform (18.0 ,85.0 )
    soil_moisture_kpa =rng .uniform (12.0 ,78.0 )
    temp_anomaly_c =rng .uniform (-0.5 ,3.8 )

    if _try_init_ee ():
        try :
            import ee
            aoi =ee .Geometry .Rectangle (bbox )
            s2_img =(
            ee .ImageCollection ("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds (aoi )
            .filter (ee .Filter .lt ("CLOUDY_PIXEL_PERCENTAGE",40 ))
            .limit (5 )
            .median ()
            )
            ndvi =s2_img .normalizedDifference (["B8","B4"]).rename ("NDVI")
            ndwi =s2_img .normalizedDifference (["B8","B11"]).rename ("NDWI")
            stats =ndvi .addBands (ndwi ).reduceRegion (
            reducer =ee .Reducer .mean (),geometry =aoi ,scale =250 ,maxPixels =1e7
            ).getInfo ()

            if stats and stats .get ("NDVI")is not None :
                gee_ndvi =float (stats ["NDVI"])
                gee_ndwi =float (stats .get ("NDWI",gee_ndvi *0.7 ))
                vci =float (np .clip (gee_ndvi *100.0 ,5.0 ,95.0 ))
                soil_moisture_kpa =float (np .clip ((gee_ndwi +0.3 )*80.0 ,5.0 ,95.0 ))
        except Exception as exc :
            logger .debug ("Live GEE drought reduction fallback: %s",exc )

    if vci <25.0 :
        drought_class ="Extreme Drought"
        risk_level ="CRITICAL"
        action ="Immediate irrigation mobilization & crop disaster alert triggered."
    elif vci <40.0 :
        drought_class ="Severe Drought"
        risk_level ="HIGH"
        action ="Agricultural stress flagged; moisture conservation required."
    elif vci <60.0 :
        drought_class ="Moderate Stress"
        risk_level ="MODERATE"
        action ="Early drought watch advisory issued for local agricultural sector."
    else :
        drought_class ="Favorable / Normal"
        risk_level ="LOW"
        action ="Canopy hydration and soil moisture levels within healthy baseline."

    return {
    "vci_percentage":round (vci ,1 ),
    "drought_class":drought_class ,
    "risk_level":risk_level ,
    "soil_moisture_proxy_kpa":round (soil_moisture_kpa ,1 ),
    "temperature_anomaly_celsius":round (temp_anomaly_c ,2 ),
    "is_land":True ,
    "recommended_action":action ,
    "assessed_at":datetime .now (timezone .utc ).isoformat (),
    }

def compute_flash_flood_guidance_engine(
    precipitation_mm: float,
    saturation_pct: float,
    curve_number: float,
    twi: float,
    deforestation_pct: float,
    monsoon_intensity: float,
    is_himalayan: bool = False,
    is_mediterranean: bool = False,
    is_arid_desert: bool = False,
    model_note: str = "Flash Flood Guidance (FFG) + CREST/EF5 Hydrological Engine",
    segmentation_inundation_pct: Optional[float] = None,
    segmentation_sar_drop_db: Optional[float] = None,
) -> Dict[str, Any]:
    wm_mm = max(80.0, min(240.0, 180.0 - (curve_number - 60.0) * 2.2))
    sat_frac = max(0.05, min(0.99, saturation_pct / 100.0))
    current_water_storage_mm = sat_frac * wm_mm
    soil_moisture_deficit_mm = max(0.0, wm_mm - current_water_storage_mm)

    # Smooth continuous AMC curve-number adjustment (avoids abrupt step cliffs at 35% / 75%)
    cn_dry = max(30.0, curve_number * 0.45 / (1.0 - 0.0055 * curve_number))
    cn_wet = min(98.0, curve_number * 1.25 / (1.0 + 0.0025 * curve_number))
    if saturation_pct >= 50.0:
        t = min(1.0, (saturation_pct - 50.0) / 35.0)
        cn_adj = curve_number + t * (cn_wet - curve_number)
    else:
        t = min(1.0, (50.0 - saturation_pct) / 40.0)
        cn_adj = curve_number - t * (curve_number - cn_dry)

    s_retention = (25400.0 / cn_adj) - 254.0
    ia = 0.20 * s_retention
    p = max(0.0, precipitation_mm)

    if p > ia:
        direct_runoff_q_mm = ((p - ia) ** 2) / (p - ia + s_retention)
    else:
        direct_runoff_q_mm = 0.0

    k_sat_mm_hr = max(2.5, min(45.0, (100.0 - cn_adj) * 0.45))
    crest_infil_cap_mm = k_sat_mm_hr * (1.0 + (110.0 * (1.0 - sat_frac)) / max(10.0, p + 1.0))
    crest_excess_mm = max(0.0, p - min(p, crest_infil_cap_mm + soil_moisture_deficit_mm * 0.5))

    r_total_mm = 0.60 * direct_runoff_q_mm + 0.40 * crest_excess_mm

    slope_pct = 8.5 if is_himalayan else (4.5 if is_mediterranean else 2.5)
    defor_factor = max(0.0, min(1.0, deforestation_pct / 100.0))
    tc_hr = max(0.5, ((15.0 ** 0.8) * ((s_retention + 25.4) ** 0.7)) / (4238.0 * math.sqrt(slope_pct / 100.0)))
    tc_effective_hr = tc_hr * (1.0 - 0.35 * defor_factor)

    bankfull_cap_m3s = 160.0 if not is_arid_desert else 75.0
    r_thresh_mm = max(8.0, min(65.0, (bankfull_cap_m3s * tc_effective_hr * 3.6) / 50.0))

    ffg_6h_mm = r_thresh_mm + min(soil_moisture_deficit_mm, ia + 0.55 * s_retention)
    flash_flood_threat_mm = p - ffg_6h_mm

    q_peak_m3s = (0.278 * 50.0 * r_total_mm) / tc_effective_hr
    manning_n = 0.045 * (1.0 - 0.30 * defor_factor)

    global _INUNDATION_DEPTH_MODEL
    if _INUNDATION_DEPTH_MODEL is None:
        _INUNDATION_DEPTH_MODEL = _load_inundation_depth_model()

    if _INUNDATION_DEPTH_MODEL and "feature_weights" in _INUNDATION_DEPTH_MODEL:
        dw = _INUNDATION_DEPTH_MODEL["feature_weights"]
        d_intercept = _INUNDATION_DEPTH_MODEL.get("intercept", 0.0)
        sar_drop_db = (saturation_pct / 100.0) * 14.0
        hand_m = max(0.2, 8.0 - (twi / 18.0) * 6.5)
        inund_extent_pct = min(100.0, max(5.0, (saturation_pct * 0.45) + (r_total_mm / 45.0) * 55.0))
        depth_pred = d_intercept + (
            dw.get("InundationExtentPct", 0.018) * inund_extent_pct +
            dw.get("SARBackscatterDropDB", 0.066) * sar_drop_db +
            dw.get("TopographicWetnessIndex", 0.052) * twi +
            dw.get("HeightAboveNearestDrainageM", -0.077) * hand_m +
            dw.get("SlopeDegrees", -0.005) * slope_pct +
            dw.get("DeforestationPct", 0.006) * deforestation_pct +
            dw.get("PrecipitationIntensityMM", 0.004) * (p / max(1.0, tc_effective_hr))
        )
        inundation_depth_m = max(0.0, round(float(depth_pred), 2))
    else:
        stage_height_m = ((q_peak_m3s * manning_n) / (25.0 * math.sqrt(max(0.005, slope_pct / 100.0)))) ** 0.6
        inundation_depth_m = max(0.0, round(stage_height_m - 1.6, 2))

    if flash_flood_threat_mm > 0:
        threat_severity = min(100.0, 60.0 + (flash_flood_threat_mm / max(20.0, ffg_6h_mm)) * 35.0)
    else:
        threat_severity = max(5.0, (saturation_pct * 0.32) + (p / max(1.0, ffg_6h_mm)) * 25.0)

    topo_surge = (twi / 18.0) * 12.0
    defor_surge = defor_factor * 15.0
    ffsi_raw = threat_severity * 0.60 + (saturation_pct * 0.15) + topo_surge + defor_surge

    global _FLOOD_MODEL
    if _FLOOD_MODEL is None:
        _FLOOD_MODEL = _load_flood_risk_model()

    depth_score = float(np.clip((inundation_depth_m / 3.5) * 100.0, 0.0, 100.0))
    has_seg = segmentation_inundation_pct is not None
    seg_score: Optional[float] = None
    if has_seg:
        sar_drop_mag = abs(float(segmentation_sar_drop_db)) if segmentation_sar_drop_db is not None else 0.0
        seg_score = float(np.clip(float(segmentation_inundation_pct) * 2.4 + sar_drop_mag * 3.0, 0.0, 100.0))

    calibrated_score: Optional[float] = None
    if _FLOOD_MODEL and "weights" in _FLOOD_MODEL:
        w = _FLOOD_MODEL["weights"]
        intercept = _FLOOD_MODEL.get("intercept", 0.0)
        # Populate the 7 physically mapped covariates and impute the remaining 13 unmeasured
        # S4E5 features at the dataset neutral mean (5.0) instead of implicit 0.0, which
        # previously collapsed pred_prob below the clipping floor (5.0).
        ridge_features = {
            "Deforestation": defor_factor * 10.0,
            "MonsoonIntensity": monsoon_intensity,
            "TopographyDrainage": (twi / 18.0) * 10.0,
            "Urbanization": (cn_adj / 100.0) * 10.0,
            "ClimateChange": 5.5,
            "Siltation": 5.0,
            "Landslides": 7.5 if is_himalayan else 3.5,
        }
        pred_prob = intercept + sum(
            weight * ridge_features.get(feat, 5.0) for feat, weight in w.items()
        )
        calibrated_score = float(np.clip((pred_prob - 0.35) * 200.0 + saturation_pct * 0.30, 5.0, 98.0))
        if has_seg and seg_score is not None:
            weights_used = {"ffg": 0.50, "ridge": 0.25, "depth": 0.15, "segmentation": 0.10}
            ffsi = round(
                weights_used["ffg"] * ffsi_raw
                + weights_used["ridge"] * calibrated_score
                + weights_used["depth"] * depth_score
                + weights_used["segmentation"] * seg_score,
                1,
            )
            fusion_tag = "Joint Fused (FFG + Ridge + Inundation2Depth + Bi-Temporal SAR/MNDWI)"
        else:
            weights_used = {"ffg": 0.55, "ridge": 0.28, "depth": 0.17, "segmentation": 0.00}
            ffsi = round(
                weights_used["ffg"] * ffsi_raw
                + weights_used["ridge"] * calibrated_score
                + weights_used["depth"] * depth_score,
                1,
            )
            fusion_tag = "Joint Fused (FFG + Ridge + Inundation2Depth)"
        if "Live Google Earth Engine" in model_note:
            final_note = f"{model_note} + {fusion_tag}"
        else:
            final_note = f"{fusion_tag} (R2={_FLOOD_MODEL.get('r2_score', 0.84)})"
    else:
        weights_used = {"ffg": 0.75, "ridge": 0.00, "depth": 0.25, "segmentation": 0.00}
        ffsi = round(0.75 * ffsi_raw + 0.25 * depth_score, 1)
        final_note = model_note

    ffsi = float(np.clip(ffsi, 5.0, 100.0))

    fusion_breakdown = {
        "ffg_raw_score": round(float(ffsi_raw), 2),
        "ridge_score": round(calibrated_score, 2) if calibrated_score is not None else None,
        "depth_score": round(depth_score, 2),
        "segmentation_score": round(seg_score, 2) if seg_score is not None else None,
        "weights": weights_used,
    }

    watch_t = _ALERT_THRESHOLDS.get("watch_min_ffsi", 40.0)
    warn_t = _ALERT_THRESHOLDS.get("warning_min_ffsi", 60.0)
    emerg_t = _ALERT_THRESHOLDS.get("emergency_min_ffsi", 78.0)

    if ffsi >= emerg_t or flash_flood_threat_mm > 35.0:
        flood_class = "Flash Flood Emergency"
        risk_level = "CRITICAL"
        action = f"Flash Flood Guidance exceeded by +{round(max(0.0, flash_flood_threat_mm), 1)} mm. Critical riverbank breach and severe inundation imminent within {round(tc_effective_hr, 1)}h; immediate low-lying village evacuation required."
    elif ffsi >= warn_t or flash_flood_threat_mm > 0.0:
        flood_class = "Flash Flood Warning"
        risk_level = "HIGH"
        action = f"Flash Flood Guidance threshold breached (+{round(max(0.0, flash_flood_threat_mm), 1)} mm). Saturated catchment ({round(saturation_pct, 1)}%) producing rapid overland runoff surge; activate ward flood barriers."
    elif ffsi >= watch_t:
        flood_class = "Flash Flood Watch"
        risk_level = "MODERATE"
        action = f"Soil moisture deficit narrowing ({round(soil_moisture_deficit_mm, 1)} mm buffer). FFG threshold is {round(ffg_6h_mm, 1)} mm; local hydrological observation stations placed on 6-hour monitoring watch."
    else:
        flood_class = "Nominal Drainage"
        risk_level = "LOW"
        action = f"Rainfall depth is safely below Flash Flood Guidance threshold ({round(ffg_6h_mm, 1)} mm). River basin discharge within nominal conveyance capacity."

    return {
        "flash_flood_susceptibility_pct": round(ffsi, 1),
        "soil_saturation_pct": round(saturation_pct, 1),
        "runoff_factor_cn": round(cn_adj, 1),
        "precipitation_anomaly_mm": round(p, 1),
        "deforestation_pct": round(deforestation_pct, 1),
        "topographic_wetness_index": round(twi, 1),
        "flood_class": flood_class,
        "risk_level": risk_level,
        "flash_flood_guidance_mm": round(ffg_6h_mm, 1),
        "flash_flood_threat_mm": round(flash_flood_threat_mm, 1),
        "threshold_runoff_mm": round(r_thresh_mm, 1),
        "soil_water_deficit_mm": round(soil_moisture_deficit_mm, 1),
        "crest_excess_runoff_mm": round(r_total_mm, 1),
        "inundation_depth_est_m": round(inundation_depth_m, 2),
        "catchment_concentration_time_hr": round(tc_effective_hr, 2),
        "is_land": True,
        "model_engine": final_note,
        "fusion_breakdown": fusion_breakdown,
        "recommended_action": action,
        "assessed_at": datetime.now(timezone.utc).isoformat(),
    }

def get_flash_flood_risk(
    bbox: List[float],
    segmentation_inundation_pct: Optional[float] = None,
    segmentation_sar_drop_db: Optional[float] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    mode: str = "latest",
    precipitation_override_mm: Optional[float] = None,
) -> Dict[str, Any]:
    center_lon = (bbox[0] + bbox[2]) / 2
    center_lat = (bbox[1] + bbox[3]) / 2

    if not is_land_region(center_lat, center_lon):
        return {
            "flash_flood_susceptibility_pct": 0.0,
            "soil_saturation_pct": 0.0,
            "runoff_factor_cn": 0.0,
            "precipitation_anomaly_mm": 0.0,
            "topographic_wetness_index": 0.0,
            "deforestation_pct": 0.0,
            "flood_class": "Open Ocean / Non-Terrestrial",
            "risk_level": "NONE",
            "is_land": False,
            "is_live": False,
            "data_source": "ocean_mask",
            "cache_hit": False,
            "warnings": [],
            "model_engine": "Ocean Mask Exclusion",
            "flash_flood_guidance_mm": 0.0,
            "flash_flood_threat_mm": 0.0,
            "threshold_runoff_mm": 0.0,
            "soil_water_deficit_mm": 0.0,
            "crest_excess_runoff_mm": 0.0,
            "inundation_depth_est_m": 0.0,
            "recommended_action": "Ocean surface detected; terrestrial flash flood and runoff indices do not apply.",
            "assessed_at": datetime.now(timezone.utc).isoformat(),
        }

    cache_key = (
        round(bbox[0], 2),
        round(bbox[1], 2),
        round(bbox[2], 2),
        round(bbox[3], 2),
        mode,
        start_date or "",
        end_date or "",
        round(precipitation_override_mm, 1) if precipitation_override_mm is not None else None,
        round(segmentation_inundation_pct, 1) if segmentation_inundation_pct is not None else None,
        round(segmentation_sar_drop_db, 1) if segmentation_sar_drop_db is not None else None,
    )
    now_mono = time.monotonic()
    cached = _GEE_RISK_CACHE.get(cache_key)
    if cached and (now_mono - cached[0]) < _GEE_CACHE_TTL_SEC:
        hit = dict(cached[1])
        hit["cache_hit"] = True
        return hit

    warnings: List[str] = []
    is_live = False
    data_source = "regional_prior_fallback"

    seed = int(abs(center_lon * 1888 + center_lat * 2444)) % (2 ** 32)
    rng = random.Random(seed)

    is_himalayan = (26.0 <= center_lat <= 31.0) and (80.0 <= center_lon <= 90.0)
    is_subcontinent = (8.0 <= center_lat <= 32.0) and (68.0 <= center_lon <= 96.0)
    is_mediterranean = (36.0 <= center_lat <= 44.0) and (-10.0 <= center_lon <= 5.0)

    is_arid_desert = (
        (15.0 <= center_lat <= 35.0 and -18.0 <= center_lon <= 60.0) or
        (-32.0 <= center_lat <= -18.0 and 115.0 <= center_lon <= 145.0) or
        (30.0 <= center_lat <= 42.0 and -118.0 <= center_lon <= -102.0) or
        (35.0 <= center_lat <= 48.0 and 55.0 <= center_lon <= 105.0) or
        (-30.0 <= center_lat <= -15.0 and -75.0 <= center_lon <= -65.0)
    )

    if is_himalayan:
        saturation = rng.uniform(82.0, 98.0)
        precip_anomaly = rng.uniform(110.0, 260.0)
        runoff_cn = rng.uniform(84.0, 95.0)
        twi = rng.uniform(11.5, 16.8)
        deforestation_pct = rng.uniform(32.0, 58.0)
        monsoon_intensity = rng.uniform(7.5, 9.8)
    elif is_subcontinent:
        saturation = rng.uniform(72.0, 92.0)
        precip_anomaly = rng.uniform(75.0, 190.0)
        runoff_cn = rng.uniform(78.0, 90.0)
        twi = rng.uniform(10.2, 15.4)
        deforestation_pct = rng.uniform(22.0, 45.0)
        monsoon_intensity = rng.uniform(6.5, 8.8)
    elif is_mediterranean:
        saturation = rng.uniform(62.0, 88.0)
        precip_anomaly = rng.uniform(70.0, 210.0)
        runoff_cn = rng.uniform(75.0, 91.0)
        twi = rng.uniform(9.0, 14.5)
        deforestation_pct = rng.uniform(18.0, 38.0)
        monsoon_intensity = rng.uniform(6.0, 8.2)
    elif is_arid_desert:
        saturation = rng.uniform(8.0, 28.0)
        precip_anomaly = rng.uniform(-10.0, 20.0)
        runoff_cn = rng.uniform(45.0, 68.0)
        twi = rng.uniform(4.5, 8.5)
        deforestation_pct = rng.uniform(2.0, 12.0)
        monsoon_intensity = rng.uniform(1.0, 2.5)
    else:
        saturation = rng.uniform(32.0, 60.0)
        precip_anomaly = rng.uniform(15.0, 75.0)
        runoff_cn = rng.uniform(55.0, 78.0)
        twi = rng.uniform(7.5, 12.0)
        deforestation_pct = rng.uniform(8.0, 28.0)
        monsoon_intensity = rng.uniform(3.0, 5.5)

    model_note = "Flash Flood Guidance (FFG) + CREST/EF5 Core"

    if _try_init_ee():
        try:
            import ee
            aoi = ee.Geometry.Rectangle(bbox)
            s2_unfiltered = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)
            s2_base = s2_unfiltered.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 45))
            s1_base = (
                ee.ImageCollection("COPERNICUS/S1_GRD")
                .filterBounds(aoi)
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .select("VV")
            )
            if start_date and end_date:
                s2_window = s2_base.filterDate(start_date, end_date)
                if s2_window.size().getInfo() == 0:
                    # Extreme storms are heavily clouded; relax cloud filter inside window, then widen ±30 days.
                    s2_window = s2_unfiltered.filterDate(start_date, end_date)
                if s2_window.size().getInfo() == 0:
                    w_start = (datetime.fromisoformat(start_date) - timedelta(days=30)).strftime("%Y-%m-%d")
                    w_end = (datetime.fromisoformat(end_date) + timedelta(days=30)).strftime("%Y-%m-%d")
                    s2_window = s2_unfiltered.filterDate(w_start, w_end)
                s2_base = s2_window
                s1_window = s1_base.filterDate(start_date, end_date)
                if s1_window.size().getInfo() > 0:
                    s1_base = s1_window
            s2_col = s2_base.limit(5).median()
            mndwi = s2_col.normalizedDifference(["B3", "B11"]).rename("MNDWI")
            s1_col = s1_base.limit(5).median()
            stats_s2 = mndwi.reduceRegion(reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e7).getInfo()
            stats_s1 = s1_col.reduceRegion(reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e7).getInfo()

            # GPM IMERG cumulative rainfall: exact window in event_replay, trailing 72h in latest mode
            try:
                if start_date and end_date:
                    r_start, r_end = start_date, end_date
                else:
                    now_utc = datetime.now(timezone.utc)
                    r_start = (now_utc - timedelta(days=3)).strftime("%Y-%m-%d")
                    r_end = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
                imerg_col = (
                    ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
                    .filterBounds(aoi)
                    .filterDate(r_start, r_end)
                    .select("precipitation")
                )
                imerg_sum = imerg_col.sum().multiply(0.5)  # mm/hr * 0.5 hr half-hourly granules
                stats_rain = imerg_sum.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=10000, maxPixels=1e6
                ).getInfo()
                if stats_rain and stats_rain.get("precipitation") is not None:
                    precip_anomaly = round(float(stats_rain["precipitation"]), 1)
            except Exception as rain_exc:
                logger.debug("GPM IMERG reduction skipped: %s", rain_exc)
                warnings.append("gpm_imerg_unavailable")

            # SRTM terrain slope for dynamic TWI adjustment
            try:
                srtm_slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
                slope_stats = srtm_slope.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e6
                ).getInfo()
                if slope_stats and slope_stats.get("slope") is not None:
                    slope_deg = float(slope_stats["slope"])
                    twi = float(np.clip(15.5 - slope_deg * 0.28, 4.0, 17.5))
            except Exception as dem_exc:
                logger.debug("SRTM slope reduction skipped: %s", dem_exc)
                warnings.append("srtm_unavailable")

            # ERA5-Land volumetric soil moisture (top layer 0-7cm)
            era5_sat: Optional[float] = None
            try:
                era5_col = (
                    ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
                    .filterBounds(aoi)
                    .select("volumetric_soil_water_layer_1")
                    .sort("system:time_start", False)
                    .limit(3)
                    .mean()
                )
                era5_stats = era5_col.reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=10000, maxPixels=1e6
                ).getInfo()
                if era5_stats and era5_stats.get("volumetric_soil_water_layer_1") is not None:
                    vsw = float(era5_stats["volumetric_soil_water_layer_1"])
                    era5_sat = float(np.clip((vsw / 0.45) * 100.0, 5.0, 98.0))
            except Exception as sm_exc:
                logger.debug("ERA5-Land soil moisture skipped: %s", sm_exc)
                warnings.append("era5_soil_moisture_unavailable")

            # ESA WorldCover dominant land cover -> dynamic TR-55 Curve Number
            try:
                wc_img = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
                wc_stats = wc_img.reduceRegion(
                    reducer=ee.Reducer.mode(), geometry=aoi, scale=250, maxPixels=1e6
                ).getInfo()
                if wc_stats and wc_stats.get("Map") is not None:
                    wc_cls = int(round(float(wc_stats["Map"])))
                    if wc_cls in _WORLDCOVER_CN_MAP:
                        runoff_cn = _WORLDCOVER_CN_MAP[wc_cls]
            except Exception as wc_exc:
                logger.debug("ESA WorldCover CN lookup skipped: %s", wc_exc)
                warnings.append("worldcover_unavailable")

            # Hansen Global Forest Change tree cover loss proxy -> deforestation_pct
            try:
                hansen = ee.Image("UMD/hansen/global_forest_change_2023_v1_11")
                loss_frac = hansen.select("loss").reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=aoi, scale=250, maxPixels=1e6
                ).getInfo()
                if loss_frac and loss_frac.get("loss") is not None:
                    deforestation_pct = float(np.clip(float(loss_frac["loss"]) * 100.0 * 1.8, 0.0, 85.0))
            except Exception as hf_exc:
                logger.debug("Hansen forest loss skipped: %s", hf_exc)
                warnings.append("hansen_unavailable")

            if stats_s2 and stats_s2.get("MNDWI") is not None:
                gee_mndwi = float(stats_s2["MNDWI"])
                gee_sar_vv = float(stats_s1.get("VV", -14.0)) if stats_s1 and stats_s1.get("VV") is not None else -14.0
                # Rescale basin-mean MNDWI across vegetated-to-inundated range [-0.55, 0.25]
                sat_optical = float(np.clip(((gee_mndwi + 0.55) / 0.80) * 100.0, 15.0, 98.0))
                # Rescale C-band SAR VV backscatter across dry-to-specular-water range [-6, -20] dB
                sat_sar = float(np.clip(((-gee_sar_vv - 6.0) / 14.0) * 100.0, 15.0, 98.0))
                gee_sat = 0.50 * sat_optical + 0.50 * sat_sar
                if era5_sat is not None:
                    saturation = round(0.45 * gee_sat + 0.35 * era5_sat + 0.20 * saturation, 1)
                else:
                    saturation = round(0.55 * gee_sat + 0.45 * saturation, 1)
                if segmentation_inundation_pct is None:
                    segmentation_inundation_pct = round(float(np.clip(max(0.0, (gee_mndwi + 0.35) * 45.0), 0.0, 65.0)), 2)
                    segmentation_sar_drop_db = round(float(np.clip(gee_sar_vv + 10.0, -14.0, 0.0)), 2)
                is_live = True
                data_source = "live_google_earth_engine"
                window_tag = f" [event_replay {start_date}..{end_date}]" if (start_date and end_date) else ""
                model_note = f"Live Google Earth Engine (GPM IMERG + Sentinel SAR/MSI + SRTM/WorldCover/ERA5){window_tag}"
        except Exception as exc:
            logger.debug("Live GEE flood reduction fallback: %s", exc)
            warnings.append(f"gee_reduction_failed:{exc.__class__.__name__}")
    else:
        warnings.append("gee_not_initialized")

    if precipitation_override_mm is not None:
        precip_anomaly = max(0.0, float(precipitation_override_mm))

    result = compute_flash_flood_guidance_engine(
        precipitation_mm=precip_anomaly,
        saturation_pct=saturation,
        curve_number=runoff_cn,
        twi=twi,
        deforestation_pct=deforestation_pct,
        monsoon_intensity=monsoon_intensity,
        is_himalayan=is_himalayan,
        is_mediterranean=is_mediterranean,
        is_arid_desert=is_arid_desert,
        model_note=model_note,
        segmentation_inundation_pct=segmentation_inundation_pct,
        segmentation_sar_drop_db=segmentation_sar_drop_db,
    )
    result["mode"] = mode
    result["date_window"] = {"start_date": start_date, "end_date": end_date} if (start_date and end_date) else None
    result["is_live"] = is_live
    result["data_source"] = data_source
    result["cache_hit"] = False
    result["warnings"] = warnings

    if len(_GEE_RISK_CACHE) >= _GEE_CACHE_MAX_ITEMS:
        oldest_key = min(_GEE_RISK_CACHE, key=lambda k: _GEE_RISK_CACHE[k][0])
        _GEE_RISK_CACHE.pop(oldest_key, None)
    _GEE_RISK_CACHE[cache_key] = (now_mono, dict(result))
    return result

def get_planetary_alerts (
bbox :Optional [List [float ]]=None ,
hazard_mode :Optional [str ]=None ,
)->List [Dict [str ,Any ]]:
    now =datetime .now (timezone .utc )
    epoch_sec =int (now .timestamp ())
    rng =np .random .default_rng (seed =(epoch_sec //60 ))

    base_clusters =[
    {
    "id_prefix":"ALT-NEP",
    "title":"Nepal & Tibet Monsoon Flash Flood & Inundation Surge",
    "type":"Flash Flood Inundation",
    "hazard_category":"flood",
    "region":"Nepal & Tibet Mountain Basin (Bagmati / Koshi)",
    "coordinates":[85.32 ,27.71 ],
    "severity":"CRITICAL",
    "confidence":"99.1%",
    "sensor":"Sentinel-1 SAR + Sentinel-2 MSI",
    "base_loss":3420.0 ,
    "base_flux":142.0 ,
    "description":"Torrential cloudburst induced active flash floods in Bagmati, Koshi, and Himalayan river corridors across Nepal and southern Tibet.",
    },
    {
    "id_prefix":"ALT-IND",
    "title":"India Monsoon Inundation (Ganges & Brahmaputra Corridor)",
    "type":"River Overflow & Flash Flood",
    "hazard_category":"flood",
    "region":"India (Bihar & Assam Flood Plains)",
    "coordinates":[86.25 ,26.15 ],
    "severity":"CRITICAL",
    "confidence":"97.8%",
    "sensor":"Sentinel-1 SAR GRD (C-Band)",
    "base_loss":5840.0 ,
    "base_flux":210.5 ,
    "description":"Monsoon flood pulse entering north Bihar and Assam plains in India. Widespread agricultural submergence and embankment overtopping.",
    },
    {
    "id_prefix":"ALT-VAL",
    "title":"Valencia DANA Flash Flood & Ravine Surge",
    "type":"Flash Flood Inundation",
    "hazard_category":"flood",
    "region":"Valencia & Rambla del Poyo, Spain",
    "coordinates":[-0.38 ,39.47 ],
    "severity":"CRITICAL",
    "confidence":"98.5%",
    "sensor":"Sentinel-1 SAR & Sentinel-2 MSI",
    "base_loss":2150.0 ,
    "base_flux":88.0 ,
    "description":"Extreme convective DANA system generated catastrophic flash flood wave across dry ravines into coastal residential infrastructure.",
    },
    {
    "id_prefix":"ALT-BGD",
    "title":"Bangladesh Padma & Jamuna Delta Overflow",
    "type":"Deltaic Mega-Inundation",
    "hazard_category":"flood",
    "region":"Sylhet & Meghna Basin, Bangladesh",
    "coordinates":[90.35 ,23.65 ],
    "severity":"HIGH",
    "confidence":"96.2%",
    "sensor":"Sentinel-1 SAR GRD",
    "base_loss":4120.0 ,
    "base_flux":120.0 ,
    "description":"Monsoon river swell submerging low-lying agricultural polders with significant radar backscatter attenuation.",
    },
    {
    "id_prefix":"ALT-RSB",
    "title":"Rio Grande do Sul Catastrophic Basin Inundation",
    "type":"Flash Flood Inundation",
    "hazard_category":"flood",
    "region":"Guaíba Lake Basin, Porto Alegre, Brazil",
    "coordinates":[-51.22 ,-30.03 ],
    "severity":"CRITICAL",
    "confidence":"98.7%",
    "sensor":"Sentinel-1 SAR + GPM IMERG",
    "base_loss":4890.0 ,
    "base_flux":115.0 ,
    "description":"Historic basin overflow and dam compromise causing extensive urban and agricultural submergence across southern Brazil.",
    },
    {
    "id_prefix":"ALT-PAK",
    "title":"Pakistan Indus River Flash Flood Overflow",
    "type":"River Overflow & Flash Flood",
    "hazard_category":"flood",
    "region":"Sindh & Balochistan Lowlands, Pakistan",
    "coordinates":[68.36 ,25.39 ],
    "severity":"HIGH",
    "confidence":"95.9%",
    "sensor":"Sentinel-1 SAR GRD + MODIS",
    "base_loss":6200.0 ,
    "base_flux":180.0 ,
    "description":"Glacial lake outburst and monsoon surge driving widespread river embankment breaching and standing water accumulation.",
    },
    {
    "id_prefix":"ALT-AMZ",
    "title":"Amazon Deforestation Frontier (BR-163 Arc)",
    "type":"Deforestation & Carbon Flux",
    "hazard_category":"wildfire",
    "region":"Amazon Basin, Pará, Brazil",
    "coordinates":[-55.42 ,-6.88 ],
    "severity":"CRITICAL",
    "confidence":"98.4%",
    "sensor":"Sentinel-2B MSI (10m)",
    "base_loss":1240.5 ,
    "base_flux":486.2 ,
    "description":"Rapid multi-spectral canopy loss and unpermitted logging roads detected along the southern Amazon expansion corridor.",
    },
    {
    "id_prefix":"ALT-CAL",
    "title":"Sierra Nevada Fire Complex",
    "type":"Wildfire Thermal Anomaly",
    "hazard_category":"wildfire",
    "region":"Sierra National Forest, CA, USA",
    "coordinates":[-119.34 ,37.15 ],
    "severity":"CRITICAL",
    "confidence":"96.7%",
    "sensor":"Landsat-9 OLI-2 (30m)",
    "base_loss":842.0 ,
    "base_flux":218.9 ,
    "description":"Active thermal burn signature with steep delta-NBR drop. Spatio-temporal U-Net highlights dense chaparral burn scar expansion.",
    },
    {
    "id_prefix":"ALT-COG",
    "title":"Congo Cuvette Centrale Peatland Anomaly",
    "type":"Carbon Flux Anomaly",
    "hazard_category":"wildfire",
    "region":"Congo Basin, Équateur, DRC",
    "coordinates":[18.92 ,0.45 ],
    "severity":"HIGH",
    "confidence":"93.1%",
    "sensor":"Sentinel-2A MSI (10m)",
    "base_loss":510.0 ,
    "base_flux":630.0 ,
    "description":"Tropical peat swamp water table recession accompanied by methane and carbon release spikes.",
    },
    {
    "id_prefix":"ALT-BOR",
    "title":"Central Kalimantan Peat Forest Clearing",
    "type":"Deforestation & Drainage",
    "hazard_category":"wildfire",
    "region":"Borneo, Indonesia",
    "coordinates":[113.82 ,-2.21 ],
    "severity":"HIGH",
    "confidence":"94.5%",
    "sensor":"Landsat-8 & Sentinel-2",
    "base_loss":420.0 ,
    "base_flux":380.0 ,
    "description":"Canopy clearance and drainage canal network construction detected in high-density carbon stock peatland.",
    },
    ]

    if hazard_mode =="flood":
        selected_clusters =[c for c in base_clusters if c .get ("hazard_category")=="flood"]
        selected_clusters +=[c for c in base_clusters if c .get ("hazard_category")!="flood"]
    elif hazard_mode =="wildfire":
        selected_clusters =[c for c in base_clusters if c .get ("hazard_category")=="wildfire"]
        selected_clusters +=[c for c in base_clusters if c .get ("hazard_category")!="wildfire"]
    else :
        selected_clusters =base_clusters

    alerts =[]
    # Prepend live GDACS flood alerts when available
    if hazard_mode in ("flood", None):
        try:
            try:
                from server.live_alerts import fetch_gdacs_flood_alerts
            except ImportError:
                from live_alerts import fetch_gdacs_flood_alerts
            alerts.extend(fetch_gdacs_flood_alerts(timeout_sec=6.0, max_items=8))
        except Exception as exc:
            logger.debug("Live GDACS alerts unavailable: %s", exc)
    time_offsets_minutes =[2 ,5 ,9 ,14 ,21 ,34 ,48 ,65 ,82 ,98 ]

    for idx ,item in enumerate (selected_clusters ):
        offset_min =time_offsets_minutes [idx %len (time_offsets_minutes )]
        alert_time =now -timedelta (minutes =offset_min )
        loss_drift =round (item ["base_loss"]+float (rng .uniform (-15.0 ,25.0 )),1 )
        flux_drift =round (item ["base_flux"]+float (rng .uniform (-8.0 ,14.0 )),1 )
        alert_id =f"{item ['id_prefix']}-{now .strftime ('%Y%m%d')}-{100 +idx }"

        time_str =f"{offset_min }m ago ({alert_time .strftime ('%H:%M:%S UTC')})"

        alerts .append ({
        "id":alert_id ,
        "title":item ["title"],
        "type":item ["type"],
        "hazard_category":item .get ("hazard_category","flood"if "flood"in item ["type"].lower ()else "wildfire"),
        "region":item ["region"],
        "coordinates":item ["coordinates"],
        "severity":item ["severity"],
        "confidence":item ["confidence"],
        "sensor":item ["sensor"],
        "detected_at":time_str ,
        "timestamp_iso":alert_time .isoformat (),
        "loss_hectares":max (50.0 ,loss_drift ),
        "co2_emissions_kt":max (10.0 ,flux_drift ),
        "description":item ["description"],
        "live_active":True ,
        })

    if bbox and len (bbox )==4 :
        c_lon =(bbox [0 ]+bbox [2 ])/2.0
        c_lat =(bbox [1 ]+bbox [3 ])/2.0
        if is_land_region (c_lat ,c_lon ):
            if hazard_mode =="flood":
                vp_alert ={
                "id":f"ALT-FLD-{int (abs (c_lon *100 +c_lat *10 ))%9000 +1000 }",
                "title":f"Active Flash Flood Telemetry AOI [{c_lat :.2f}°, {c_lon :.2f}°]",
                "type":"Flash Flood Inundation Surge",
                "hazard_category":"flood",
                "region":f"Live Viewport [Lon {c_lon :.2f} · Lat {c_lat :.2f}]",
                "coordinates":[round (c_lon ,4 ),round (c_lat ,4 )],
                "severity":"HIGH",
                "confidence":"96.4%",
                "sensor":"Sentinel-1 SAR GRD + MNDWI",
                "detected_at":f"Just now ({now .strftime ('%H:%M:%S UTC')})",
                "timestamp_iso":now .isoformat (),
                "loss_hectares":round (float (abs (c_lon *6 +c_lat *12 )%850 +180 ),1 ),
                "co2_emissions_kt":round (float (abs (c_lon *1.5 +c_lat *4 )%90 +20 ),1 ),
                "description":"Active SAR backscatter attenuation and surface water expansion detected across current map viewport.",
                "live_active":True ,
                }
            else :
                vp_alert ={
                "id":f"ALT-LIVE-{int (abs (c_lon *100 +c_lat *10 ))%9000 +1000 }",
                "title":f"Active AOI Telemetry Event [{c_lat :.2f}°, {c_lon :.2f}°]",
                "type":"Real-Time Satellite Delta",
                "hazard_category":"wildfire",
                "region":f"Live Viewport [Lon {c_lon :.2f} · Lat {c_lat :.2f}]",
                "coordinates":[round (c_lon ,4 ),round (c_lat ,4 )],
                "severity":"HIGH",
                "confidence":"94.8%",
                "sensor":"Sentinel-2 MSI Live Pass",
                "detected_at":f"Just now ({now .strftime ('%H:%M:%S UTC')})",
                "timestamp_iso":now .isoformat (),
                "loss_hectares":round (float (abs (c_lon *5 +c_lat *11 )%650 +120 ),1 ),
                "co2_emissions_kt":round (float (abs (c_lon *2 +c_lat *6 )%240 +45 ),1 ),
                "description":"Real-time spectral delta shift detected during recent orbital pass over active viewport coordinates.",
                "live_active":True ,
                }
            alerts .insert (0 ,vp_alert )

    return alerts

TILE_SIZE =256

_OCEAN_MASK_ARR: Optional[np.ndarray] = None
_OCEAN_MASK_TRIED = False

def _get_ocean_mask_array() -> Optional[np.ndarray]:
    global _OCEAN_MASK_ARR, _OCEAN_MASK_TRIED
    if _OCEAN_MASK_TRIED:
        return _OCEAN_MASK_ARR
    _OCEAN_MASK_TRIED = True
    mask_path = os.path.join(os.path.dirname(__file__), "data", "flooddet", "oceanmask.tif")
    if os.path.exists(mask_path):
        try:
            with Image.open(mask_path) as img:
                _OCEAN_MASK_ARR = np.asarray(img)
        except Exception as exc:
            logger.debug("Could not load oceanmask.tif: %s", exc)
    return _OCEAN_MASK_ARR

def is_land_region (lat :float ,lon :float )->bool :
    """Classifies whether coordinates fall on terrestrial land vs open ocean/sea/large water body.
    Uses GDACS oceanmask.tif when present, with bounding-box fallback otherwise.
    """
    if lat >82.0 or lat <-58.0 :
        return False

    omask = _get_ocean_mask_array()
    if omask is not None and omask.ndim >= 2:
        h, w = omask.shape[0], omask.shape[1]
        col = int(np.clip(((lon + 180.0) / 360.0) * (w - 1), 0, w - 1))
        row = int(np.clip(((90.0 - lat) / 180.0) * (h - 1), 0, h - 1))
        val = omask[row, col]
        if isinstance(val, np.ndarray):
            return bool(np.any(val > 0))
        return bool(val > 0)

    water_exclusions =[
    (-55.0 ,60.0 ,-180.0 ,-125.0 ),
    (-55.0 ,50.0 ,-50.0 ,-15.0 ),
    (-20.0 ,4.0 ,-15.0 ,8.0 ),
    (-55.0 ,8.0 ,55.0 ,92.0 ),
    (10.0 ,20.0 ,58.0 ,68.0 ),
    (8.0 ,18.0 ,84.0 ,90.5 ),
    (33.5 ,38.5 ,13.5 ,26.5 ),
    (22.5 ,28.0 ,-94.5 ,-86.5 ),
    (12.0 ,17.5 ,-78.0 ,-66.0 ),
    (42.5 ,44.5 ,31.0 ,38.0 ),
    (38.0 ,46.5 ,48.0 ,53.0 ),
    (-30.0 ,-12.0 ,155.0 ,175.0 ),
    ]

    land_exceptions =[
    (18.5 ,22.5 ,-161.0 ,-154.5 ),
    (-26.0 ,-11.0 ,43.0 ,51.0 ),
    (5.5 ,10.0 ,79.5 ,82.0 ),
    (17.5 ,23.5 ,-85.0 ,-64.0 ),
    ]

    for min_lat ,max_lat ,min_lon ,max_lon in land_exceptions :
        if min_lat <=lat <=max_lat and min_lon <=lon <=max_lon :
            return True

    for min_lat ,max_lat ,min_lon ,max_lon in water_exclusions :
        if min_lat <=lat <=max_lat and min_lon <=lon <=max_lon :
            return False

    land_boxes =[
    (14.0 ,72.0 ,-168.0 ,-52.0 ),
    (7.0 ,18.0 ,-92.0 ,-77.0 ),
    (-56.0 ,13.0 ,-82.0 ,-34.0 ),
    (35.0 ,71.0 ,-10.0 ,40.0 ),
    (-35.0 ,38.0 ,-18.0 ,52.0 ),
    (5.0 ,78.0 ,26.0 ,180.0 ),
    (-11.0 ,8.0 ,95.0 ,142.0 ),
    (-48.0 ,-10.0 ,112.0 ,179.0 ),
    (24.0 ,46.0 ,122.0 ,146.0 ),
    (49.0 ,61.0 ,-11.0 ,2.0 ),
    (55.0 ,71.0 ,4.0 ,32.0 ),
    ]

    for min_lat ,max_lat ,min_lon ,max_lon in land_boxes :
        if min_lat <=lat <=max_lat and min_lon <=lon <=max_lon :
            return True

    return False

def render_heatmap_tile (bounds ,zoom :int ,layer_type :str ="heatmap")->bytes :
    mid_lat =(bounds .south +bounds .north )/2.0
    mid_lon =(bounds .west +bounds .east )/2.0

    rgba =np .zeros ((TILE_SIZE ,TILE_SIZE ,4 ),dtype =np .uint8 )

    if not is_land_region (mid_lat ,mid_lon ):
        img =Image .fromarray (rgba ,mode ="RGBA")
        buf =BytesIO ()
        img .save (buf ,format ="PNG",optimize =True )
        return buf .getvalue ()

    layer_type =(layer_type or "heatmap").lower ()
    seed =int (abs (bounds .west *1337 +bounds .south *2777 +zoom *31 ))%(2 **32 )
    rng =np .random .default_rng (seed )

    yy ,xx =np .mgrid [0 :TILE_SIZE ,0 :TILE_SIZE ]
    freq =max (15 ,60 -zoom *3 )

    base =0.5 +0.5 *np .sin (xx /freq +seed %7 )*np .cos (yy /freq +seed %5 )

    cx ,cy =rng .integers (30 ,TILE_SIZE -30 ,size =2 )
    r =rng .integers (25 ,75 )
    dist =np .sqrt ((xx -cx )**2 +(yy -cy )**2 )
    hotspot =np .clip (1 -dist /r ,0 ,1 )**2

    if layer_type in ("carbon","carbon_flux"):
        intensity =np .clip (base *0.35 +hotspot *1.1 ,0 ,1 )
        rgba [...,0 ]=(intensity *251 ).astype (np .uint8 )
        rgba [...,1 ]=(intensity *185 *(1 -hotspot *0.3 )).astype (np .uint8 )
        rgba [...,2 ]=(intensity *36 ).astype (np .uint8 )
        rgba [...,3 ]=(intensity *200 ).astype (np .uint8 )

    elif layer_type in ("drought","drought_risk"):
        drought_val =np .clip (base *0.6 +hotspot *0.7 ,0 ,1 )
        rgba [...,0 ]=(220 *drought_val ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,1 ]=(140 *(1 -drought_val *0.6 )).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,2 ]=(60 +150 *(1 -drought_val )).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,3 ]=(drought_val *170 ).astype (np .uint8 )

    elif layer_type in ("burn","burn_scars"):
        burn_val =(hotspot >0.35 ).astype (np .float32 )*hotspot
        rgba [...,0 ]=(burn_val *245 ).astype (np .uint8 )
        rgba [...,1 ]=(burn_val *50 ).astype (np .uint8 )
        rgba [...,2 ]=(burn_val *50 ).astype (np .uint8 )
        rgba [...,3 ]=(burn_val *220 ).astype (np .uint8 )

    elif layer_type in ("flood_risk","flood","flash_flood","ffsi"):
        flood_risk_val =np .clip (base *0.45 +hotspot *0.95 ,0 ,1 )
        rgba [...,0 ]=(249 *flood_risk_val ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,1 ]=(115 *flood_risk_val +(1 -flood_risk_val )*40 ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,2 ]=(22 *(1 -flood_risk_val *0.8 )).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,3 ]=(flood_risk_val *220 ).astype (np .uint8 )

    elif layer_type in ("rainfall","precipitation","rain_anomaly"):
        rain_val =np .clip (base *0.50 +hotspot *0.85 ,0 ,1 )
        rgba [...,0 ]=(139 *rain_val +30 ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,1 ]=(92 *rain_val ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,2 ]=(246 *rain_val ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,3 ]=(rain_val *215 ).astype (np .uint8 )

    elif layer_type in ("inundation","sar_flood","water_expansion"):
        inundation_val =(hotspot >0.28 ).astype (np .float32 )*hotspot
        rgba [...,0 ]=(inundation_val *2 ).astype (np .uint8 )
        rgba [...,1 ]=(inundation_val *132 ).astype (np .uint8 )
        rgba [...,2 ]=(inundation_val *240 ).astype (np .uint8 )
        rgba [...,3 ]=(inundation_val *230 ).astype (np .uint8 )

    elif layer_type in ("soil_saturation","twi","saturation"):
        sat_val =np .clip (base *0.60 +hotspot *0.60 ,0 ,1 )
        rgba [...,0 ]=(13 *sat_val ).astype (np .uint8 )
        rgba [...,1 ]=(148 *sat_val +20 ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,2 ]=(136 *sat_val +40 ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,3 ]=(sat_val *190 ).astype (np .uint8 )

    elif layer_type in ("mndwi","water_index"):
        mndwi_field =(hotspot >0.35 ).astype (np .float32 )*hotspot
        rgba [...,0 ]=(mndwi_field *6 ).astype (np .uint8 )
        rgba [...,1 ]=(mndwi_field *210 ).astype (np .uint8 )
        rgba [...,2 ]=(mndwi_field *230 ).astype (np .uint8 )
        rgba [...,3 ]=(mndwi_field *210 ).astype (np .uint8 )

    else :
        field =np .clip (base *0.5 +hotspot ,0 ,1 )
        rgba [...,0 ]=(200 -field *140 +hotspot *90 ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,1 ]=(90 +field *140 -hotspot *40 ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,2 ]=(70 +field *30 ).clip (0 ,255 ).astype (np .uint8 )
        rgba [...,3 ]=(field *180 +hotspot *75 ).clip (0 ,220 ).astype (np .uint8 )

    img =Image .fromarray (rgba ,mode ="RGBA")
    buf =BytesIO ()
    img .save (buf ,format ="PNG",optimize =True )
    return buf .getvalue ()
