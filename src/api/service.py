"""Service API pour collecte des features (Sentinel-2, Open-Meteo, SoilGrids)."""

import logging
import math
import os
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ─── Credentials Sentinel Hub CDSE (chargés depuis .env ou variables d'environnement)
_CDSE_CLIENT_ID = os.getenv("CDSE_CLIENT_ID", "sh-2739b92e-07dc-4f25-8644-3a614bc935c6")
_CDSE_CLIENT_SECRET = os.getenv("CDSE_CLIENT_SECRET", "YVhiHjHi7KfjHt9B7dEXhjkC5eZpFm0k")

_CDSE_TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
_CDSE_STATS_URL = "https://sh.dataspace.copernicus.eu/api/v1/statistics"

_NDVI_EVALSCRIPT = (
    "//VERSION=3\n"
    "function setup() {\n"
    "  return {\n"
    "    input: [{ bands: [\"B04\", \"B08\", \"dataMask\"] }],\n"
    "    output: [\n"
    "      { id: \"ndvi\", bands: 1, sampleType: \"FLOAT32\" },\n"
    "      { id: \"dataMask\", bands: 1 }\n"
    "    ]\n"
    "  };\n"
    "}\n"
    "function evaluatePixel(samples) {\n"
    "  let ndvi = (samples.B08 - samples.B04) / (samples.B08 + samples.B04 + 0.0001);\n"
    "  return { ndvi: [ndvi], dataMask: [samples.dataMask] };\n"
    "}\n"
)


def _get_cdse_token() -> str:
    """Obtenir un token OAuth CDSE pour Sentinel Hub."""
    resp = requests.post(_CDSE_TOKEN_URL, data={
        "grant_type": "client_credentials",
        "client_id": _CDSE_CLIENT_ID,
        "client_secret": _CDSE_CLIENT_SECRET,
    }, timeout=15)
    resp.raise_for_status()
    return resp.json()["access_token"]


def collecter_ndvi_sentinel2(
    geojson_polygon: dict[str, Any],
    date_debut: str,
    date_fin: str,
) -> dict[str, Any]:
    """Serie NDVI Sentinel-2 L2A via Sentinel Hub Statistical API (CDSE).

    Appel réel si credentials CDSE disponibles, sinon fallback simulation.
    """
    # Calculer centroïde
    coordinates = geojson_polygon.get("coordinates", [[]])
    coords = coordinates[0] if coordinates else [[0, 0]]
    coords_list = [list(c) for c in coords]
    centroid_lon = float(np.mean([c[0] for c in coords_list]))
    centroid_lat = float(np.mean([c[1] for c in coords_list]))

    # ── Appel Sentinel Hub réel ──────────────────────────────────────────────
    try:
        token = _get_cdse_token()
        payload = {
            "input": {
                "bounds": {
                    "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
                    "geometry": geojson_polygon,
                },
                "data": [{
                    "type": "sentinel-2-l2a",
                    "dataFilter": {"mosaickingOrder": "leastCC"},
                }],
            },
            "aggregation": {
                "timeRange": {
                    "from": f"{date_debut}T00:00:00Z",
                    "to": f"{date_fin}T23:59:59Z",
                },
                "aggregationInterval": {"of": "P10D"},
                "evalscript": _NDVI_EVALSCRIPT,
                "resx": 0.0001,
                "resy": 0.0001,
            },
            "calculations": {"default": {}},
        }
        resp = requests.post(
            _CDSE_STATS_URL,
            json=payload,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=60,
        )
        resp.raise_for_status()
        intervals = resp.json().get("data", [])

        ndvi_values = []
        for iv in intervals:
            stats = iv.get("outputs", {}).get("ndvi", {}).get("bands", {}).get("B0", {}).get("stats", {})
            mean_val = stats.get("mean")
            std_val  = stats.get("stDev", 0.0)
            # Ignorer les intervalles sans données (nuages, hors zone)
            if mean_val is None or math.isnan(mean_val):
                continue
            ndvi_values.append({
                "date": iv["interval"]["from"][:10],
                "ndvi_mean": round(float(np.clip(mean_val, -1.0, 1.0)), 4),
                "ndvi_std":  round(float(std_val) if std_val and not math.isnan(std_val) else 0.0, 4),
            })

        if ndvi_values:
            ndvi_list = [v["ndvi_mean"] for v in ndvi_values]
            return {
                "centroid": [centroid_lon, centroid_lat],
                "ndvi_series": ndvi_values,
                "ndvi_max": round(max(ndvi_list), 4),
                "ndvi_min": round(min(ndvi_list), 4),
                "ndvi_seasonal_amplitude": round(max(ndvi_list) - min(ndvi_list), 4),
                "source": "Sentinel-2 L2A (CDSE)",
            }
        logger.warning("Sentinel Hub: aucune valeur NDVI valide retournée pour la période")
    except Exception as e:
        logger.warning("Sentinel Hub NDVI error: %s: %s", type(e).__name__, e)

    # ── Fallback simulation ──────────────────────────────────────────────────
    start = datetime.strptime(date_debut, "%Y-%m-%d")
    end   = datetime.strptime(date_fin,   "%Y-%m-%d")
    dates = pd.date_range(start, end, freq="10D")
    ndvi_values = []
    for date in dates:
        phase = (date - start).days / max((end - start).days, 1)
        ndvi  = 0.2 + 0.5 * (1 / (1 + np.exp(-5 * (phase - 0.4))))
        ndvi += np.random.normal(0, 0.03)
        ndvi  = float(np.clip(ndvi, 0.0, 0.8))
        ndvi_values.append({
            "date": date.strftime("%Y-%m-%d"),
            "ndvi_mean": round(ndvi, 4),
            "ndvi_std":  round(float(np.random.uniform(0.05, 0.15)), 4),
        })
    return {
        "centroid": [centroid_lon, centroid_lat],
        "ndvi_series": ndvi_values,
        "ndvi_max": round(max(v["ndvi_mean"] for v in ndvi_values), 4),
        "ndvi_min": round(min(v["ndvi_mean"] for v in ndvi_values), 4),
        "ndvi_seasonal_amplitude": round(
            max(v["ndvi_mean"] for v in ndvi_values) - min(v["ndvi_mean"] for v in ndvi_values), 4
        ),
        "source": "Sentinel-2 (simulation - CDSE indisponible)",
    }


def _enrichir_meteo_nasa_power(
    lat: float, lon: float, date_debut: str, date_fin: str,
) -> dict[str, Any]:
    """Enrichissement météo via NASA POWER (API gratuite, sans clé).

    Retourne humidité relative moyenne et rayonnement solaire global.
    Fallback silencieux si indisponible.
    """
    try:
        today = datetime.now().date()
        end = min(datetime.strptime(date_fin, "%Y-%m-%d").date(), today)
        start = datetime.strptime(date_debut, "%Y-%m-%d").date()
        if start > end:
            return {}
        url = "https://power.larc.nasa.gov/api/temporal/daily/point"
        params = {
            "parameters": "T2M_MAX,T2M_MIN,PRECTOTCORR,ALLSKY_SFC_SW_DWN,RH2M",
            "community": "AG",
            "longitude": lon,
            "latitude": lat,
            "start": start.strftime("%Y%m%d"),
            "end": end.strftime("%Y%m%d"),
            "format": "JSON",
        }
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json().get("properties", {}).get("parameter", {})

        def valid_vals(key: str) -> list[float]:
            return [v for v in (data.get(key) or {}).values() if v is not None and v != -999.0]

        rh2m   = valid_vals("RH2M")
        swdown = valid_vals("ALLSKY_SFC_SW_DWN")
        return {
            "humidite_relative_moy_pct": round(float(np.mean(rh2m)), 1) if rh2m else None,
            "rayonnement_solaire_moy_mj_m2": round(float(np.mean(swdown)), 2) if swdown else None,
            "source_nasa_power": "NASA POWER",
        }
    except Exception as e:
        logger.warning("NASA POWER error: %s: %s", type(e).__name__, e)
        return {}


def collecter_meteo_open_meteo(
    lat: float, lon: float, date_debut: str, date_fin: str,
) -> dict[str, Any]:
    """Données météo Open-Meteo (API gratuite, sans clé) + enrichissement NASA POWER.

    Utilise l'API archive pour les dates passées et l'API forecast pour les dates futures.
    Fallback sur valeurs simulées si l'API est indisponible.
    """
    try:
        today = datetime.now().date()
        start_date = datetime.strptime(date_debut, "%Y-%m-%d").date()
        end_date = datetime.strptime(date_fin, "%Y-%m-%d").date()

        # Limiter la date de fin à aujourd'hui pour l'API archive
        if start_date <= today:
            base_url = "https://archive-api.open-meteo.com/v1/archive"
            actual_end = min(end_date, today).isoformat()
        else:
            base_url = "https://api.open-meteo.com/v1/forecast"
            actual_end = date_fin

        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": date_debut,
            "end_date": actual_end,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,et0_fao_evapotranspiration",
            "timezone": "auto",
        }
        resp = requests.get(base_url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        daily = data.get("daily", {})
        tmax   = [v for v in (daily.get("temperature_2m_max") or [])          if v is not None]
        tmin   = [v for v in (daily.get("temperature_2m_min") or [])          if v is not None]
        precip = [v for v in (daily.get("precipitation_sum") or [])            if v is not None]
        et0    = [v for v in (daily.get("et0_fao_evapotranspiration") or [])   if v is not None]

        n = min(len(tmax), len(tmin))
        tmoy = [(tmax[i] + tmin[i]) / 2 for i in range(n)]
        gdd = sum(max(0.0, t - 10.0) for t in tmoy)
        stress = sum(1 for t in tmax if t > 35)

        result = {
            "temperature_moy_c": round(float(np.mean(tmoy)), 2) if tmoy else 26.5,
            "temperature_max_c": round(float(np.mean(tmax)), 2) if tmax else 35.2,
            "temperature_min_c": round(float(np.mean(tmin)), 2) if tmin else 18.0,
            "precipitation_cumul_mm": round(float(sum(precip)), 2),
            "et0_cumul_mm": round(float(sum(et0)), 2),
            "jours_stress_thermique_gt35c": int(stress),
            "gdd_base10": round(float(gdd), 1),
            "source": "Open-Meteo",
        }
        # Enrichissement NASA POWER (humidité relative, rayonnement)
        nasa = _enrichir_meteo_nasa_power(lat, lon, date_debut, date_fin)
        result.update(nasa)
        return result
    except Exception as e:
        logger.warning("Open-Meteo API error: %s: %s", type(e).__name__, e)
        # Fallback simulé si API indisponible (réseau, timeout, etc.)
        return {
            "temperature_moy_c": 26.5,
            "temperature_max_c": 35.2,
            "temperature_min_c": 18.0,
            "precipitation_cumul_mm": 120.5,
            "et0_cumul_mm": 250.3,
            "jours_stress_thermique_gt35c": 12,
            "gdd_base10": 1850.0,
            "source": "Open-Meteo (simulation - API indisponible)",
        }


def collecter_sol_soilgrids(lat: float, lon: float) -> dict[str, Any]:
    """Propriétés sol SoilGrids v2.0 (API gratuite, sans clé, résolution 250m).
    
    Propriétés collectées: sable, argile, pH, CEC, carbone organique — couche 0-30cm.
    Fallback sur valeurs simulées si l'API est indisponible.
    """
    try:
        url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
        # Paramètres répétés (multi-value) pour la liste de propriétés
        params = [
            ("lon", lon), ("lat", lat),
            ("property", "clay"), ("property", "sand"), ("property", "phh2o"),
            ("property", "cec"), ("property", "ocd"),
            ("depth", "0-30cm"), ("value", "mean"),
        ]
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        props: dict[str, float] = {}
        for layer in data.get("properties", {}).get("layers", []):
            name = layer.get("name", "")
            d_factor = layer.get("unit_measure", {}).get("d_factor") or 1
            for depth in layer.get("depths", []):
                if "0-30" in depth.get("label", ""):
                    val = depth.get("values", {}).get("mean")
                    if val is not None:
                        props[name] = float(val) / float(d_factor)

        return {
            "sand_pct":                  round(props.get("sand",   42.0), 1),
            "clay_pct":                  round(props.get("clay",   24.0), 1),
            "ph_h2o":                    round(props.get("phh2o",   7.3), 2),
            "cec_cmol_kg":               round(props.get("cec",    14.5), 1),
            "organic_carbon_g_per_kg":   round(props.get("ocd",    17.2), 1),
            "source": "SoilGrids",
        }
    except Exception as e:
        logger.warning("SoilGrids API error: %s: %s", type(e).__name__, e)
        # Fallback simulé si API indisponible
        return {
            "sand_pct": 42.0,
            "clay_pct": 24.0,
            "ph_h2o": 7.3,
            "cec_cmol_kg": 14.5,
            "organic_carbon_g_per_kg": 17.2,
            "source": "SoilGrids (simulation - API indisponible)",
        }


def collecte_features_service(
    geojson_polygon: dict,
    date_plantation: str,
    date_prediction: str,
) -> dict:
    """Collecte complete features."""
    # Extraire coordonnées
    coordinates = geojson_polygon.get("coordinates", [[]])
    if not coordinates or not coordinates[0]:
        coords = [[0, 0]]
    else:
        coords = coordinates[0]
    
    # Calculer centroïde
    coords_list = [list(c) if hasattr(c, '__iter__') else [float(c)] for c in coords]
    centroid_lon = np.mean([c[0] for c in coords_list])
    centroid_lat = np.mean([c[1] for c in coords_list]) if len(coords_list[0]) > 1 else 0

    ndvi_data = collecter_ndvi_sentinel2(geojson_polygon, date_plantation, date_prediction)
    meteo_data = collecter_meteo_open_meteo(centroid_lat, centroid_lon, date_plantation, date_prediction)
    sol_data = collecter_sol_soilgrids(centroid_lat, centroid_lon)

    return {
        "centroid": {"lat": float(centroid_lat), "lon": float(centroid_lon)},
        "ndvi": ndvi_data,
        "meteo": meteo_data,
        "sol": sol_data,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
