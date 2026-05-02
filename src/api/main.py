"""
FastAPI - Prédiction de rendement de parcelle de tomate
Endpoints:
  POST /api/predire-rendement   -> PredictionResponse
  GET  /health                  -> HealthResponse
  GET  /api/features            -> liste des features attendues
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# S'assurer que le module src est accessible (utile lors du lancement direct)
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.inference.predict import predict_parcelle
from src.api.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    ShapFeature,
    FeaturesCollectionRequest,
    FeaturesCollectionResponse,
)
from src.api.service import collecte_features_service

# ─── Application ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="API Prédiction Rendement Tomate",
    description=(
        "Modèle prédictif de tonnage à la parcelle de tomate. "
        "Basé sur XGBoost + SHAP + Conformal Prediction (IC 95%)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health():
    """Vérification que l'API et le modèle sont opérationnels."""
    return HealthResponse()


@app.get("/api/features", tags=["Modèle"])
def list_features():
    """Retourne la liste des 200 features attendues par le modèle."""
    feat_path = _ROOT / "models" / "final" / "feature_cols.json"
    with open(feat_path) as f:
        feature_cols = json.load(f)
    return {"count": len(feature_cols), "features": feature_cols}


@app.post("/api/collecte-features", response_model=FeaturesCollectionResponse, tags=["Collecte"])
def collecte_features(request: FeaturesCollectionRequest):
    """
    Collecte les features Sentinel-2 (NDVI), Open-Meteo (météo), et SoilGrids (sol)
    pour une parcelle sur une période donnée.

    - **polygone**: GeoJSON Polygon (coordonnées du parcelle)
    - **date_plantation**: date plantation au format YYYY-MM-DD
    - **date_prediction**: date prédiction au format YYYY-MM-DD

    Retourne série NDVI, agrégats météo (ET₀, stress thermique, GDD), et propriétés sol.
    """
    try:
        result = collecte_features_service(
            geojson_polygon=request.polygone,
            date_plantation=request.date_plantation,
            date_prediction=request.date_prediction,
        )
        return FeaturesCollectionResponse(
            centroid=result["centroid"],
            ndvi=result["ndvi"],
            meteo=result["meteo"],
            sol=result["sol"],
            timestamp=result["timestamp"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur collecte: {exc}") from exc


@app.post("/api/predire-rendement", response_model=PredictionResponse, tags=["Prédiction"])
def predire_rendement(request: PredictionRequest):
    """
    Prédit le rendement (t/ha) d'une parcelle de tomate.

    - **features**: dictionnaire des features agronomiques/NDVI/météo (les manquantes sont imputées)
    - **date_plantation**: optionnel, permet d'estimer la date de récolte
    - **top_n_shap**: nombre de features explicatives à retourner

    Retourne le tonnage prédit, l'intervalle de confiance à 95%, et les principaux drivers SHAP.
    """
    try:
        result = predict_parcelle(
            features_input=request.parcelle.features,
            date_plantation=request.parcelle.date_plantation,
            top_n_shap=request.top_n_shap,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur modèle: {exc}") from exc

    return PredictionResponse(
        parcelle_id=request.parcelle.id,
        tonnage_predit_t=result["tonnage_predit_t"],
        intervalle_confiance_95=result["intervalle_confiance_95"],
        classe_rendement=result["classe_rendement"],
        top_features_shap=[ShapFeature(**f) for f in result["top_features_shap"]],
        date_recolte_estimee=result["date_recolte_estimee"],
        date_prediction=request.date_prediction,
    )
