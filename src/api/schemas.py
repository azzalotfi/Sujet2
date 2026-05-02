"""
Schémas Pydantic pour l'API de prédiction de rendement tomate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ─── Collecte Features ─────────────────────────────────────────────────────────

class FeaturesCollectionRequest(BaseModel):
    """Requête pour collecte des features Sentinel-2 / Open-Meteo / SoilGrids."""

    polygone: Dict[str, Any] = Field(
        description="GeoJSON Polygon {'type': 'Polygon', 'coordinates': [[[lon, lat], ...]]}"
    )
    date_plantation: str = Field(
        description="Date plantation YYYY-MM-DD"
    )
    date_prediction: str = Field(
        description="Date prédiction YYYY-MM-DD"
    )


class NDVIData(BaseModel):
    centroid: List[float]
    ndvi_series: List[Dict[str, Any]]
    ndvi_max: float
    ndvi_min: float
    ndvi_seasonal_amplitude: float
    source: Optional[str] = None


class MeteoData(BaseModel):
    temperature_moy_c: float
    temperature_max_c: float
    temperature_min_c: float
    precipitation_cumul_mm: float
    et0_cumul_mm: float
    jours_stress_thermique_gt35c: int
    gdd_base10: float
    source: Optional[str] = None
    # Enrichissement NASA POWER
    humidite_relative_moy_pct: Optional[float] = None
    rayonnement_solaire_moy_mj_m2: Optional[float] = None
    source_nasa_power: Optional[str] = None


class SolData(BaseModel):
    sand_pct: float
    clay_pct: float
    ph_h2o: float
    cec_cmol_kg: float
    organic_carbon_g_per_kg: float
    source: Optional[str] = None


class FeaturesCollectionResponse(BaseModel):
    centroid: Dict[str, float]
    ndvi: NDVIData
    meteo: MeteoData
    sol: SolData
    timestamp: str


# ─── Entrée ───────────────────────────────────────────────────────────────────

class ParcelleInput(BaseModel):
    """Informations sur la parcelle à évaluer."""

    id: Optional[str] = Field(
        default=None,
        description="Identifiant unique de la parcelle (ex: P_2026_142)"
    )
    date_plantation: Optional[str] = Field(
        default=None,
        description="Date de plantation au format YYYY-MM-DD (ex: 2026-04-15)"
    )
    features: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Dictionnaire des features agronomiques / NDVI / météo. "
            "Les features manquantes sont imputées par la médiane du jeu d'entraînement. "
            "Exemple: {\"ndvi_mean_s2\": 0.65, \"et0_mean_s2\": 4.1, ...}"
        )
    )


class PredictionRequest(BaseModel):
    parcelle: ParcelleInput
    date_prediction: Optional[str] = Field(
        default=None,
        description="Date de la prédiction au format YYYY-MM-DD"
    )
    top_n_shap: int = Field(
        default=5,
        ge=1, le=20,
        description="Nombre de features SHAP à retourner (1-20)"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "parcelle": {
                    "id": "P_2026_142",
                    "date_plantation": "2026-04-15",
                    "features": {
                        "ndvi_mean_s2": 0.65,
                        "et0_mean_s2": 4.1,
                        "sand": 45.0,
                        "clay": 22.0
                    }
                },
                "date_prediction": "2026-08-10",
                "top_n_shap": 5
            }
        }
    }


# ─── Sortie ───────────────────────────────────────────────────────────────────

class ShapFeature(BaseModel):
    feature: str = Field(description="Nom de la feature")
    impact:  float = Field(description="Impact SHAP sur la prédiction (positif = augmente le rendement)")


class PredictionResponse(BaseModel):
    parcelle_id:              Optional[str]       = Field(default=None)
    tonnage_predit_t:         float               = Field(description="Rendement prédit en t/ha")
    intervalle_confiance_95:  List[float]         = Field(description="[borne_basse, borne_haute] en t/ha")
    classe_rendement:         str                 = Field(description="faible / moyen / fort")
    top_features_shap:        List[ShapFeature]   = Field(description="Top N drivers du modèle")
    date_recolte_estimee:     Optional[str]       = Field(default=None, description="Date estimée YYYY-MM-DD")
    date_prediction:          Optional[str]       = Field(default=None)
    modele_version:           str                 = Field(default="XGBoost-v1.0")


class HealthResponse(BaseModel):
    status:  str = "ok"
    version: str = "1.0.0"
    modele:  str = "XGBoost rendement tomate"
