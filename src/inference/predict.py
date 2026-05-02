"""
Etape 4 - Pipeline d'inference
Charge les artefacts ML et expose la fonction predict_parcelle().

Retourne:
  {
    "tonnage_predit_t": float,
    "intervalle_confiance_95": [float, float],
    "top_features_shap": [{"feature": str, "impact": float}, ...],
    "date_recolte_estimee": str | None,
    "classe_rendement": str
  }
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

# ─── Chemins artefacts ────────────────────────────────────────────────────────
_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "final"

_ARTEFACTS: dict[str, Any] = {}


def _charger_artefacts() -> None:
    """Charge les artefacts en mémoire (singleton, appelé une seule fois)."""
    if _ARTEFACTS:
        return

    _ARTEFACTS["model"]    = joblib.load(_MODEL_DIR / "model.joblib")
    _ARTEFACTS["explainer"] = joblib.load(_MODEL_DIR / "shap_explainer.joblib")

    with open(_MODEL_DIR / "feature_cols.json") as f:
        _ARTEFACTS["feature_cols"] = json.load(f)

    with open(_MODEL_DIR / "feature_medians.json") as f:
        _ARTEFACTS["feature_medians"] = json.load(f)

    with open(_MODEL_DIR / "conformal_margin.json") as f:
        _ARTEFACTS["marge_95"] = json.load(f)["marge_95_tha"]


def _imputer_features(features_input: dict[str, Any]) -> pd.DataFrame:
    """
    Construit un DataFrame 1-ligne avec toutes les features attendues.
    Les features manquantes sont remplacées par leur médiane d'entraînement.
    """
    feature_cols    = _ARTEFACTS["feature_cols"]
    feature_medians = _ARTEFACTS["feature_medians"]

    row = {}
    for col in feature_cols:
        val = features_input.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            row[col] = feature_medians.get(col, 0.0)
        else:
            row[col] = val

    return pd.DataFrame([row])[feature_cols]


def _explain_shap(row_df: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """Calcule les top N features SHAP pour une ligne."""
    explainer    = _ARTEFACTS["explainer"]
    feature_cols = _ARTEFACTS["feature_cols"]

    sv      = explainer(row_df)
    impacts = sv.values[0]
    result  = sorted(
        [{"feature": f, "impact": round(float(v), 4)} for f, v in zip(feature_cols, impacts)],
        key=lambda x: abs(x["impact"]),
        reverse=True,
    )
    return result[:top_n]


def _classe_rendement(tonnage: float) -> str:
    """Classe le tonnage : faible / moyen / fort (selon seuils métier)."""
    if tonnage < 60:
        return "faible"
    elif tonnage <= 100:
        return "moyen"
    else:
        return "fort"


def _estimer_date_recolte(date_plantation: str | None) -> str | None:
    """
    Estime la date de récolte = date_plantation + 105 jours (durée typique
    tomate industrielle en Tunisie, variétés Rio Grande / H1015).
    Retourne None si date_plantation est absente ou invalide.
    """
    if not date_plantation:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(date_plantation, fmt)
            return (dt + timedelta(days=105)).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


# ─── Fonction principale ──────────────────────────────────────────────────────

def predict_parcelle(
    features_input: dict[str, Any],
    date_plantation: str | None = None,
    top_n_shap: int = 5,
) -> dict[str, Any]:
    """
    Prédit le rendement d'une parcelle de tomate.

    Args:
        features_input: dict {nom_feature: valeur} — features agronomiques/NDVI/météo.
                        Les features manquantes sont imputées par médiane.
        date_plantation: date de plantation au format YYYY-MM-DD (optionnel).
        top_n_shap: nombre de features SHAP à retourner.

    Returns:
        {
          "tonnage_predit_t": float,
          "intervalle_confiance_95": [float, float],
          "top_features_shap": [...],
          "date_recolte_estimee": str | None,
          "classe_rendement": str
        }
    """
    _charger_artefacts()

    model   = _ARTEFACTS["model"]
    marge   = _ARTEFACTS["marge_95"]

    # 1. Imputation
    row_df = _imputer_features(features_input)

    # 2. Prédiction centrale (modèle entraîné sur log → appliquer exp)
    tonnage_log = float(model.predict(row_df)[0])
    tonnage = float(np.exp(tonnage_log))
    tonnage = round(max(0.0, tonnage), 2)     # borne basse physique = 0

    # 3. Intervalle conformal 95%
    ic_bas  = round(max(0.0, tonnage - marge), 2)
    ic_haut = round(tonnage + marge, 2)

    # 4. SHAP top features
    top_shap = _explain_shap(row_df, top_n=top_n_shap)

    # 5. Date récolte
    date_recolte = _estimer_date_recolte(date_plantation)

    return {
        "tonnage_predit_t":         tonnage,
        "intervalle_confiance_95":  [ic_bas, ic_haut],
        "top_features_shap":        top_shap,
        "date_recolte_estimee":     date_recolte,
        "classe_rendement":         _classe_rendement(tonnage),
    }


# ─── Test rapide en ligne de commande ─────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    DATA_PATH = Path(__file__).resolve().parents[2] / "TomateProduction" / "dev_set_07.csv"
    with open(_MODEL_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)

    df     = pd.read_csv(DATA_PATH)
    sample = df[feature_cols].iloc[0].to_dict()

    print("Test predict_parcelle() sur 1re parcelle du dataset...")
    result = predict_parcelle(sample, date_plantation="2026-04-15")
    print(json.dumps(result, ensure_ascii=False, indent=2))
