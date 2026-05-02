"""
Tests du pipeline d'inférence.
Lance avec: .venv\Scripts\pytest.exe tests\ -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predict import predict_parcelle


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def feature_medians():
    with open(ROOT / "models" / "final" / "feature_medians.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def sample_features(feature_medians):
    """Features complètes (médianes du dataset)."""
    return dict(feature_medians)


@pytest.fixture(scope="module")
def conformal_margin():
    with open(ROOT / "models" / "final" / "conformal_margin.json") as f:
        return json.load(f)["marge_95_tha"]


# ─── Tests prédiction ─────────────────────────────────────────────────────────

class TestPredictParcelle:

    def test_retourne_structure_correcte(self, sample_features):
        """La réponse contient tous les champs attendus."""
        result = predict_parcelle(sample_features)
        assert "tonnage_predit_t" in result
        assert "intervalle_confiance_95" in result
        assert "top_features_shap" in result
        assert "date_recolte_estimee" in result
        assert "classe_rendement" in result

    def test_tonnage_positif(self, sample_features):
        """Le tonnage prédit est toujours >= 0."""
        result = predict_parcelle(sample_features)
        assert result["tonnage_predit_t"] >= 0

    def test_tonnage_dans_plage_raisonnable(self, sample_features):
        """Le tonnage doit être dans une plage agronomique plausible (0-300 t/ha)."""
        result = predict_parcelle(sample_features)
        assert 0 <= result["tonnage_predit_t"] <= 300

    def test_intervalle_confiance_format(self, sample_features):
        """IC95 = liste de 2 floats, borne_basse <= borne_haute."""
        result = predict_parcelle(sample_features)
        ic = result["intervalle_confiance_95"]
        assert len(ic) == 2
        assert ic[0] <= ic[1]

    def test_prediction_dans_intervalle(self, sample_features):
        """La prédiction centrale doit être dans l'IC 95%."""
        result = predict_parcelle(sample_features)
        t = result["tonnage_predit_t"]
        ic_bas, ic_haut = result["intervalle_confiance_95"]
        assert ic_bas <= t <= ic_haut, (
            f"Prédiction {t} hors IC [{ic_bas}, {ic_haut}]"
        )

    def test_largeur_ic_egale_2x_marge(self, sample_features, conformal_margin):
        """La largeur de l'IC doit être proche de 2 × marge conformal."""
        result  = predict_parcelle(sample_features)
        ic_bas, ic_haut = result["intervalle_confiance_95"]
        largeur = ic_haut - ic_bas
        # La borne basse est clampée à 0, donc largeur peut être <= 2*marge
        assert largeur <= 2 * conformal_margin + 0.1  # tolérance arrondi

    def test_shap_features_non_vide(self, sample_features):
        """La liste SHAP retourne bien des features."""
        result = predict_parcelle(sample_features, top_n_shap=5)
        assert len(result["top_features_shap"]) == 5

    def test_shap_features_ont_impact(self, sample_features):
        """Chaque feature SHAP a un champ 'feature' (str) et 'impact' (float)."""
        result = predict_parcelle(sample_features)
        for item in result["top_features_shap"]:
            assert "feature" in item and isinstance(item["feature"], str)
            assert "impact"  in item and isinstance(item["impact"],  float)

    def test_classe_rendement_valide(self, sample_features):
        """La classe doit être faible / moyen / fort."""
        result = predict_parcelle(sample_features)
        assert result["classe_rendement"] in ("faible", "moyen", "fort")

    def test_classe_coerente_avec_tonnage(self, sample_features):
        """La classe doit correspondre au tonnage prédit."""
        result = predict_parcelle(sample_features)
        t = result["tonnage_predit_t"]
        c = result["classe_rendement"]
        if t < 60:
            assert c == "faible"
        elif t <= 100:
            assert c == "moyen"
        else:
            assert c == "fort"

    def test_date_recolte_calcul(self, sample_features):
        """Avec une date de plantation, la date de récolte doit être retournée."""
        result = predict_parcelle(sample_features, date_plantation="2026-04-15")
        assert result["date_recolte_estimee"] == "2026-07-29"

    def test_date_recolte_absente_si_non_fournie(self, sample_features):
        """Sans date de plantation, date_recolte_estimee est None."""
        result = predict_parcelle(sample_features, date_plantation=None)
        assert result["date_recolte_estimee"] is None

    def test_features_manquantes_imputees(self):
        """Un dict vide doit quand même retourner une prédiction valide."""
        result = predict_parcelle({})
        assert result["tonnage_predit_t"] >= 0

    def test_reproductibilite(self, sample_features):
        """Deux appels avec les mêmes features donnent le même résultat."""
        r1 = predict_parcelle(sample_features)
        r2 = predict_parcelle(sample_features)
        assert r1["tonnage_predit_t"] == r2["tonnage_predit_t"]

    def test_couverture_oof_proche_95(self):
        """Test statistique : la couverture OOF sur le dataset doit être >= 90%."""
        import pandas as pd
        from src.inference.predict import _charger_artefacts, _imputer_features, _ARTEFACTS

        _charger_artefacts()

        with open(ROOT / "models" / "final" / "feature_cols.json") as f:
            feature_cols = json.load(f)
        with open(ROOT / "models" / "final" / "conformal_margin.json") as f:
            marge = json.load(f)["marge_95_tha"]

        df = pd.read_csv(ROOT / "TomateProduction" / "dev_set_07.csv")
        y = df["rendement_tha"].values

        # Prédire sur chaque parcelle
        preds = np.array([
            predict_parcelle({col: row[col] for col in feature_cols})["tonnage_predit_t"]
            for _, row in df.iterrows()
        ])

        ic_bas  = preds - marge
        ic_haut = preds + marge
        couverture = ((y >= ic_bas) & (y <= ic_haut)).mean() * 100
        assert couverture >= 90.0, f"Couverture {couverture:.1f}% < 90%"
