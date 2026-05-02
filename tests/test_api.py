"""
Tests de l'API FastAPI.
Lance avec: .venv\Scripts\pytest.exe tests\ -v
(L'API doit être en marche sur localhost:8000, ou on utilise TestClient)
"""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.main import app

client = TestClient(app)

# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def feature_medians():
    with open(ROOT / "models" / "final" / "feature_medians.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def payload_complet(feature_medians):
    return {
        "parcelle": {
            "id": "TEST_001",
            "date_plantation": "2026-04-15",
            "features": feature_medians
        },
        "date_prediction": "2026-08-10",
        "top_n_shap": 5
    }


@pytest.fixture(scope="module")
def payload_minimal():
    return {
        "parcelle": {
            "features": {}
        }
    }


# ─── Health ───────────────────────────────────────────────────────────────────

class TestHealth:

    def test_health_status_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_retourne_ok(self):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_health_contient_version(self):
        data = client.get("/health").json()
        assert "version" in data

    def test_health_contient_modele(self):
        data = client.get("/health").json()
        assert "modele" in data


# ─── Features list ───────────────────────────────────────────────────────────

class TestFeaturesList:

    def test_features_status_200(self):
        response = client.get("/api/features")
        assert response.status_code == 200

    def test_features_retourne_200_features(self):
        data = client.get("/api/features").json()
        assert data["count"] == 200
        assert len(data["features"]) == 200


# ─── Prédiction ───────────────────────────────────────────────────────────────

class TestPredireRendement:

    def test_post_status_200(self, payload_complet):
        response = client.post("/api/predire-rendement", json=payload_complet)
        assert response.status_code == 200

    def test_champs_reponse_presents(self, payload_complet):
        data = client.post("/api/predire-rendement", json=payload_complet).json()
        assert "tonnage_predit_t" in data
        assert "intervalle_confiance_95" in data
        assert "top_features_shap" in data
        assert "classe_rendement" in data

    def test_tonnage_positif(self, payload_complet):
        data = client.post("/api/predire-rendement", json=payload_complet).json()
        assert data["tonnage_predit_t"] >= 0

    def test_ic_borne_basse_inferieure_haute(self, payload_complet):
        data = client.post("/api/predire-rendement", json=payload_complet).json()
        ic = data["intervalle_confiance_95"]
        assert ic[0] <= ic[1]

    def test_prediction_dans_ic(self, payload_complet):
        data = client.post("/api/predire-rendement", json=payload_complet).json()
        t  = data["tonnage_predit_t"]
        ic = data["intervalle_confiance_95"]
        assert ic[0] <= t <= ic[1]

    def test_date_recolte_present_avec_plantation(self, payload_complet):
        data = client.post("/api/predire-rendement", json=payload_complet).json()
        assert data["date_recolte_estimee"] is not None

    def test_date_recolte_absente_sans_plantation(self):
        payload = {"parcelle": {"features": {}}}
        data = client.post("/api/predire-rendement", json=payload).json()
        assert data["date_recolte_estimee"] is None

    def test_classe_rendement_valide(self, payload_complet):
        data = client.post("/api/predire-rendement", json=payload_complet).json()
        assert data["classe_rendement"] in ("faible", "moyen", "fort")

    def test_shap_top_n_respecte(self, feature_medians):
        payload = {
            "parcelle": {"features": feature_medians},
            "top_n_shap": 7
        }
        data = client.post("/api/predire-rendement", json=payload).json()
        assert len(data["top_features_shap"]) == 7

    def test_parcelle_id_echo(self, payload_complet):
        data = client.post("/api/predire-rendement", json=payload_complet).json()
        assert data["parcelle_id"] == "TEST_001"

    def test_features_vides_imputation(self, payload_minimal):
        """Un dict features vide doit quand même retourner 200."""
        response = client.post("/api/predire-rendement", json=payload_minimal)
        assert response.status_code == 200

    def test_input_invalide_top_n_hors_plage(self, feature_medians):
        """top_n_shap > 20 doit retourner 422 (validation Pydantic)."""
        payload = {
            "parcelle": {"features": feature_medians},
            "top_n_shap": 99
        }
        response = client.post("/api/predire-rendement", json=payload)
        assert response.status_code == 422

    def test_input_invalide_body_vide(self):
        """Un body vide doit retourner 422."""
        response = client.post("/api/predire-rendement", json={})
        assert response.status_code == 422
