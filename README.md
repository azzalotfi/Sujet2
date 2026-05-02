# 🍅 Modèle Prédictif de Tonnage à la Parcelle de Tomate

> **Hackathon Prédiction Agronomique — Sujet 2**
> Stack: XGBoost · SHAP · Conformal Prediction · FastAPI · Streamlit

---

## ⚡ Démarrage rapide (démo jury)

### 1. Lancer l'API

```powershell
cd C:\Sujet1
.\.venv\Scripts\uvicorn.exe src.api.main:app --host 0.0.0.0 --port 8000
```

API disponible sur → http://localhost:8000  
Documentation interactive → http://localhost:8000/docs

**Nouveaux endpoints collecte:**
- `POST /api/collecte-features` — Récupère NDVI Sentinel-2, météo Open-Meteo, sol SoilGrids

### 2. Lancer le Dashboard Streamlit

```powershell
cd C:\Sujet1
.\.venv\Scripts\streamlit.exe run src\dashboard\app.py
```

Dashboard disponible → http://localhost:8501

**Nouveautés:**
- 🗺️ Carte interactive (folium) affiche parcelle
- Sélection parcelle → Visualisation géographique
- Mode saisie manuelle → Paramétrage personnalisé

### 3. Lancer les tests

```powershell
cd C:\Sujet1
.\.venv\Scripts\pytest.exe tests\ -v
```

---

## 📊 Métriques du modèle

### Validation croisée spatiale (dev set, 194 parcelles)

| Métrique | Valeur |
|----------|--------|
| MAE | **21.82 t/ha** |
| RMSE | **27.68 t/ha** |
| MAPE global | 35.56% |
| MAPE classe moyen (60-100 t/ha) | **13.47%** |
| MAPE classe fort (> 100 t/ha) | 36.92% |
| MAPE classe faible (< 60 t/ha) | 86.09% |
| Couverture IC 95% (OOF) | **94.85%** |

### Holdout set (données non vues, 49 parcelles)

| Métrique | Valeur |
|----------|--------|
| MAE | 25.61 t/ha |
| RMSE | 33.57 t/ha |
| MAPE classe moyen | **18.93%** |
| MAPE classe fort | 36.00% |
| **Couverture IC 95%** | **91.8%** |

---

## 🏗️ Architecture

```
src/
├── training/
│   ├── train_model.py        # Étape 1: XGBoost + CV spatiale
│   ├── explain_shap.py       # Étape 2: SHAP global + par prédiction
│   └── calibrate_intervals.py # Étape 3: Conformal Prediction IC 95%
├── inference/
│   └── predict.py            # Étape 4: Pipeline complet predict_parcelle()
├── api/
│   ├── schemas.py            # Pydantic (Entrée/Sortie)
│   └── main.py               # FastAPI endpoints
└── dashboard/
    └── app.py                # Streamlit UI

models/final/
├── model.joblib              # XGBoost principal (796 KB)
├── shap_explainer.joblib     # TreeExplainer (2.5 MB)
├── conformal_margin.json     # Marge ±62.4 t/ha (IC 95%)
├── feature_cols.json         # Liste des 200 features
└── feature_medians.json      # Médianes pour imputation

tests/
├── test_api.py               # 19 tests FastAPI
└── test_prediction.py        # 15 tests pipeline (34 total, 34 PASSED)
```

---

## 🌐 API — Exemple d'appel

```bash
curl -X POST http://localhost:8000/api/predire-rendement \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

### Réponse type

```json
{
  "parcelle_id": "P_2026_142",
  "tonnage_predit_t": 77.21,
  "intervalle_confiance_95": [14.81, 139.61],
  "classe_rendement": "moyen",
  "top_features_shap": [
    {"feature": "ratio_sand_clay", "impact": 2.53},
    {"feature": "et0_mean_s2", "impact": -1.72},
    ...
  ],
  "date_recolte_estimee": "2026-07-29",
  "modele_version": "XGBoost-v1.0"
}
```

---

## 🔬 Méthode — Points clés pour le jury

### Modèle principal
- **XGBoost** (`n_estimators=500`, `learning_rate=0.05`, `max_depth=6`)
- **200 features** pré-calculées: NDVI multi-saison, ET₀, sol (sable/argile/CEC), indices agronomiques
- **Validation croisée spatiale** via colonne `kfold` (5 folds, ~39 parcelles/fold)

### Top features SHAP (importance globale)
1. `ratio_sand_clay` — ratio sable/argile (texture sol)
2. `et0_mean_s2` — évapotranspiration potentielle saison 2
3. `ndvi_std_s2` — variabilité NDVI saison 2
4. `nri_mean_s3` — indice de stress nutritionnel saison 3
5. `sand` — teneur en sable

### Intervalle de confiance 95% (Conformal Prediction)
- Méthode: **Split Conformal Prediction** par CV spatiale
- Marge calibrée = quantile 95% des résidus absolus OOF = **±62.4 t/ha**
- Couverture empirique: **94.85% (train CV)**, **91.8% (holdout)**
- Garantie mathématique de couverture marginale ≥ 1-α

### Date de récolte estimée
- Formule: `date_plantation + 105 jours`
- Basé sur la durée typique tomate industrielle Tunisie (Rio Grande, H1015)

---

## 📁 Reproductibilité

Pour ré-entraîner complètement depuis zéro:

```powershell
.\.venv\Scripts\python.exe src\training\train_model.py
.\.venv\Scripts\python.exe src\training\explain_shap.py
.\.venv\Scripts\python.exe src\training\calibrate_intervals.py
```
