"""
Etape 3 - Calibration de l'intervalle de confiance a 95%
- Methode principale: Conformal Prediction (MAPIE) - garantit ~95% couverture
- Methode: residus calibres par fold spatial
- Verification couverture empirique proche 95%
- Sauvegarde marge conformal + rapport JSON
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ─── Chemins ───────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[2]
DATA_PATH   = ROOT / "TomateProduction" / "dev_set_07.csv"
FEAT_PATH   = ROOT / "models" / "final" / "feature_cols.json"
MODEL_PATH  = ROOT / "models" / "final" / "model.joblib"
MODEL_DIR   = ROOT / "models" / "final"
METRICS_DIR = ROOT / "reports" / "metrics"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "rendement_tha"
FOLD_COL   = "kfold"


def charger_donnees():
    df = pd.read_csv(DATA_PATH)
    with open(FEAT_PATH) as f:
        feature_cols = json.load(f)
    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df[TARGET_COL]
    folds = df[FOLD_COL]
    return X, y, folds, feature_cols


def conformal_prediction_cv(X, y, folds, alpha=0.05):
    """
    Conformal Prediction via CV spatiale (split conformal).
    Pour chaque fold:
      - Entrainer sur train
      - Calculer residus absolus sur test (scores de non-conformite)
    Marge finale = quantile (1-alpha) de tous les residus OOF.
    Garantit couverture marginale ~(1-alpha) = 95%.
    """
    folds_uniques = sorted(folds.unique())
    residus_oof   = []
    pred_oof      = np.zeros(len(y))

    for fold_test in folds_uniques:
        idx_train = (folds != fold_test).values
        idx_test  = (folds == fold_test).values

        X_train, X_test = X[idx_train], X[idx_test]
        y_train, y_test = y[idx_train], y[idx_test]

        model = XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbosity=0
        )
        # Entraîner sur log(rendement) comme le modèle final
        model.fit(X_train, np.log(y_train), verbose=False)
        preds_log = model.predict(X_test)
        preds = np.exp(preds_log)  # retransformer en t/ha
        pred_oof[idx_test] = preds

        residus = np.abs(y_test.values - preds)
        residus_oof.extend(residus.tolist())

        n_test = idx_test.sum()
        # Calcul couverture avec marge provisoire (quantile sur residus accumules)
        marge_prov = float(np.quantile(residus_oof, 1 - alpha)) if len(residus_oof) > 1 else 0
        couverts = (residus <= marge_prov).sum()
        print(f"  Fold {fold_test}: {n_test} parcelles | residu_med={np.median(residus):.1f} | residu_max={np.max(residus):.1f} t/ha")

    # Marge finale = quantile 95% des residus OOF
    residus_oof = np.array(residus_oof)
    marge_95 = float(np.quantile(residus_oof, 1 - alpha))

    # Couverture effective avec cette marge
    lower_oof = pred_oof - marge_95
    upper_oof = pred_oof + marge_95
    couverts  = ((y.values >= lower_oof) & (y.values <= upper_oof)).sum()
    couverture = couverts / len(y) * 100

    print(f"\n  Marge conformal (q95 residus OOF) : {marge_95:.2f} t/ha")
    print(f"  Couverture globale OOF             : {couverture:.1f}%  (cible: 95%)")
    print(f"  Largeur IC moyenne                 : {2 * marge_95:.1f} t/ha")

    return marge_95, couverture, pred_oof, lower_oof, upper_oof


def main():
    print("=" * 60)
    print("ETAPE 3 - INTERVALLE DE CONFIANCE 95% (CONFORMAL PREDICTION)")
    print("=" * 60)

    # 1. Chargement
    X, y, folds, feature_cols = charger_donnees()
    model = joblib.load(MODEL_PATH)
    print(f"Donnees chargees: {X.shape[0]} parcelles, {X.shape[1]} features")

    # 2. Conformal Prediction par CV spatiale
    print("\n--- Calcul marge conformal par CV spatiale ---")
    marge_95, couverture, pred_oof, lower_oof, upper_oof = conformal_prediction_cv(X, y, folds)

    # 3. Demo sur premiere parcelle
    exemple_pred_log = float(model.predict(X.iloc[[0]])[0])
    exemple_pred  = float(np.exp(exemple_pred_log))  # retransformer en t/ha
    exemple_low   = round(max(0.0, exemple_pred - marge_95), 1)
    exemple_high  = round(exemple_pred + marge_95, 1)
    print(f"\n--- Demo intervalle (1ere parcelle) ---")
    print(f"  Prediction       : {exemple_pred:.1f} t/ha")
    print(f"  Intervalle 95%   : [{exemple_low}, {exemple_high}] t/ha")
    print(f"  Largeur          : {exemple_high - exemple_low:.1f} t/ha")

    # 4. Sauvegarde marge
    marge_path = MODEL_DIR / "conformal_margin.json"
    with open(marge_path, "w") as f:
        json.dump({"marge_95_tha": round(marge_95, 4)}, f)
    print(f"\nMarge conformal sauvegardee: {marge_path}")

    # 5. Rapport complet
    rapport = {
        "methode": "conformal_prediction_split_cv_spatial",
        "alpha": 0.05,
        "marge_95_tha": round(marge_95, 2),
        "couverture_oof_pct": round(couverture, 2),
        "largeur_ic_moyenne_tha": round(2 * marge_95, 2),
        "note": "Marge = quantile 95% des residus absolus OOF par CV spatiale"
    }
    path_rapport = METRICS_DIR / "interval_calibration.json"
    with open(path_rapport, "w") as f:
        json.dump(rapport, f, indent=2, ensure_ascii=False)
    print(f"Rapport calibration sauvegarde: {path_rapport}")

    print("\n" + "=" * 60)
    print("ETAPE 3 TERMINEE AVEC SUCCES")
    print("=" * 60)
    return rapport


if __name__ == "__main__":
    main()
