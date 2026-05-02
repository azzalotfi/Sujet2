"""
Etape 1 - Entrainement du modele predictif de tonnage tomate
- Chargement dev_set_07.csv
- Validation croisee spatiale (kfold deja present dans les donnees)
- Modele XGBoost regression
- Metriques: MAE, RMSE, MAPE global + MAPE par classe de rendement
- Sauvegarde modele + metriques
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ─── Chemins ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "TomateProduction" / "dev_set_07.csv"
MODEL_DIR = ROOT / "models" / "final"
METRICS_DIR = ROOT / "reports" / "metrics"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Colonnes a exclure (non-features) ────────────────────────────────────────
NON_FEATURE_COLS = ["polygon_id", "polygon_name", "area_polygon", "rendement_tha", "kfold"]
TARGET_COL = "rendement_tha"
FOLD_COL = "kfold"


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def mape_par_classe(y_true, y_pred):
    """MAPE par tranche de rendement: faible / moyen / fort"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    resultats = {}
    classes = {
        "faible": y_true < 60,
        "moyen":  (y_true >= 60) & (y_true <= 100),
        "fort":   y_true > 100,
    }
    for label, mask in classes.items():
        if mask.sum() == 0:
            resultats[label] = None
        else:
            resultats[label] = round(mape(y_true[mask], y_pred[mask]), 2)
    return resultats


def charger_donnees():
    df = pd.read_csv(DATA_PATH)
    print(f"Donnees chargees: {df.shape[0]} parcelles, {df.shape[1]} colonnes")
    print(f"Distribution kfold:\n{df[FOLD_COL].value_counts().sort_index()}")
    print(f"Rendement min/max/mean: {df[TARGET_COL].min():.1f} / {df[TARGET_COL].max():.1f} / {df[TARGET_COL].mean():.1f} t/ha")
    return df


def preparer_features(df):
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()
    folds = df[FOLD_COL].copy()

    # Remplacer valeurs manquantes par la mediane
    X = X.fillna(X.median())
    print(f"Features utilisees: {len(feature_cols)}")
    return X, y, folds, feature_cols


def entrainer_avec_cv(X, y, folds):
    """Validation croisee avec les folds spatiaux existants.
    
    Le modele est entraine sur log(rendement) pour reduire le MAPE sur les
    faibles rendements. Les predictions sont retransformees en t/ha (exp).
    """
    folds_uniques = sorted(folds.unique())
    resultats_cv = []
    oof_pred = np.zeros(len(y))
    y_log = np.log(y)  # transformation log pour normaliser l'erreur relative

    for fold_test in folds_uniques:
        idx_train = folds != fold_test
        idx_test = folds == fold_test

        X_train, X_test = X[idx_train], X[idx_test]
        y_train_log = y_log[idx_train]
        y_test = y[idx_test]

        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=30,
            eval_metric="rmse",
            verbosity=0,
        )
        model.fit(
            X_train, y_train_log,
            eval_set=[(X_test, np.log(y_test))],
            verbose=False,
        )

        pred_log = model.predict(X_test)
        pred = np.exp(pred_log)  # retransformation en t/ha
        oof_pred[idx_test] = pred

        mae_f = mean_absolute_error(y_test, pred)
        rmse_f = float(np.sqrt(mean_squared_error(y_test, pred)))
        mape_f = mape(y_test, pred)

        resultats_cv.append({
            "fold": int(fold_test),
            "n_train": int(idx_train.sum()),
            "n_test": int(idx_test.sum()),
            "mae": round(mae_f, 3),
            "rmse": round(rmse_f, 3),
            "mape": round(mape_f, 2),
        })
        print(f"  Fold {fold_test}: MAE={mae_f:.2f} | RMSE={rmse_f:.2f} | MAPE={mape_f:.1f}%  ({int(idx_test.sum())} parcelles test)")

    return oof_pred, resultats_cv


def entrainer_modele_final(X, y):
    """Entrainement sur toutes les donnees pour le modele de production.
    
    Modele entraine sur log(rendement). L'inference applique exp() a la sortie.
    """
    y_log = np.log(y)
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X, y_log, verbose=False)
    return model


def sauvegarder_resultats(model, feature_cols, metriques):
    # Modele
    model_path = MODEL_DIR / "model.joblib"
    joblib.dump(model, model_path)
    print(f"\nModele sauvegarde: {model_path}")

    # Liste des features
    features_path = MODEL_DIR / "feature_cols.json"
    with open(features_path, "w") as f:
        json.dump(feature_cols, f, indent=2)

    # Metriques
    metriques_path = METRICS_DIR / "train_metrics.json"
    with open(metriques_path, "w") as f:
        json.dump(metriques, f, indent=2, ensure_ascii=False)
    print(f"Metriques sauvegardees: {metriques_path}")


def main():
    print("=" * 60)
    print("ETAPE 1 - ENTRAINEMENT MODELE TOMATE")
    print("=" * 60)

    # 1. Chargement
    df = charger_donnees()

    # 2. Features
    X, y, folds, feature_cols = preparer_features(df)

    # 3. Validation croisee spatiale
    print("\n--- Validation croisee spatiale (kfold) ---")
    oof_pred, resultats_cv = entrainer_avec_cv(X, y, folds)

    # 4. Metriques globales OOF
    mae_global = mean_absolute_error(y, oof_pred)
    rmse_global = float(np.sqrt(mean_squared_error(y, oof_pred)))
    mape_global = mape(y, oof_pred)
    mape_classes = mape_par_classe(y, oof_pred)

    print("\n--- Metriques globales (OOF) ---")
    print(f"  MAE    : {mae_global:.3f} t/ha")
    print(f"  RMSE   : {rmse_global:.3f} t/ha")
    print(f"  MAPE   : {mape_global:.2f}%")
    print(f"  MAPE par classe:")
    for cls, val in mape_classes.items():
        print(f"    {cls:6s}: {val}%")

    # 5. Modele final sur toutes les donnees
    print("\n--- Entrainement modele final (toutes donnees) ---")
    model_final = entrainer_modele_final(X, y)
    print("Modele final entraine.")

    # 6. Top 10 features importantes
    importances = pd.Series(model_final.feature_importances_, index=feature_cols)
    top10 = importances.sort_values(ascending=False).head(10)
    print("\n--- Top 10 features importantes ---")
    for feat, imp in top10.items():
        print(f"  {feat:<45} {imp:.4f}")

    # 7. Sauvegarde
    metriques = {
        "mae_global": round(mae_global, 3),
        "rmse_global": round(rmse_global, 3),
        "mape_global": round(mape_global, 2),
        "mape_par_classe": mape_classes,
        "n_parcelles": int(len(df)),
        "n_features": int(len(feature_cols)),
        "cv_folds": resultats_cv,
    }
    sauvegarder_resultats(model_final, feature_cols, metriques)

    print("\n" + "=" * 60)
    print("ETAPE 1 TERMINEE AVEC SUCCES")
    print("=" * 60)
    return metriques


if __name__ == "__main__":
    main()
