"""
Etape 2 - Explication SHAP du modele
- Calcul SHAP global (importance moyenne)
- Graphique summary plot
- Fonction explain_one() pour l'API (top features par prediction)
- Sauvegarde explainer + rapport JSON
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # pas d'affichage fenetre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")

# ─── Chemins ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH  = ROOT / "TomateProduction" / "dev_set_07.csv"
MODEL_PATH = ROOT / "models" / "final" / "model.joblib"
FEAT_PATH  = ROOT / "models" / "final" / "feature_cols.json"
FIGURES_DIR = ROOT / "reports" / "figures"
METRICS_DIR = ROOT / "reports" / "metrics"
MODEL_DIR   = ROOT / "models" / "final"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

NON_FEATURE_COLS = ["polygon_id", "polygon_name", "area_polygon", "rendement_tha", "kfold"]


def charger_donnees():
    df = pd.read_csv(DATA_PATH)
    with open(FEAT_PATH) as f:
        feature_cols = json.load(f)
    X = df[feature_cols].fillna(df[feature_cols].median())
    return X, feature_cols


def calculer_shap(model, X, feature_cols):
    print("Calcul SHAP values (TreeExplainer)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    print(f"SHAP values calculees: {shap_values.values.shape}")
    return explainer, shap_values


def sauvegarder_graphiques(shap_values, feature_cols):
    # --- Summary bar plot (importance globale) ---
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.bar(shap_values, max_display=20, show=False, ax=ax)
    ax.set_title("Top 20 features - Importance SHAP globale", fontsize=13)
    plt.tight_layout()
    path_bar = FIGURES_DIR / "shap_importance_bar.png"
    plt.savefig(path_bar, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Graphique sauvegarde: {path_bar}")

    # --- Beeswarm plot (impact + direction) ---
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, max_display=20, show=False)
    plt.title("SHAP Beeswarm - Impact et direction (Top 20)", fontsize=13)
    plt.tight_layout()
    path_bee = FIGURES_DIR / "shap_beeswarm.png"
    plt.savefig(path_bee, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Graphique sauvegarde: {path_bee}")


def rapport_importance_globale(shap_values, feature_cols):
    """Retourne top features triees par importance SHAP moyenne absolue"""
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "shap_importance": mean_abs
    }).sort_values("shap_importance", ascending=False)

    top20 = importance_df.head(20)
    print("\n--- Top 20 features SHAP (importance globale) ---")
    for _, row in top20.iterrows():
        print(f"  {row['feature']:<45} {row['shap_importance']:.4f}")

    # Sauvegarder JSON
    rapport = top20.to_dict(orient="records")
    path = METRICS_DIR / "shap_importance_global.json"
    with open(path, "w") as f:
        json.dump(rapport, f, indent=2, ensure_ascii=False)
    print(f"\nRapport SHAP sauvegarde: {path}")
    return importance_df


def explain_one(model, explainer, feature_cols, row_dict, top_n=5):
    """
    Explique une seule prediction.
    row_dict: dict {feature: valeur} pour une parcelle
    Retourne liste de {feature, impact} triee par abs(impact) desc
    """
    row_df = pd.DataFrame([row_dict])[feature_cols].fillna(0)
    sv = explainer(row_df)
    impacts = sv.values[0]
    result = sorted(
        [{"feature": f, "impact": round(float(v), 4)} for f, v in zip(feature_cols, impacts)],
        key=lambda x: abs(x["impact"]),
        reverse=True
    )
    return result[:top_n]


def sauvegarder_explainer(explainer):
    path = MODEL_DIR / "shap_explainer.joblib"
    joblib.dump(explainer, path)
    print(f"Explainer SHAP sauvegarde: {path}")


def main():
    print("=" * 60)
    print("ETAPE 2 - EXPLICATION SHAP")
    print("=" * 60)

    # 1. Chargement
    model = joblib.load(MODEL_PATH)
    X, feature_cols = charger_donnees()
    print(f"Modele et donnees charges ({X.shape[0]} parcelles, {X.shape[1]} features)")

    # 2. Calcul SHAP
    explainer, shap_values = calculer_shap(model, X, feature_cols)

    # 3. Graphiques
    print("\n--- Generation des graphiques ---")
    sauvegarder_graphiques(shap_values, feature_cols)

    # 4. Rapport importance globale
    importance_df = rapport_importance_globale(shap_values, feature_cols)

    # 5. Demo explain_one sur premiere parcelle
    df = pd.read_csv(DATA_PATH)
    premiere_parcelle = df[feature_cols].fillna(df[feature_cols].median()).iloc[0].to_dict()
    top5 = explain_one(model, explainer, feature_cols, premiere_parcelle, top_n=5)
    print("\n--- Demo explain_one (1ere parcelle) ---")
    for item in top5:
        direction = "+" if item["impact"] > 0 else "-"
        print(f"  {direction} {item['feature']:<45} impact={item['impact']:+.3f}")

    # 6. Sauvegarde explainer
    sauvegarder_explainer(explainer)

    print("\n" + "=" * 60)
    print("ETAPE 2 TERMINEE AVEC SUCCES")
    print("=" * 60)


if __name__ == "__main__":
    main()
