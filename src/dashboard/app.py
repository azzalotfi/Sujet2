"""
Étape 6 - Dashboard Streamlit
Visualisation interactive de prédiction de rendement de tomate.
"""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import folium_static

# ─── Chemin racine ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predict import predict_parcelle

# ─── Config page ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prédiction Rendement Tomate",
    page_icon="🍅",
    layout="wide",
)

# ─── Chargement liste features ────────────────────────────────────────────────
@st.cache_data
def charger_feature_cols():
    with open(ROOT / "models" / "final" / "feature_cols.json") as f:
        return json.load(f)

@st.cache_data
def charger_feature_medians():
    with open(ROOT / "models" / "final" / "feature_medians.json") as f:
        return json.load(f)

@st.cache_data
def charger_donnees_dev():
    df = pd.read_csv(ROOT / "TomateProduction" / "dev_set_07.csv")
    return df

@st.cache_data
def charger_shap_bar_img():
    path = ROOT / "reports" / "figures" / "shap_importance_bar.png"
    return str(path)


feature_cols    = charger_feature_cols()
feature_medians = charger_feature_medians()
df_dev          = charger_donnees_dev()

# ─── Titre ───────────────────────────────────────────────────────────────────
st.title("🍅 Modèle prédictif de tonnage à la parcelle de tomate")
st.markdown(
    "Prédiction du rendement (t/ha) basée sur **XGBoost** + "
    "**SHAP** + **Conformal Prediction** (IC 95%)"
)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Paramètres")

mode = st.sidebar.radio(
    "Mode de saisie",
    ["Sélection parcelle (dataset)", "Saisie manuelle des features clés"],
    index=0,
)

date_plantation = st.sidebar.date_input(
    "Date de plantation",
    value=pd.Timestamp("2026-04-15"),
    help="Utilisée pour estimer la date de récolte (~105 jours)"
)

top_n = st.sidebar.slider("Top N features SHAP", min_value=3, max_value=15, value=5)

# ─── Saisie features ─────────────────────────────────────────────────────────
features_input = {}

if mode == "Sélection parcelle (dataset)":
    parcelle_ids = df_dev["polygon_id"].astype(str).tolist()
    selected_id  = st.selectbox("Choisir une parcelle du dataset", parcelle_ids)
    row          = df_dev[df_dev["polygon_id"].astype(str) == selected_id].iloc[0]
    features_input = {col: row[col] for col in feature_cols}

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("NDVI moyen S2",       f"{row.get('ndvi_mean_s2', 'N/A'):.3f}" if pd.notna(row.get('ndvi_mean_s2')) else "N/A")
    col2.metric("ET₀ moyen S2 (mm/j)", f"{row.get('et0_mean_s2', 'N/A'):.2f}"  if pd.notna(row.get('et0_mean_s2')) else "N/A")
    col3.metric("Sable (%)",           f"{row.get('sand', 'N/A'):.1f}"          if pd.notna(row.get('sand')) else "N/A")
    col4.metric("Rendement réel",      f"{row.get('rendement_tha', '?'):.1f} t/ha" if pd.notna(row.get('rendement_tha')) else "N/A")
    
    # Carte interactive — coordonnées déterministes basées sur polygon_id
    st.markdown("### 🗺️ Localisation parcelle")
    # Générer des coordonnées stables (même parcelle = même position) dans la zone
    # de production de tomate en Tunisie (région Cap Bon / Nabeul / Bizerte)
    pid_hash = int(hashlib.md5(str(selected_id).encode()).hexdigest(), 16)
    map_center_lat = 36.5 + (pid_hash % 10000) / 10000.0 * 0.9       # 36.5°N – 37.4°N
    map_center_lon = 9.8  + ((pid_hash >> 16) % 10000) / 10000.0 * 1.2  # 9.8°E – 11.0°E
    
    col_map, col_ndvi = st.columns([1, 1])

    with col_map:
        m = folium.Map(
            location=[map_center_lat, map_center_lon],
            zoom_start=13,
            tiles="OpenStreetMap"
        )
        folium.Marker(
            location=[map_center_lat, map_center_lon],
            popup=f"Parcelle: {selected_id}<br>Surface: {row.get('area_polygon', '?'):.2f} ha",
            tooltip=f"📍 {selected_id}",
            icon=folium.Icon(color="green", icon="leaf")
        ).add_to(m)
        # Zone en fonction de la surface réelle (area_polygon en ha)
        area_ha = float(row.get("area_polygon", 2.5))
        radius_m = int(np.sqrt(area_ha * 10000 / np.pi))
        folium.Circle(
            location=[map_center_lat, map_center_lon],
            radius=radius_m,
            color="#2ecc71",
            fill=True,
            fillColor="#2ecc71",
            fillOpacity=0.25,
            tooltip=f"Surface: ~{area_ha:.1f} ha"
        ).add_to(m)
        folium_static(m, width=340, height=350)

    with col_ndvi:
        # Courbe NDVI saisonnière (ndvi_max par saison S1→S4)
        st.markdown("**📈 Profil NDVI saisonnier**")
        saisons = ["S1\n(Germ.)", "S2\n(Crois.)", "S3\n(Florai.)", "S4\n(Matur.)"]
        ndvi_vals = [
            row.get("ndvi_max_s1", np.nan),
            row.get("ndvi_max_s2", np.nan),
            row.get("ndvi_max_s3", np.nan),
            row.get("ndvi_max_s4", np.nan),
        ]
        ndvi_std_vals = [
            abs(float(row.get("ndvi_std_s1", 0.1))),
            abs(float(row.get("ndvi_std_s2", 0.1))),
            abs(float(row.get("ndvi_std_s3", 0.1))),
            abs(float(row.get("ndvi_std_s4", 0.1))),
        ]
        xs = np.arange(len(saisons))
        ys = [float(v) if pd.notna(v) else 0.0 for v in ndvi_vals]

        fig_ndvi, ax_ndvi = plt.subplots(figsize=(4, 3))
        ax_ndvi.plot(xs, ys, "o-", color="#27ae60", linewidth=2.5, markersize=8)
        ax_ndvi.fill_between(
            xs,
            [y - s for y, s in zip(ys, ndvi_std_vals)],
            [y + s for y, s in zip(ys, ndvi_std_vals)],
            alpha=0.2, color="#27ae60"
        )
        ax_ndvi.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
        ax_ndvi.set_xticks(xs)
        ax_ndvi.set_xticklabels(saisons, fontsize=9)
        ax_ndvi.set_ylabel("NDVI max (normalisé)", fontsize=9)
        ax_ndvi.set_title(f"Évolution NDVI — parcelle {selected_id}", fontsize=10)
        ax_ndvi.spines["top"].set_visible(False)
        ax_ndvi.spines["right"].set_visible(False)
        ax_ndvi.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_ndvi, use_container_width=True)
        plt.close()

else:
    st.markdown("### Saisie des principales features")
    c1, c2, c3 = st.columns(3)
    with c1:
        features_input["ndvi_mean_s2"]  = st.number_input("NDVI moyen S2",         value=float(feature_medians.get("ndvi_mean_s2", 0.55)),  step=0.01, format="%.3f")
        features_input["ndvi_std_s2"]   = st.number_input("NDVI écart-type S2",    value=float(feature_medians.get("ndvi_std_s2", 0.1)),    step=0.01, format="%.3f")
        features_input["nri_mean_s3"]   = st.number_input("NRI moyen S3",          value=float(feature_medians.get("nri_mean_s3", 0.4)),    step=0.01, format="%.3f")
    with c2:
        features_input["et0_mean_s2"]   = st.number_input("ET₀ moyen S2 (mm/j)",   value=float(feature_medians.get("et0_mean_s2", 4.0)),    step=0.1,  format="%.2f")
        features_input["sand"]          = st.number_input("Sable (%)",              value=float(feature_medians.get("sand", 40.0)),          step=1.0,  format="%.1f")
        features_input["clay"]          = st.number_input("Argile (%)",             value=float(feature_medians.get("clay", 25.0)),          step=1.0,  format="%.1f")
    with c3:
        features_input["ratio_sand_clay"] = st.number_input("Ratio sable/argile",  value=float(feature_medians.get("ratio_sand_clay", 1.6)), step=0.1, format="%.2f")
        features_input["bdod"]          = st.number_input("Densité bulk (cg/cm³)",  value=float(feature_medians.get("bdod", 140.0)),         step=1.0,  format="%.1f")
    st.caption("*Les 192 autres features sont imputées par médiane du dataset d'entraînement.*")

# ─── Prédiction ───────────────────────────────────────────────────────────────
st.divider()

if st.button("🔮 Prédire le rendement", type="primary", use_container_width=True):
    with st.spinner("Calcul en cours..."):
        result = predict_parcelle(
            features_input=features_input,
            date_plantation=str(date_plantation),
            top_n_shap=top_n,
        )

    # ── Résultats principaux ─────────────────────────────────────────────────
    st.markdown("## 📊 Résultats")

    m1, m2, m3, m4 = st.columns(4)
    tonnage   = result["tonnage_predit_t"]
    ic_bas    = result["intervalle_confiance_95"][0]
    ic_haut   = result["intervalle_confiance_95"][1]
    classe    = result["classe_rendement"]
    date_r    = result["date_recolte_estimee"] or "N/A"

    couleur_classe = {"faible": "🔴", "moyen": "🟡", "fort": "🟢"}.get(classe, "⚪")

    m1.metric("Tonnage prédit",       f"{tonnage:.1f} t/ha")
    m2.metric("IC 95% bas",           f"{ic_bas:.1f} t/ha")
    m3.metric("IC 95% haut",          f"{ic_haut:.1f} t/ha")
    m4.metric("Classe rendement",     f"{couleur_classe} {classe.upper()}")

    st.info(f"📅 **Date de récolte estimée :** {date_r}  |  Largeur IC 95% : {ic_haut - ic_bas:.1f} t/ha")

    # ── Visualisation IC ─────────────────────────────────────────────────────
    col_plot, col_shap = st.columns([1, 2])

    with col_plot:
        st.markdown("### Prédiction & Intervalle 95%")
        fig, ax = plt.subplots(figsize=(4, 5))
        ax.errorbar(
            x=0, y=tonnage,
            yerr=[[tonnage - ic_bas], [ic_haut - tonnage]],
            fmt="o", color="#e74c3c", ecolor="#e74c3c",
            capsize=12, markersize=12, linewidth=3
        )
        ax.set_ylim(max(0, ic_bas - 20), ic_haut + 20)
        ax.set_ylabel("Rendement (t/ha)", fontsize=12)
        ax.set_xticks([])
        ax.axhline(tonnage, color="#e74c3c", linestyle="--", alpha=0.4)
        ax.set_title(f"Prédit : {tonnage:.1f} t/ha\nIC 95% : [{ic_bas:.1f}, {ic_haut:.1f}]", fontsize=11)
        ax.grid(axis="y", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_shap:
        st.markdown("### Top features SHAP")
        shap_data = result["top_features_shap"]
        features  = [d["feature"] for d in shap_data]
        impacts   = [d["impact"]  for d in shap_data]
        colors    = ["#2ecc71" if v > 0 else "#e74c3c" for v in impacts]

        fig2, ax2 = plt.subplots(figsize=(7, max(4, len(features) * 0.55)))
        bars = ax2.barh(features[::-1], impacts[::-1], color=colors[::-1])
        ax2.axvline(0, color="black", linewidth=1.2)
        ax2.set_xlabel("Impact SHAP (t/ha)", fontsize=11)
        ax2.set_title(f"Top {top_n} drivers du modèle", fontsize=12)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        for bar, val in zip(bars, impacts[::-1]):
            ax2.text(
                val + (0.05 if val >= 0 else -0.05),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}",
                va="center", ha="left" if val >= 0 else "right", fontsize=9
            )
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    # ── Table détail SHAP ────────────────────────────────────────────────────
    with st.expander("📋 Détail SHAP (tableau)"):
        df_shap = pd.DataFrame(shap_data)
        df_shap["direction"] = df_shap["impact"].apply(lambda v: "▲ augmente" if v > 0 else "▼ diminue")
        df_shap["impact_abs"] = df_shap["impact"].abs()
        df_shap = df_shap.sort_values("impact_abs", ascending=False).drop("impact_abs", axis=1)
        st.dataframe(df_shap, use_container_width=True)

# ─── Onglet global SHAP ──────────────────────────────────────────────────────
st.divider()
with st.expander("🌍 Importance SHAP globale (tout le dataset)"):
    shap_img = charger_shap_bar_img()
    if Path(shap_img).exists():
        st.image(shap_img, caption="Importance SHAP globale - Top 20 features", use_container_width=True)
    else:
        st.warning("Graphique SHAP non trouvé. Relancer explain_shap.py.")

# ─── Métriques modèle ────────────────────────────────────────────────────────
with st.expander("📈 Métriques du modèle (CV spatiale)"):
    try:
        with open(ROOT / "reports" / "metrics" / "train_metrics.json") as f:
            metrics = json.load(f)
        mc1, mc2, mc3 = st.columns(3)
        mae  = metrics.get('mae_global',  metrics.get('mae_mean'))
        rmse = metrics.get('rmse_global', metrics.get('rmse_mean'))
        mape = metrics.get('mape_global', metrics.get('mape_mean'))
        mc1.metric("MAE (t/ha)",  f"{mae:.2f}"  if mae  is not None else "N/A")
        mc2.metric("RMSE (t/ha)", f"{rmse:.2f}" if rmse is not None else "N/A")
        mc3.metric("MAPE (%)",    f"{mape:.2f}" if mape is not None else "N/A")
        par_classe = metrics.get('mape_par_classe', {})
        st.caption(f"MAPE moyen: {par_classe.get('moyen', metrics.get('mape_moyen', 'N/A'))} | "
                   f"MAPE fort: {par_classe.get('fort', metrics.get('mape_fort', 'N/A'))} | "
                   f"MAPE faible: {par_classe.get('faible', metrics.get('mape_faible', 'N/A'))}")
    except FileNotFoundError:
        st.info("Métriques non disponibles.")

    try:
        with open(ROOT / "reports" / "metrics" / "interval_calibration.json") as f:
            ic_metrics = json.load(f)
        st.markdown(
            f"**Couverture IC 95%** : {ic_metrics.get('couverture_oof_pct', 'N/A')}% | "
            f"**Marge conformal** : ±{ic_metrics.get('marge_95_tha', 'N/A')} t/ha"
        )
    except FileNotFoundError:
        pass

st.caption("Hackathon Prédiction Agronomique · Sujet 2 - Tomate · XGBoost + SHAP + Conformal Prediction")
