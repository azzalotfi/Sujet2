"""
Script de test complet du projet — toutes les parties du scenario jury.
Usage: .venv\Scripts\python.exe test_scenario.py
"""
import sys
import json
import time
import requests

BASE = "http://localhost:8000"
OK = "\033[92m[OK]\033[0m"
KO = "\033[91m[KO]\033[0m"
TITRE = "\033[96m"
RESET = "\033[0m"
GRAS = "\033[1m"

resultats = []

def titre(txt):
    print(f"\n{TITRE}{'='*60}{RESET}")
    print(f"{TITRE}  {txt}{RESET}")
    print(f"{TITRE}{'='*60}{RESET}")

def check(nom, condition, valeur=""):
    status = OK if condition else KO
    print(f"  {status}  {nom}: {valeur}")
    resultats.append((nom, condition))
    return condition


# ─── TEST 1 : Health ──────────────────────────────────────────────────────────
titre("TEST 1 — GET /health")
r = requests.get(f"{BASE}/health", timeout=5)
d = r.json()
check("Status HTTP", r.status_code == 200, r.status_code)
check("status = ok", d.get("status") == "ok", d.get("status"))
check("version présente", bool(d.get("version")), d.get("version"))
check("modele présent", bool(d.get("modele")), d.get("modele"))


# ─── TEST 2 : Features ────────────────────────────────────────────────────────
titre("TEST 2 — GET /api/features")
r = requests.get(f"{BASE}/api/features", timeout=5)
d = r.json()
check("Status HTTP", r.status_code == 200, r.status_code)
check("200 features exactement", d.get("count") == 200, d.get("count"))
check("Liste non vide", len(d.get("features", [])) > 0, f"{len(d.get('features',[]))} features")
check("Contient 'ratio_sand_clay'", "ratio_sand_clay" in d["features"], "")


# ─── TEST 3 : Prédiction avec features réelles ────────────────────────────────
titre("TEST 3 — POST /api/predire-rendement")
payload = {
    "parcelle": {
        "id": "DEMO_JURY_001",
        "date_plantation": "2025-04-15",
        "features": {
            "ndvi_mean_s2": 0.55,
            "et0_mean_s2": 4.2,
            "sand": 42.0,
            "clay": 24.0,
            "ratio_sand_clay": 1.75,
        }
    },
    "date_prediction": "2025-08-10",
    "top_n_shap": 5
}
r = requests.post(f"{BASE}/api/predire-rendement", json=payload, timeout=15)
d = r.json()
tonnage = d.get("tonnage_predit_t", 0)
ic = d.get("intervalle_confiance_95", [0, 0])
shap = d.get("top_features_shap", [])

check("Status HTTP", r.status_code == 200, r.status_code)
check("Tonnage > 0", tonnage > 0, f"{tonnage:.1f} t/ha")
check("Tonnage < 300", tonnage < 300, f"{tonnage:.1f} t/ha")
check("IC borne_basse <= tonnage", ic[0] <= tonnage, f"[{ic[0]:.1f}, {ic[1]:.1f}]")
check("IC tonnage <= borne_haute", tonnage <= ic[1], f"[{ic[0]:.1f}, {ic[1]:.1f}]")
check("5 features SHAP", len(shap) == 5, f"{len(shap)} features")
check("SHAP avec impact signé", all("impact" in s for s in shap), "")
check("classe_rendement valide", d.get("classe_rendement") in ("faible","moyen","fort"), d.get("classe_rendement"))
check("date_recolte_estimee présente", bool(d.get("date_recolte_estimee")), d.get("date_recolte_estimee"))
print(f"\n  {GRAS}Prédiction centrale : {tonnage:.1f} t/ha{RESET}")
print(f"  IC 95% : [{ic[0]:.1f}, {ic[1]:.1f}] t/ha")
print(f"  Classe : {d.get('classe_rendement','?').upper()}")
print(f"  Récolte estimée : {d.get('date_recolte_estimee','?')}")
print(f"  Top features SHAP :")
for s in shap:
    signe = "+" if s["impact"] >= 0 else ""
    print(f"    {signe}{s['impact']:.3f}  ←  {s['feature']}")


# ─── TEST 4 : Prédiction features vides (imputation) ─────────────────────────
titre("TEST 4 — Imputation features manquantes")
payload_vide = {
    "parcelle": {"id": "IMPUTATION_TEST", "features": {}},
    "date_prediction": "2025-08-10",
    "top_n_shap": 3
}
r = requests.post(f"{BASE}/api/predire-rendement", json=payload_vide, timeout=15)
d2 = r.json()
check("Status HTTP", r.status_code == 200, r.status_code)
check("Tonnage > 0 sans features", d2.get("tonnage_predit_t", 0) > 0, f"{d2.get('tonnage_predit_t', 0):.1f} t/ha")
check("IC valides", d2["intervalle_confiance_95"][0] <= d2["intervalle_confiance_95"][1], "")


# ─── TEST 5 : Collecte features réelles ───────────────────────────────────────
titre("TEST 5 — POST /api/collecte-features (Open-Meteo + SoilGrids)")
print("  Appel API externe (peut prendre 5-20s)...")
t0 = time.time()
payload_c = {
    "polygone": {
        "type": "Polygon",
        "coordinates": [[[9.8, 36.8], [9.85, 36.8], [9.85, 36.75], [9.8, 36.75], [9.8, 36.8]]]
    },
    "date_plantation": "2025-04-15",
    "date_prediction": "2025-08-10"
}
r = requests.post(f"{BASE}/api/collecte-features", json=payload_c, timeout=30)
elapsed = time.time() - t0
d = r.json()

check("Status HTTP", r.status_code == 200, r.status_code)
check(f"Réponse en < 25s", elapsed < 25, f"{elapsed:.1f}s")

# NDVI
ndvi = d.get("ndvi", {})
check("NDVI series présente", len(ndvi.get("ndvi_series", [])) > 0, f"{len(ndvi.get('ndvi_series', []))} images")
check("NDVI max > min", ndvi.get("ndvi_max", 0) > ndvi.get("ndvi_min", 0), f"max={ndvi.get('ndvi_max')}, min={ndvi.get('ndvi_min')}")

# Météo
m = d.get("meteo", {})
source_meteo = m.get("source", "")
check("Météo source remplie", bool(source_meteo), source_meteo)
check("Météo source Open-Meteo (réelle ou fallback)", "Open-Meteo" in source_meteo, source_meteo)
check("Temp > 0", m.get("temperature_moy_c", 0) > 0, f"{m.get('temperature_moy_c')}°C")
check("ET0 > 0", m.get("et0_cumul_mm", 0) > 0, f"{m.get('et0_cumul_mm')} mm")
check("GDD base10 > 0", m.get("gdd_base10", 0) > 0, m.get("gdd_base10"))
is_real_meteo = "simulation" not in source_meteo.lower()
if is_real_meteo:
    print(f"  \033[92m  -> Donnees REELLES Open-Meteo collectees\033[0m")
else:
    print(f"  \033[93m  -> Fallback (API Open-Meteo inaccessible)\033[0m")

# Sol
s = d.get("sol", {})
source_sol = s.get("source", "")
check("Sol source remplie", bool(source_sol), source_sol)
check("Sol sand_pct > 0", s.get("sand_pct", 0) > 0, f"{s.get('sand_pct')}%")
check("Sol clay_pct > 0", s.get("clay_pct", 0) > 0, f"{s.get('clay_pct')}%")
check("Sol pH entre 4 et 10", 4 <= s.get("ph_h2o", 0) <= 10, s.get("ph_h2o"))
is_real_sol = "simulation" not in source_sol.lower()
if is_real_sol:
    print(f"  \033[92m  -> Donnees REELLES SoilGrids collectees\033[0m")
else:
    print(f"  \033[93m  -> Fallback SoilGrids (API inaccessible ou pixel null)\033[0m")

print(f"\n  Détails collecte :")
print(f"    Centroid    : lat={d.get('centroid',{}).get('lat')}, lon={d.get('centroid',{}).get('lon')}")
print(f"    NDVI max     : {ndvi.get('ndvi_max')} | min: {ndvi.get('ndvi_min')} | amplitude: {ndvi.get('ndvi_seasonal_amplitude')}")
print(f"    Temp moy     : {m.get('temperature_moy_c')}°C | Stress: {m.get('jours_stress_thermique_gt35c')} jours | GDD: {m.get('gdd_base10')}")
print(f"    Sol sable    : {s.get('sand_pct')}% | argile: {s.get('clay_pct')}% | pH: {s.get('ph_h2o')}")


# ─── TEST 6 : Validation input incorrecte ─────────────────────────────────────
titre("TEST 6 — Validation erreurs input")
r_bad = requests.post(f"{BASE}/api/predire-rendement", json={}, timeout=5)
check("Body vide → 422", r_bad.status_code == 422, r_bad.status_code)

r_bad2 = requests.post(f"{BASE}/api/predire-rendement", json={
    "parcelle": {"id": "x", "features": {}},
    "top_n_shap": 999
}, timeout=5)
check("top_n_shap=999 → 422", r_bad2.status_code == 422, r_bad2.status_code)


# ─── RÉSUMÉ ───────────────────────────────────────────────────────────────────
titre("RÉSUMÉ FINAL")
passed = sum(1 for _, ok in resultats if ok)
total = len(resultats)
echecs = [(n, ok) for n, ok in resultats if not ok]

print(f"\n  Score : {passed}/{total} tests réussis")
if echecs:
    print(f"\n  Échecs :")
    for n, _ in echecs:
        print(f"    {KO} {n}")
else:
    print(f"  {OK} {GRAS}TOUS LES TESTS PASSENT !{RESET}")

print(f"\n{'='*60}")
