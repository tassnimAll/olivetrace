"""Chargement des modèles sauvegardés et prédiction de l'origine des échantillons."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from utils.config import (CONFIDENCE_HIGH, CONFIDENCE_MEDIUM, FEATURES, MODEL_CARD_PATH, MODEL_PATH, PCA_PATH,
                          RANGE_MARGIN, SUM_TOLERANCE, ZONE_TO_REGION, feature_label, region_label, zone_label)


class ModelesIndisponibles(Exception):
    pass


def artifacts_status() -> tuple:
    """Indique si les modèles sauvegardés sont utilisables avec la version de scikit-learn installée."""
    if not (MODEL_PATH.exists() and PCA_PATH.exists() and MODEL_CARD_PATH.exists()):
        return False, "Les modèles n'ont pas encore été entraînés."
    try:
        with open(MODEL_CARD_PATH, encoding="utf-8") as f:
            carte = json.load(f)
    except Exception:
        return False, "La fiche du modèle est illisible."
    if carte.get("version_sklearn") != sklearn.__version__:
        return False, (f"Les modèles ont été entraînés avec scikit-learn {carte.get('version_sklearn')} "
                       f"(version installée : {sklearn.__version__}).")
    return True, ""


def load_artifacts() -> dict:
    """Charge le modèle entraîné, la PCA et la fiche modèle. Lève ModelesIndisponibles si impossible."""
    ok, raison = artifacts_status()
    if not ok:
        raise ModelesIndisponibles(raison)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=UserWarning)
            modeles = joblib.load(MODEL_PATH)
            pca = joblib.load(PCA_PATH)
    except Exception as e:
        raise ModelesIndisponibles(f"Chargement impossible des modèles : {e}")
    with open(MODEL_CARD_PATH, encoding="utf-8") as f:
        carte = json.load(f)
    return {"region": modeles["region"], "zone": modeles["zone"], "features": modeles["features"],
            "pca": pca, "carte": carte}


def confidence_level(p: float) -> str:
    if p >= CONFIDENCE_HIGH:
        return "Élevée"
    if p >= CONFIDENCE_MEDIUM:
        return "Moyenne"
    return "Faible"


def _alertes(ligne: pd.Series, plages: dict, region: str, zone: str) -> str:
    messages = []
    hors = []
    for f in FEATURES:
        lo, hi = plages[f]["min"], plages[f]["max"]
        marge = (hi - lo) * RANGE_MARGIN
        if ligne[f] < lo - marge or ligne[f] > hi + marge:
            hors.append(feature_label(f).replace("Acide ", ""))
    if hors:
        messages.append("Valeurs inhabituelles : " + ", ".join(hors))
    somme = float(ligne[FEATURES].sum())
    if abs(somme - 100) > SUM_TOLERANCE:
        messages.append(f"Somme des acides = {somme:.1f} %")
    if ZONE_TO_REGION.get(zone) != region:
        messages.append("Zone et région prédites incohérentes")
    return " · ".join(messages)


def predict(echantillons: pd.DataFrame, artefacts: dict) -> pd.DataFrame:
    """Prédit la région et la zone de chaque échantillon avec le modèle sauvegardé.

    `echantillons` doit contenir les 8 colonnes d'acides gras (valeurs numériques valides)
    et une colonne `reference`.
    """
    X = echantillons[artefacts["features"]].astype(float).values
    m_reg, m_zone = artefacts["region"], artefacts["zone"]
    p_reg = m_reg.predict_proba(X)
    p_zone = m_zone.predict_proba(X)
    res = echantillons[["reference"] + FEATURES].copy().reset_index(drop=True)
    res["region_predite"] = m_reg.classes_[p_reg.argmax(axis=1)]
    res["zone_predite"] = m_zone.classes_[p_zone.argmax(axis=1)]
    res["confiance_region"] = p_reg.max(axis=1)
    res["confiance_zone"] = p_zone.max(axis=1)
    res["niveau_confiance"] = [confidence_level(min(a, b)) for a, b in zip(res["confiance_region"], res["confiance_zone"])]
    plages = artefacts["carte"]["plages"]
    res["alertes"] = [_alertes(res.loc[i], plages, res.loc[i, "region_predite"], res.loc[i, "zone_predite"])
                      for i in range(len(res))]
    for j, c in enumerate(m_reg.classes_):
        res[f"p_region__{c}"] = p_reg[:, j]
    for j, c in enumerate(m_zone.classes_):
        res[f"p_zone__{c}"] = p_zone[:, j]
    return res


def probabilities(res_ligne: pd.Series, niveau: str) -> pd.Series:
    """Probabilités d'une ligne de résultat (niveau = 'region' ou 'zone'), triées."""
    prefixe = f"p_{niveau}__"
    p = res_ligne[[c for c in res_ligne.index if c.startswith(prefixe)]].astype(float)
    p.index = [c.replace(prefixe, "") for c in p.index]
    return p.sort_values(ascending=False)


def pca_coordinates(echantillons: pd.DataFrame, artefacts: dict) -> np.ndarray:
    return artefacts["pca"].transform(echantillons[FEATURES].astype(float).values)


def results_for_display(res: pd.DataFrame) -> pd.DataFrame:
    """Tableau lisible (libellés français) pour l'affichage et l'export."""
    out = pd.DataFrame({
        "Référence": res["reference"],
        "Région prédite": res["region_predite"].map(region_label),
        "Confiance région": res["confiance_region"],
        "Zone prédite": res["zone_predite"].map(zone_label),
        "Confiance zone": res["confiance_zone"],
        "Niveau de confiance": res["niveau_confiance"],
        "Alertes": res["alertes"].replace("", "—"),
    })
    for f in FEATURES:
        out[feature_label(f)] = res[f]
    return out
