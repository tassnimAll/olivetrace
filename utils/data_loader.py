"""Chargement du dataset (source unique) et de l'historique des analyses."""
from datetime import datetime

import pandas as pd

from utils.config import DATA_PATH, FEATURES, LOG_PATH, TARGET_REGION, TARGET_ZONE


def load_dataset() -> pd.DataFrame:
    """Lit le dataset de référence et ajoute un identifiant d'échantillon (E-001, E-002…)."""
    df = pd.read_csv(DATA_PATH)
    manquantes = [c for c in [TARGET_REGION, TARGET_ZONE] + FEATURES if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes absentes du dataset de référence : {', '.join(manquantes)}")
    df = df[[TARGET_REGION, TARGET_ZONE] + FEATURES].copy()
    df[TARGET_REGION] = df[TARGET_REGION].astype(str)
    df[TARGET_ZONE] = df[TARGET_ZONE].astype(str)
    df.insert(0, "echantillon", [f"E-{i:03d}" for i in range(1, len(df) + 1)])
    return df


# ----------------------------------------------------------------------------- historique
LOG_COLUMNS = ["date", "source", "reference"] + FEATURES + [
    "region_predite", "zone_predite", "confiance_region", "confiance_zone", "niveau_confiance", "alertes",
    "typicite", "zone_declaree", "verdict"]


def load_log() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        log = pd.read_csv(LOG_PATH)
    except Exception:
        return pd.DataFrame(columns=LOG_COLUMNS)
    for c in LOG_COLUMNS:
        if c not in log.columns:
            log[c] = None
    return log[LOG_COLUMNS]


def append_log(resultats: pd.DataFrame, source: str) -> None:
    """Ajoute des prédictions à l'historique (fichier CSV local)."""
    if resultats.empty:
        return
    lignes = pd.DataFrame({
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "reference": resultats["reference"].astype(str).values,
        **{f: resultats[f].values for f in FEATURES},
        "region_predite": resultats["region_predite"].values,
        "zone_predite": resultats["zone_predite"].values,
        "confiance_region": resultats["confiance_region"].values,
        "confiance_zone": resultats["confiance_zone"].values,
        "niveau_confiance": resultats["niveau_confiance"].values,
        "alertes": resultats["alertes"].values,
        **{c: (resultats[c].values if c in resultats.columns else "")
           for c in ["typicite", "zone_declaree", "verdict"]},
    })
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():
        ancien = load_log()
        lignes = pd.concat([ancien, lignes], ignore_index=True)
    lignes[LOG_COLUMNS].to_csv(LOG_PATH, index=False)


def clear_log() -> None:
    if LOG_PATH.exists():
        LOG_PATH.unlink()
