"""Entraînement, évaluation et sauvegarde des modèles OliveTrace.

Toutes les performances enregistrées dans la fiche modèle (model_card.json) sont mesurées ici,
par validation croisée : aucune valeur n'est saisie à la main.
"""
import json
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate

from utils.config import (FEATURES, MODEL_CARD_PATH, MODEL_PATH, MODELS_DIR, PCA_PATH, PREPROCESSING_PATH,
                          RANDOM_STATE, REGIONS, TARGET_REGION, TARGET_ZONE, ZONES)
from utils.data_loader import load_dataset
from utils.preprocessing import CANDIDATES, build_pca_pipeline, build_pipeline, features_matrix


def _bootstrap_f1(estimator, X, y, n_boot=200):
    scores = []
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        oob = np.setdiff1d(np.arange(n), idx)
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue
        m = clone(estimator).fit(X[idx], y[idx])
        scores.append(f1_score(y[oob], m.predict(X[oob]), average="macro"))
    scores = np.array(scores)
    return {"moyenne": float(scores.mean()), "ic95_bas": float(np.percentile(scores, 2.5)),
            "ic95_haut": float(np.percentile(scores, 97.5)), "tirages": int(len(scores))}


def _evaluate_selected(estimator, X, y, classes):
    pred = cross_val_predict(estimator, X, y, cv=StratifiedKFold(10, shuffle=True, random_state=RANDOM_STATE))
    rep = classification_report(y, pred, labels=classes, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "accuracy_equilibree": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "kappa": float(cohen_kappa_score(y, pred)),
        "erreurs": int((pred != y).sum()),
        "classes": classes,
        "matrice_confusion": confusion_matrix(y, pred, labels=classes).tolist(),
        "par_classe": {c: {"precision": float(rep[c]["precision"]), "rappel": float(rep[c]["recall"]),
                           "f1": float(rep[c]["f1-score"]), "effectif": int(rep[c]["support"])} for c in classes},
        "bootstrap": _bootstrap_f1(estimator, X, y),
    }


def train_and_save(progress=None) -> dict:
    """Compare les modèles candidats, retient le meilleur, l'évalue et sauvegarde tous les artefacts."""
    def etape(texte, valeur):
        if progress:
            progress(texte, valeur)

    debut = time.time()
    df = load_dataset()
    X = features_matrix(df)
    cibles = {"region": (df[TARGET_REGION].values, REGIONS), "zone": (df[TARGET_ZONE].values, ZONES)}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)

    # 1. Comparaison des modèles candidats
    comparaison = []
    total = len(CANDIDATES) * len(cibles)
    k = 0
    for cible, (y, _) in cibles.items():
        for nom, fabrique in CANDIDATES.items():
            k += 1
            etape(f"Évaluation : {nom} ({cible})", 0.05 + 0.6 * k / total)
            r = cross_validate(build_pipeline(fabrique()), X, y, cv=cv, scoring=["f1_macro", "accuracy"], n_jobs=-1)
            comparaison.append({"cible": cible, "modele": nom,
                                "f1_macro": float(r["test_f1_macro"].mean()), "f1_ecart_type": float(r["test_f1_macro"].std()),
                                "accuracy": float(r["test_accuracy"].mean())})

    # 2. Sélection : meilleur F1 macro sur la tâche la plus difficile (9 zones)
    zone_scores = [c for c in comparaison if c["cible"] == "zone"]
    meilleur = max(zone_scores, key=lambda c: c["f1_macro"])["modele"]

    # 3. Évaluation détaillée du modèle retenu
    metriques = {}
    for i, (cible, (y, classes)) in enumerate(cibles.items()):
        etape(f"Évaluation détaillée du modèle retenu ({cible})", 0.7 + 0.1 * i)
        metriques[cible] = _evaluate_selected(build_pipeline(CANDIDATES[meilleur]()), X, y, classes)

    # 4. Entraînement final sur toutes les données et sauvegarde
    etape("Entraînement final et sauvegarde", 0.92)
    modeles = {cible: build_pipeline(CANDIDATES[meilleur]()).fit(X, y) for cible, (y, _) in cibles.items()}
    pca = build_pca_pipeline().fit(X)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"region": modeles["region"], "zone": modeles["zone"], "features": FEATURES}, MODEL_PATH)
    joblib.dump(modeles["zone"].named_steps["preprocessing"], PREPROCESSING_PATH)
    joblib.dump(pca, PCA_PATH)

    estimateur = modeles["zone"].named_steps["classifier"]
    carte = {
        "date_entrainement": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "version_sklearn": sklearn.__version__,
        "version_python": platform.python_version(),
        "duree_secondes": round(time.time() - debut, 1),
        "echantillons": int(len(df)),
        "variables": FEATURES,
        "plages": {f: {"min": float(df[f].min()), "max": float(df[f].max())} for f in FEATURES},
        "modele_retenu": meilleur,
        "parametres": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                       for k, v in estimateur.get_params().items()},
        "pretraitement": "Standardisation (StandardScaler) intégrée au pipeline",
        "validation_comparaison": "Validation croisée stratifiée répétée (5 plis × 3 répétitions)",
        "validation_detaillee": "Prédictions hors échantillon par validation croisée stratifiée à 10 plis",
        "validation_bootstrap": "Bootstrap out-of-bag (200 tirages), intervalle de confiance à 95 %",
        "critere_selection": "F1 macro le plus élevé sur les 9 zones de production",
        "comparaison": comparaison,
        "metriques": metriques,
        "variance_pca": [float(v) for v in pca.named_steps["pca"].explained_variance_ratio_],
    }
    with open(MODEL_CARD_PATH, "w", encoding="utf-8") as f:
        json.dump(carte, f, ensure_ascii=False, indent=2)
    etape("Terminé", 1.0)
    return carte
