"""Prétraitement : le même pipeline sert à l'entraînement et à la prédiction (pas de fuite de données)."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from utils.config import FEATURES, RANDOM_STATE


def build_preprocessing() -> StandardScaler:
    """Standardisation des 8 acides gras (moyenne 0, écart-type 1)."""
    return StandardScaler()


def build_pipeline(estimator) -> Pipeline:
    """Pipeline complet : la standardisation est recalculée uniquement sur les données d'apprentissage."""
    return Pipeline([("preprocessing", build_preprocessing()), ("classifier", estimator)])


def build_pca_pipeline() -> Pipeline:
    return Pipeline([("preprocessing", build_preprocessing()), ("pca", PCA(random_state=RANDOM_STATE))])


# Modèles candidats (réglages issus de l'optimisation par validation croisée imbriquée du projet)
CANDIDATES = {
    "Analyse discriminante quadratique (QDA)": lambda: QuadraticDiscriminantAnalysis(reg_param=0.01),
    "SVM à noyau RBF": lambda: SVC(C=10, gamma=0.05, probability=True, random_state=RANDOM_STATE),
    "Régression logistique": lambda: LogisticRegression(C=10, max_iter=5000),
    "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}


def features_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extrait les 8 variables, toujours dans le même ordre que pendant l'entraînement."""
    return df[FEATURES].astype(float).values
