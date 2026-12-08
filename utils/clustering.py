"""Regroupement automatique des échantillons (sans utiliser leur origine) et comparaison avec les vraies origines."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from utils.config import FEATURES, RANDOM_STATE, ZONES, zone_label

METHODES = {"kmeans": "Partitionnement (K-means)", "ward": "Hiérarchique (Ward)"}


def standardize(df: pd.DataFrame) -> np.ndarray:
    return StandardScaler().fit_transform(df[FEATURES].values)


def fit_groups(Z: np.ndarray, methode: str, k: int) -> np.ndarray:
    """Étiquettes de groupe numérotées à partir de 1."""
    if methode == "kmeans":
        etiquettes = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit_predict(Z)
    else:
        etiquettes = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    return etiquettes + 1


def scan(df: pd.DataFrame, k_min: int = 2, k_max: int = 10) -> pd.DataFrame:
    """Qualité des regroupements et accord avec les origines pour chaque nombre de groupes."""
    Z = standardize(df)
    lignes = []
    for methode in METHODES:
        for k in range(k_min, k_max + 1):
            g = fit_groups(Z, methode, k)
            lignes.append({"methode": methode, "k": k, "silhouette": silhouette_score(Z, g),
                           "accord_region": adjusted_rand_score(df["region"], g),
                           "accord_zone": adjusted_rand_score(df["area"], g)})
    return pd.DataFrame(lignes)


def composition(df: pd.DataFrame, groupes: np.ndarray) -> pd.DataFrame:
    """Nombre d'échantillons de chaque zone dans chaque groupe (lignes = zones, colonnes = groupes)."""
    t = pd.crosstab(df["area"], groupes).reindex(ZONES).fillna(0).astype(int)
    t.columns = [f"Groupe {c}" for c in t.columns]
    t.index = [zone_label(z) for z in t.index]
    return t


def group_summary(df: pd.DataFrame, groupes: np.ndarray) -> pd.DataFrame:
    """Pour chaque groupe : effectif, zone dominante et part de cette zone (pureté)."""
    lignes = []
    for g in sorted(np.unique(groupes)):
        sous = df[groupes == g]
        comptes = sous["area"].value_counts()
        lignes.append({"Groupe": f"Groupe {g}", "Échantillons": len(sous),
                       "Zone dominante": zone_label(comptes.index[0]),
                       "Part de la zone dominante": comptes.iloc[0] / len(sous),
                       "Zones présentes": int((comptes > 0).sum())})
    return pd.DataFrame(lignes)


def group_profiles(df: pd.DataFrame, groupes: np.ndarray) -> pd.DataFrame:
    """Teneur moyenne standardisée (écart à la moyenne générale, en écarts-types) de chaque groupe."""
    Z = pd.DataFrame(standardize(df), columns=FEATURES)
    prof = Z.groupby(groupes).mean()
    prof.index = [f"Groupe {g}" for g in prof.index]
    return prof
