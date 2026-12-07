"""Contrôles de qualité : dataset de référence, saisie manuelle et fichiers importés."""
import unicodedata

import numpy as np
import pandas as pd

from utils.config import FEATURES, SUM_TOLERANCE, feature_label, fr, zone_label

# Noms de colonnes acceptés dans un fichier importé (en plus des noms officiels)
ALIASES = {
    "palmitique": "palmitic", "acide palmitique": "palmitic",
    "palmitoleique": "palmitoleic", "acide palmitoleique": "palmitoleic",
    "stearique": "stearic", "acide stearique": "stearic",
    "oleique": "oleic", "acide oleique": "oleic",
    "linoleique": "linoleic", "acide linoleique": "linoleic",
    "linolenique": "linolenic", "acide linolenique": "linolenic",
    "arachidique": "arachidic", "acide arachidique": "arachidic",
    "eicosenoique": "eicosenoic", "acide eicosenoique": "eicosenoic",
}
REFERENCE_ALIASES = ["reference", "référence", "ref", "id", "echantillon", "échantillon", "sample", "nom"]


def _normaliser(nom: str) -> str:
    s = unicodedata.normalize("NFKD", str(nom)).encode("ascii", "ignore").decode().strip().lower()
    return " ".join(s.replace("_", " ").split())


# ----------------------------------------------------------------------------- fichiers importés
def read_uploaded_csv(fichier) -> pd.DataFrame:
    """Lit un CSV en détectant le séparateur (virgule ou point-virgule) et la virgule décimale."""
    contenu = fichier.getvalue() if hasattr(fichier, "getvalue") else fichier.read()
    if not contenu:
        raise ValueError("Le fichier est vide.")
    texte = None
    for encodage in ["utf-8-sig", "latin-1"]:
        try:
            texte = contenu.decode(encodage)
            break
        except UnicodeDecodeError:
            continue
    premiere = texte.splitlines()[0] if texte.strip() else ""
    sep = ";" if premiere.count(";") > premiere.count(",") else ","
    from io import StringIO
    df = pd.read_csv(StringIO(texte), sep=sep, decimal="," if sep == ";" else ".")
    if df.empty:
        raise ValueError("Le fichier ne contient aucune ligne de données.")
    return df


def validate_batch(brut: pd.DataFrame) -> dict:
    """Vérifie un fichier importé. Retourne les données nettoyées et un rapport de validation."""
    rapport = {"erreurs": [], "avertissements": [], "infos": []}
    renommage = {}
    for col in brut.columns:
        n = _normaliser(col)
        if n in FEATURES:
            renommage[col] = n
        elif n in ALIASES:
            renommage[col] = ALIASES[n]
    df = brut.rename(columns=renommage)

    manquantes = [f for f in FEATURES if f not in df.columns]
    if manquantes:
        rapport["erreurs"].append("Colonnes obligatoires absentes : " + ", ".join(manquantes)
                                  + ". Colonnes attendues : " + ", ".join(FEATURES) + ".")
        return {"valide": False, "rapport": rapport, "donnees": None, "lignes_valides": None, "detail": None}

    ref_col = next((c for c in df.columns if _normaliser(c) in REFERENCE_ALIASES), None)
    references = df[ref_col].astype(str) if ref_col else pd.Series([f"Ligne {i + 2}" for i in range(len(df))])
    if not ref_col:
        rapport["infos"].append("Aucune colonne de référence trouvée : les échantillons sont nommés par leur n° de ligne.")

    texte = df[FEATURES].astype(str).apply(lambda s: s.str.strip())
    present = df[FEATURES].notna() & (texte != "") & (texte.apply(lambda s: s.str.lower()) != "nan")
    valeurs = texte.apply(lambda s: pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce"))
    valeurs = valeurs.where(present)
    non_numeriques = (valeurs.isna() & present).sum()
    manquants = (~present).sum()
    negatifs = (valeurs < 0).sum()
    sup100 = (valeurs > 100).sum()

    detail = pd.DataFrame({"Variable": [feature_label(f) for f in FEATURES],
                           "Valeurs manquantes": manquants.values,
                           "Valeurs non numériques": non_numeriques.values,
                           "Valeurs négatives": negatifs.values,
                           "Valeurs > 100 %": sup100.values})

    lignes_ok = valeurs.notna().all(axis=1) & (valeurs >= 0).all(axis=1) & (valeurs <= 100).all(axis=1)
    if non_numeriques.sum():
        rapport["avertissements"].append(f"{int(non_numeriques.sum())} valeur(s) non numérique(s) détectée(s).")
    if manquants.sum():
        rapport["avertissements"].append(f"{int(manquants.sum())} valeur(s) manquante(s) détectée(s).")
    if negatifs.sum():
        rapport["avertissements"].append(f"{int(negatifs.sum())} valeur(s) négative(s) : un pourcentage ne peut pas être négatif.")
    if sup100.sum():
        rapport["avertissements"].append(f"{int(sup100.sum())} valeur(s) supérieure(s) à 100 %.")
    if (~lignes_ok).any():
        rapport["avertissements"].append(f"{int((~lignes_ok).sum())} ligne(s) seront ignorées car incomplètes ou invalides.")
    if lignes_ok.sum() == 0:
        rapport["erreurs"].append("Aucune ligne exploitable : vérifiez le contenu du fichier.")

    sommes = valeurs[lignes_ok].sum(axis=1)
    hors_somme = int((sommes.sub(100).abs() > SUM_TOLERANCE).sum())
    if hors_somme:
        rapport["avertissements"].append(f"{hors_somme} échantillon(s) dont la somme des acides s'écarte de plus de "
                                         f"{SUM_TOLERANCE:.0f} points de 100 %.")
    rapport["infos"].append(f"{len(df)} ligne(s) lue(s), {int(lignes_ok.sum())} exploitable(s).")

    donnees = valeurs.copy()
    donnees.insert(0, "reference", references.values)
    return {"valide": not rapport["erreurs"], "rapport": rapport, "donnees": donnees,
            "lignes_valides": lignes_ok.values, "detail": detail}


# ----------------------------------------------------------------------------- saisie manuelle
def validate_sample(valeurs: dict) -> dict:
    erreurs, avertissements = [], []
    for f in FEATURES:
        v = valeurs.get(f)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            erreurs.append(f"{feature_label(f)} : valeur manquante.")
        elif v < 0:
            erreurs.append(f"{feature_label(f)} : une valeur négative est impossible.")
        elif v > 100:
            erreurs.append(f"{feature_label(f)} : une valeur ne peut pas dépasser 100 %.")
    if not erreurs:
        somme = sum(valeurs[f] for f in FEATURES)
        if abs(somme - 100) > SUM_TOLERANCE:
            avertissements.append(f"La somme des 8 acides gras vaut {fr(somme)} % : une analyse complète est "
                                  "normalement proche de 100 %. Vérifiez la saisie.")
    return {"erreurs": erreurs, "avertissements": avertissements}


# ----------------------------------------------------------------------------- dataset de référence
def iqr_outliers(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    q1, q3 = df[FEATURES].quantile(0.25), df[FEATURES].quantile(0.75)
    iqr = q3 - q1
    return (df[FEATURES] < q1 - k * iqr) | (df[FEATURES] > q3 + k * iqr)


def quality_summary(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    n = len(df)
    ab = iqr_outliers(df, k)
    t = pd.DataFrame({
        "Variable": [feature_label(f) for f in FEATURES],
        "Manquantes": df[FEATURES].isna().sum().values,
        "Négatives": (df[FEATURES] < 0).sum().values,
        "Nulles (0 %)": (df[FEATURES] == 0).sum().values,
        "Aberrantes (IQR)": ab.sum().values,
    })
    for c in ["Manquantes", "Négatives", "Nulles (0 %)", "Aberrantes (IQR)"]:
        t[f"{c} (%)"] = t[c] / n * 100

    def statut(l):
        if l["Manquantes"] or l["Négatives"]:
            return "À corriger"
        if l["Nulles (0 %)"] or l["Aberrantes (IQR)"]:
            return "À surveiller"
        return "Conforme"

    t["Statut"] = t.apply(statut, axis=1)
    return t


def quality_report_text(df: pd.DataFrame, k: float = 1.5) -> list:
    """Constats synthétiques calculés sur le dataset (aucune valeur saisie à la main)."""
    q = quality_summary(df, k)
    somme = df[FEATURES].sum(axis=1)
    doublons = int(df.duplicated(subset=FEATURES).sum())
    zeros = (df[FEATURES] == 0)
    zones_zero = df.loc[zeros.any(axis=1), "area"].value_counts()
    constats = [
        ("Complétude", "Conforme" if q["Manquantes"].sum() == 0 else "À corriger",
         f"{int(q['Manquantes'].sum())} valeur manquante sur {len(df) * len(FEATURES)} mesures."),
        ("Valeurs négatives", "Conforme" if q["Négatives"].sum() == 0 else "À corriger",
         f"{int(q['Négatives'].sum())} valeur négative : les mesures sont des pourcentages, donc toujours positives."),
        ("Doublons", "Conforme" if doublons == 0 else "À surveiller",
         f"{doublons} profil chimique en double."),
        ("Cohérence des pourcentages", "Conforme" if (somme.sub(100).abs() <= SUM_TOLERANCE).all() else "À surveiller",
         f"La somme des 8 acides est comprise entre {fr(somme.min())} % et {fr(somme.max())} % "
         f"(moyenne {fr(somme.mean())} %)."),
        ("Valeurs nulles", "À surveiller" if zeros.values.sum() else "Conforme",
         f"{int(zeros.values.sum())} mesure(s) à 0 %, principalement : "
         + ", ".join(f"{zone_label(z)} ({n})" for z, n in zones_zero.head(3).items())
         + ". Il s'agit de quantités inférieures au seuil de détection, caractéristiques de ces zones."),
        ("Valeurs aberrantes", "À surveiller",
         f"{int(q['Aberrantes (IQR)'].sum())} valeur(s) hors de l'intervalle [Q1 − {fr(k, 1)}·IQR ; Q3 + {fr(k, 1)}·IQR]. "
         "Elles correspondent à des profils typiques de certaines zones et sont conservées."),
    ]
    return constats
