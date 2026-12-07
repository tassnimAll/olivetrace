"""Analyses avancées d'un échantillon : typicité, explication, conformité et sensibilité.

Tous les calculs utilisent le référentiel réel (572 huiles) et le modèle sauvegardé.
"""
import numpy as np
import pandas as pd

from utils.config import FEATURES, ZONE_TO_REGION, ZONES, feature_label, fr, region_label, zone_label

# Seuils de décision (documentés dans l'interface et la documentation technique)
TYPICITY_WARN = 95      # au-delà du 95e centile du référentiel : profil inhabituel
TYPICITY_ALERT = 99     # au-delà du 99e centile : hors référentiel
CONFORMITY_ZONE = 0.50  # probabilité minimale de la zone déclarée pour conclure à la conformité
CONFORMITY_REGION = 0.50
REG = 0.05              # régularisation des formes de nuage (comme la QDA)


# ----------------------------------------------------------------------------- profils des zones
def build_profiles(df: pd.DataFrame) -> dict:
    """Moyenne, écart-type et forme (covariance régularisée) de chaque zone, en unités standardisées."""
    X = df[FEATURES].values.astype(float)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    Z = (X - mu) / sd
    zones = {}
    for z in ZONES:
        Zz = Z[df["area"].values == z]
        cov = np.cov(Zz.T)
        cov = (1 - REG) * cov + REG * np.eye(len(FEATURES))
        zones[z] = {"mean": Zz.mean(axis=0), "inv": np.linalg.inv(cov), "sd": Zz.std(axis=0, ddof=1),
                    "raw": df.loc[df["area"] == z, FEATURES]}
    profils = {"mu": mu, "sd": sd, "zones": zones}
    profils["reference"] = typicity_distance(df[FEATURES], profils)
    return profils


def _standardise(X, profils):
    return (np.asarray(X, dtype=float) - profils["mu"]) / profils["sd"]


def zone_distances(X, profils) -> pd.DataFrame:
    """Distance de Mahalanobis (au carré) de chaque échantillon au nuage de chaque zone."""
    Z = _standardise(X, profils)
    out = {}
    for z, p in profils["zones"].items():
        d = Z - p["mean"]
        out[z] = np.einsum("ij,jk,ik->i", d, p["inv"], d)
    return pd.DataFrame(out)


def typicity_distance(X, profils) -> np.ndarray:
    """Distance à la zone la plus proche : plus elle est grande, plus l'huile est inhabituelle."""
    return zone_distances(X, profils).min(axis=1).values


def typicity(X, profils) -> pd.DataFrame:
    """Centile de chaque échantillon par rapport aux 572 huiles du référentiel, et statut."""
    d = typicity_distance(X, profils)
    ref = np.sort(profils["reference"])
    centile = np.searchsorted(ref, d, side="right") / len(ref) * 100
    statut = np.where(centile > TYPICITY_ALERT, "Hors référentiel",
                      np.where(centile > TYPICITY_WARN, "Inhabituel", "Typique"))
    zone_proche = zone_distances(X, profils).idxmin(axis=1).values
    return pd.DataFrame({"distance": d, "centile": np.minimum(centile, 100), "typicite": statut,
                         "zone_la_plus_proche": zone_proche})


def typicity_sentence(ligne) -> str:
    c = fr(ligne["centile"], 0)
    if ligne["typicite"] == "Typique":
        return (f"Profil cohérent avec le référentiel (indice de typicité : {c} sur 100 ; vigilance au-delà de "
                f"{TYPICITY_WARN}, alerte au-delà de {TYPICITY_ALERT}).")
    if ligne["typicite"] == "Inhabituel":
        return (f"Profil inhabituel (indice {c} sur 100) : l'échantillon est plus éloigné des zones connues que "
                f"{TYPICITY_WARN} % des huiles de référence. La prédiction doit être confirmée.")
    return (f"Profil hors référentiel (indice {c} sur 100) : l'échantillon est plus éloigné des zones connues que "
            f"{TYPICITY_ALERT} % des huiles de référence. Il peut provenir d'une origine absente du référentiel ou "
            "d'un mélange ; la prédiction n'est pas fiable.")


# ----------------------------------------------------------------------------- explication
def explain(valeurs: pd.Series, zone_predite: str, zone_rivale: str, profils) -> pd.DataFrame:
    """Lecture acide par acide : chaque acide rapproche-t-il l'échantillon de la zone prédite ou de la rivale ?

    Pour chaque acide, on compare l'écart (en écarts-types de la zone) à la zone prédite et à la zone rivale.
    Score positif = l'acide ressemble davantage à la zone prédite.
    """
    z = _standardise(valeurs[FEATURES].values.reshape(1, -1), profils)[0]
    p1, p2 = profils["zones"][zone_predite], profils["zones"][zone_rivale]
    e1 = (z - p1["mean"]) / np.maximum(p1["sd"], 0.05)
    e2 = (z - p2["mean"]) / np.maximum(p2["sd"], 0.05)
    score = (e2 ** 2 - e1 ** 2) / 2
    brut = {z_: profils["zones"][z_]["raw"].mean() for z_ in (zone_predite, zone_rivale)}
    t = pd.DataFrame({
        "acide": FEATURES,
        "Acide gras": [feature_label(f) for f in FEATURES],
        "Échantillon (%)": valeurs[FEATURES].astype(float).values,
        f"Moyenne {zone_label(zone_predite)} (%)": brut[zone_predite].values,
        f"Moyenne {zone_label(zone_rivale)} (%)": brut[zone_rivale].values,
        "score": np.clip(score, -25, 25),
    })
    t["Penche vers"] = np.where(t["score"] > 0.5, zone_label(zone_predite),
                                np.where(t["score"] < -0.5, zone_label(zone_rivale), "Neutre"))
    return t.sort_values("score", ascending=False).reset_index(drop=True)


def explanation_sentence(expl: pd.DataFrame, zone_predite: str, zone_rivale: str) -> str:
    pour = expl[expl["score"] > 0.5].head(3)["Acide gras"].str.replace("Acide ", "").tolist()
    contre = expl[expl["score"] < -0.5].sort_values("score").head(2)["Acide gras"].str.replace("Acide ", "").tolist()
    texte = f"Ce qui distingue {zone_label(zone_predite)} de {zone_label(zone_rivale)} : "
    texte += ("les teneurs en " + ", ".join(pour) + " sont typiques de " + zone_label(zone_predite)) if pour else \
        "aucun acide ne se démarque nettement"
    if contre:
        texte += "; en revanche, " + ", ".join(contre) + " rapproche" + ("nt" if len(contre) > 1 else "") + \
                 f" l'échantillon de {zone_label(zone_rivale)}"
    return texte + "."


def zone_ranges(df: pd.DataFrame, zone: str) -> pd.DataFrame:
    """Plage typique (5e – 95e centile) de chaque acide dans une zone."""
    d = df.loc[df["area"] == zone, FEATURES]
    return pd.DataFrame({"Acide gras": [feature_label(f) for f in FEATURES], "acide": FEATURES,
                         "Minimum": d.min().values, "5e centile": d.quantile(0.05).values,
                         "Médiane": d.median().values, "95e centile": d.quantile(0.95).values,
                         "Maximum": d.max().values, "Moyenne générale": df[FEATURES].mean().values})


def position_vs_zone(valeurs: pd.Series, df: pd.DataFrame, zone: str) -> pd.DataFrame:
    r = zone_ranges(df, zone)
    v = valeurs[FEATURES].astype(float).values
    r.insert(1, "Échantillon", v)
    r["Situation"] = np.where(v < r["5e centile"], "En dessous", np.where(v > r["95e centile"], "Au-dessus", "Dans la plage"))
    return r


# ----------------------------------------------------------------------------- conformité
VERDICTS = ["Conforme", "À vérifier", "Non conforme", "Hors référentiel"]


def conformity(res_ligne: pd.Series, typ_ligne: pd.Series, zone_declaree: str) -> dict:
    """Verdict sur une origine déclarée (zone de production), à partir des probabilités du modèle."""
    region_declaree = ZONE_TO_REGION[zone_declaree]
    p_zone = float(res_ligne.get(f"p_zone__{zone_declaree}", 0.0))
    p_region = float(res_ligne.get(f"p_region__{region_declaree}", 0.0))
    zone_pred, region_pred = res_ligne["zone_predite"], res_ligne["region_predite"]
    if typ_ligne["typicite"] == "Hors référentiel":
        verdict = "Hors référentiel"
        motif = ("Le profil chimique ne ressemble à aucune zone du référentiel : l'origine déclarée ne peut être ni "
                 "confirmée ni infirmée. Une analyse complémentaire est nécessaire.")
    elif p_zone >= CONFORMITY_ZONE and typ_ligne["typicite"] == "Typique":
        verdict = "Conforme"
        motif = (f"Le profil chimique est compatible avec l'origine déclarée : probabilité de {fr(p_zone * 100, 1)} % "
                 f"pour {zone_label(zone_declaree)}.")
    elif p_zone >= CONFORMITY_ZONE:
        verdict = "À vérifier"
        motif = (f"La zone déclarée est la plus probable ({fr(p_zone * 100, 1)} %), mais le profil est inhabituel "
                 "pour le référentiel.")
    elif p_region >= CONFORMITY_REGION:
        verdict = "À vérifier"
        motif = (f"La région déclarée ({region_label(region_declaree)}) est confirmée ({fr(p_region * 100, 1)} %), "
                 f"mais la zone la plus probable est {zone_label(zone_pred)} et non {zone_label(zone_declaree)} "
                 f"({fr(p_zone * 100, 1)} %). Les zones voisines d'une même région peuvent être confondues.")
    else:
        verdict = "Non conforme"
        motif = (f"Le profil chimique correspond à {region_label(region_pred)} ({zone_label(zone_pred)}), "
                 f"pas à l'origine déclarée : probabilité de {fr(p_region * 100, 1)} % seulement pour "
                 f"{region_label(region_declaree)}.")
    return {"verdict": verdict, "motif": motif, "zone_declaree": zone_declaree, "region_declaree": region_declaree,
            "p_zone_declaree": p_zone, "p_region_declaree": p_region}


# ----------------------------------------------------------------------------- sensibilité
def sensitivity(valeurs: pd.Series, acide: str, modele, df: pd.DataFrame, n: int = 60) -> pd.DataFrame:
    """Probabilités de chaque zone quand on fait varier une seule teneur, les autres restant fixes."""
    lo, hi = float(df[acide].min()), float(df[acide].max())
    marge = (hi - lo) * 0.1
    grille = np.linspace(max(0.0, lo - marge), hi + marge, n)
    X = np.tile(valeurs[FEATURES].astype(float).values, (n, 1))
    X[:, FEATURES.index(acide)] = grille
    p = modele.predict_proba(X)
    out = pd.DataFrame(p, columns=modele.classes_)
    out.insert(0, "valeur", grille)
    return out


def enrich(res: pd.DataFrame, profils) -> pd.DataFrame:
    """Ajoute la typicité aux résultats et l'intègre aux alertes et au niveau de confiance.

    Un profil hors référentiel est ramené à une confiance « Faible », un profil inhabituel à « Moyenne » au plus :
    une probabilité élevée n'a de sens que si l'échantillon ressemble aux huiles connues.
    """
    out = res.copy()
    t = typicity(out[FEATURES], profils)
    out["distance_typicite"] = t["distance"].values
    out["indice_typicite"] = t["centile"].values
    out["typicite"] = t["typicite"].values
    niveaux, alertes = [], []
    for niveau, statut, alerte in zip(out["niveau_confiance"], out["typicite"], out["alertes"]):
        a = [x for x in str(alerte).split(" · ") if x and x != "nan"]
        if statut == "Hors référentiel":
            niveau = "Faible"
            a.insert(0, "Profil hors référentiel")
        elif statut == "Inhabituel":
            niveau = "Moyenne" if niveau == "Élevée" else niveau
            a.insert(0, "Profil inhabituel")
        niveaux.append(niveau)
        alertes.append(" · ".join(a))
    out["niveau_confiance"] = niveaux
    out["alertes"] = alertes
    return out
