"""Analyses statistiques calculées sur le dataset réel, avec leur interprétation."""
import numpy as np
import pandas as pd
from scipy import stats

from utils.config import FEATURES, feature_label, fr, region_label, zone_label

ALPHA = 0.05


def _fmt_p(p):
    if p < 0.001:
        return "< 0,001"
    return fr(p, 3)


def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    d = df[FEATURES].describe().T
    t = pd.DataFrame({
        "Moyenne (%)": d["mean"], "Écart-type": d["std"], "Minimum": d["min"], "1er quartile": d["25%"],
        "Médiane": d["50%"], "3e quartile": d["75%"], "Maximum": d["max"],
        "Coef. de variation (%)": d["std"] / d["mean"] * 100, "Asymétrie": df[FEATURES].skew(),
    })
    t.index = [feature_label(f) for f in FEATURES]
    return t


def group_means(df: pd.DataFrame, cible: str) -> pd.DataFrame:
    m = df.groupby(cible)[FEATURES].mean()
    return m


def normality_tests(df: pd.DataFrame, cible: str) -> pd.DataFrame:
    lignes = []
    libelle = region_label if cible == "region" else zone_label
    for f in FEATURES:
        for g, valeurs in df.groupby(cible)[f]:
            if len(valeurs) < 3 or valeurs.nunique() < 3:
                continue
            W, p = stats.shapiro(valeurs)
            normal = p >= ALPHA
            lignes.append({
                "Test": "Shapiro-Wilk", "Variable": feature_label(f), "Groupe": libelle(g),
                "Statistique": f"W = {fr(W, 3)}", "p-value": p, "p-value (texte)": _fmt_p(p),
                "Interprétation": ("Aucun écart significatif à la loi normale" if normal
                                   else "La distribution s'écarte significativement d'une loi normale"),
                "Conclusion": "Normale" if normal else "Non normale",
            })
    return pd.DataFrame(lignes)


def _force(eta):
    if eta >= 0.14:
        return "fort"
    if eta >= 0.06:
        return "moyen"
    if eta >= 0.01:
        return "faible"
    return "négligeable"


def group_tests(df: pd.DataFrame, cible: str) -> pd.DataFrame:
    """ANOVA à un facteur et Kruskal-Wallis pour chaque acide gras, avec la taille d'effet (η²)."""
    nom = "la région" if cible == "region" else "la zone de production"
    lignes = []
    for f in FEATURES:
        groupes = [g.values for _, g in df.groupby(cible)[f]]
        F, p_anova = stats.f_oneway(*groupes)
        H, p_kw = stats.kruskal(*groupes)
        moyenne = df[f].mean()
        ss_inter = sum(len(g) * (g.mean() - moyenne) ** 2 for g in groupes)
        ss_total = ((df[f] - moyenne) ** 2).sum()
        eta2 = ss_inter / ss_total
        for test, stat, p in [("ANOVA à un facteur", f"F = {fr(F, 1)}", p_anova),
                              ("Kruskal-Wallis", f"H = {fr(H, 1)}", p_kw)]:
            sig = p < ALPHA
            lignes.append({
                "Test": test, "Variable": feature_label(f), "code": f, "Statistique": stat, "p-value": p,
                "p-value (texte)": _fmt_p(p), "η²": eta2,
                "Interprétation": (f"Les teneurs diffèrent selon {nom} (effet {_force(eta2)}, η² = {fr(eta2, 2)})."
                                   if sig else f"Aucune différence significative selon {nom} (η² = {fr(eta2, 2)})."),
                "Conclusion": "Variable discriminante" if sig and eta2 >= 0.14 else
                              ("Différence significative" if sig else "Non discriminante"),
            })
    return pd.DataFrame(lignes)


def effect_sizes(df: pd.DataFrame) -> pd.DataFrame:
    t = group_tests(df, "region")
    z = group_tests(df, "area")
    out = pd.DataFrame({
        "Région": t[t.Test == "Kruskal-Wallis"].set_index("code")["η²"],
        "Zone": z[z.Test == "Kruskal-Wallis"].set_index("code")["η²"],
    })
    out.index = [feature_label(f) for f in out.index]
    return out


def correlation_tests(df: pd.DataFrame, methode: str = "pearson") -> pd.DataFrame:
    fonction = stats.pearsonr if methode == "pearson" else stats.spearmanr
    nom_test = "Corrélation de Pearson" if methode == "pearson" else "Corrélation de Spearman"
    lignes = []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1:]:
            r, p = fonction(df[a], df[b])
            force = "forte" if abs(r) >= 0.7 else "modérée" if abs(r) >= 0.4 else "faible"
            sens = "positive" if r > 0 else "négative"
            lignes.append({
                "Test": nom_test, "Variable": f"{feature_label(a)} / {feature_label(b)}",
                "Statistique": f"r = {fr(r, 2)}", "r": r, "p-value": p, "p-value (texte)": _fmt_p(p),
                "Interprétation": f"Corrélation {sens} {force}",
                "Conclusion": "Liaison significative" if p < ALPHA else "Pas de liaison significative",
            })
    return pd.DataFrame(lignes).sort_values("r", key=np.abs, ascending=False)


def region_comparison(df: pd.DataFrame, cible: str = "region") -> pd.DataFrame:
    """Moyenne ± écart-type de chaque acide par groupe."""
    g = df.groupby(cible)[FEATURES]
    m, s = g.mean(), g.std()
    libelle = region_label if cible == "region" else zone_label
    t = pd.DataFrame({feature_label(f): [f"{fr(m.loc[i, f])} ± {fr(s.loc[i, f])}" for i in m.index] for f in FEATURES},
                     index=[libelle(i) for i in m.index])
    t.insert(0, "Échantillons", df[cible].value_counts().reindex(m.index).values)
    return t
