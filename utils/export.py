"""Exports CSV et rapports PDF (générés avec Matplotlib, sans dépendance supplémentaire)."""
import io
import textwrap
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from utils.config import (FEATURES, GRIS, LOGO_PATH, OLIVE, OLIVE_DARK, OR, REGION_COLORS, SAUGE, TEXTE,
                          ZONE_COLORS, feature_label, fr, pct, region_label, zone_label)
from utils.prediction import probabilities

A4 = (8.27, 11.69)
LIMITES = [
    "Le modèle a été entraîné sur 572 huiles d'olive italiennes (3 régions, 9 zones de production). "
    "Il ne peut attribuer un échantillon qu'à l'une de ces origines.",
    "Une huile provenant d'un autre pays, d'une autre zone ou issue d'un mélange sera rattachée à l'origine "
    "connue la plus proche : un niveau de confiance faible ou une alerte doivent alerter l'utilisateur.",
    "Les données de référence datent de 1983 ; des évolutions variétales ou climatiques peuvent modifier "
    "les profils chimiques actuels.",
    "Le résultat est une aide à la décision et ne remplace pas une expertise de laboratoire officielle.",
]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV compatible Excel (séparateur point-virgule, virgule décimale, UTF-8 avec BOM)."""
    return df.to_csv(index=False, sep=";", decimal=",", float_format="%.4f").encode("utf-8-sig")


# ----------------------------------------------------------------------------- mise en page
def _nouvelle_page(pdf_titre, sous_titre):
    fig = plt.figure(figsize=A4)
    fig.patch.set_facecolor("white")
    bandeau = fig.add_axes([0, 0.925, 1, 0.075])
    bandeau.set_facecolor(OLIVE_DARK)
    bandeau.set_xticks([]); bandeau.set_yticks([])
    for s in bandeau.spines.values():
        s.set_visible(False)
    try:
        logo = plt.imread(str(LOGO_PATH))
        ax_logo = fig.add_axes([0.03, 0.932, 0.25, 0.06])
        ax_logo.imshow(logo)
        ax_logo.axis("off")
    except Exception:
        fig.text(0.05, 0.96, "OLIVETRACE", color="white", fontsize=16, fontweight="bold", va="center")
    fig.text(0.95, 0.972, pdf_titre, color="white", fontsize=12.5, fontweight="bold", ha="right", va="center")
    fig.text(0.95, 0.947, sous_titre, color="#D9DDC6", fontsize=8.5, ha="right", va="center")
    fig.text(0.5, 0.02, f"OliveTrace · Document généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')} · "
                        "Aide à la décision, ne remplace pas une expertise officielle",
             ha="center", fontsize=7, color=GRIS)
    return fig


def _titre_section(fig, y, texte):
    fig.text(0.06, y, texte.upper(), fontsize=10, fontweight="bold", color=OLIVE, va="center")
    fig.add_artist(plt.Line2D([0.06, 0.94], [y - 0.012, y - 0.012], color="#DDD7C6", lw=0.8))
    return y - 0.035


def _paragraphe(fig, y, texte, largeur=110, taille=8.5, couleur=TEXTE, puce=False):
    lignes = textwrap.wrap(texte, largeur)
    for i, l in enumerate(lignes):
        prefixe = "•  " if puce and i == 0 else ("   " if puce else "")
        fig.text(0.07, y, prefixe + l, fontsize=taille, color=couleur, va="top")
        y -= 0.017
    return y - 0.004


def _tableau(fig, rect, data, colonnes, largeurs=None, taille=8):
    ax = fig.add_axes(rect)
    ax.axis("off")
    t = ax.table(cellText=data, colLabels=colonnes, loc="upper center", cellLoc="left", colLoc="left",
                 colWidths=largeurs)
    t.auto_set_font_size(False)
    t.set_fontsize(taille)
    t.scale(1, 1.35)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#E4DFCF")
        if r == 0:
            cell.set_facecolor("#EEF0E4")
            cell.set_text_props(fontweight="bold", color=OLIVE_DARK)
        else:
            cell.set_facecolor("white" if r % 2 else "#FAF8F2")
    return ax


def _barres_proba(fig, rect, p, niveau, titre):
    ax = fig.add_axes(rect)
    lib = region_label if niveau == "region" else zone_label
    coul = REGION_COLORS if niveau == "region" else ZONE_COLORS
    p = p.sort_values()
    ax.barh([lib(i) for i in p.index], p.values, color=[coul.get(i, SAUGE) for i in p.index])
    for i, v in enumerate(p.values):
        ax.text(min(v + 0.02, 0.98), i, f"{v * 100:.1f} %", va="center", fontsize=7.5, color=TEXTE)
    ax.set_xlim(0, 1.12)
    ax.set_title(titre, fontsize=9, color=OLIVE_DARK, loc="left")
    ax.tick_params(labelsize=7.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def _pdf_bytes(pages):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------- rapport d'un échantillon
def sample_report_pdf(res_ligne: pd.Series, carte: dict, extras: dict = None) -> bytes:
    """Rapport d'un échantillon. `extras` (facultatif) : conformité, typicité, explication."""
    extras = extras or {}
    ref = str(res_ligne["reference"])
    titre = "Rapport de contrôle d'origine" if extras.get("conformite") else "Rapport d'identification"
    fig = _nouvelle_page(titre, f"Échantillon : {ref}")
    y = 0.895
    y = _titre_section(fig, y, "Caractéristiques de l'échantillon")
    plages = carte["plages"]
    lignes = [[feature_label(f), f"{fr(res_ligne[f])} %", f"{fr(plages[f]['min'])} – {fr(plages[f]['max'])} %"]
              for f in FEATURES]
    lignes.append(["Somme des 8 acides", f"{fr(sum(res_ligne[f] for f in FEATURES))} %", "≈ 100 %"])
    _tableau(fig, [0.06, y - 0.24, 0.88, 0.235], lignes, ["Acide gras", "Teneur mesurée", "Plage de référence"],
             [0.45, 0.25, 0.30])
    y -= 0.27

    y = _titre_section(fig, y, "Résultat de l'identification")
    resultat = [["Région d'origine prédite", region_label(res_ligne["region_predite"]), pct(res_ligne["confiance_region"])],
                ["Zone de production prédite", zone_label(res_ligne["zone_predite"]), pct(res_ligne["confiance_zone"])],
                ["Niveau de confiance global", res_ligne["niveau_confiance"], ""]]
    _tableau(fig, [0.06, y - 0.09, 0.88, 0.085], resultat, ["Élément", "Résultat", "Probabilité"], [0.45, 0.35, 0.20])
    y -= 0.115
    alertes = res_ligne["alertes"] if isinstance(res_ligne["alertes"], str) and res_ligne["alertes"] else ""
    y = _paragraphe(fig, y, "Alertes : " + (alertes if alertes else "aucune anomalie détectée sur cet échantillon."),
                    couleur="#8A3B2E" if alertes else OLIVE)

    y = _titre_section(fig, y - 0.005, "Probabilités estimées")
    _barres_proba(fig, [0.26, y - 0.13, 0.62, 0.11], probabilities(res_ligne, "region"), "region", "Par région")
    _barres_proba(fig, [0.26, 0.07, 0.62, (y - 0.17) - 0.07], probabilities(res_ligne, "zone"), "zone",
                  "Par zone de production")
    pages = [fig]
    fig = _nouvelle_page(titre, f"Échantillon : {ref} (suite)")
    y = 0.895
    conf = extras.get("conformite")
    if conf:
        y = _titre_section(fig, y, "Contrôle de l'origine déclarée")
        couleur = {"Conforme": OLIVE, "À vérifier": OR, "Non conforme": "#A64B3C"}.get(conf["verdict"], "#7A6A8C")
        fig.text(0.07, y, f"Origine déclarée : {zone_label(conf['zone_declaree'])} ({region_label(conf['region_declaree'])})",
                 fontsize=9, color=TEXTE, va="top")
        y -= 0.026
        fig.text(0.07, y, f"VERDICT : {conf['verdict'].upper()}", fontsize=13, fontweight="bold", color=couleur, va="top")
        y -= 0.032
        y = _paragraphe(fig, y, conf["motif"])
        y -= 0.01
    if extras.get("typicite") or extras.get("explication"):
        y = _titre_section(fig, y, "Analyse complémentaire")
        if extras.get("typicite"):
            y = _paragraphe(fig, y, "Typicité : " + extras["typicite"])
        if extras.get("explication"):
            y = _paragraphe(fig, y, "Lecture acide par acide : " + extras["explication"])
        y -= 0.01
    y = _titre_section(fig, y, "Modèle utilisé")
    mz, mr = carte["metriques"]["zone"], carte["metriques"]["region"]
    y = _paragraphe(fig, y, f"{carte['modele_retenu']}, entraîné le {carte['date_entrainement']} sur "
                            f"{carte['echantillons']} échantillons de référence. Performance mesurée par validation croisée : "
                            f"F1 macro de {fr(mr['f1_macro'], 3)} pour la région et de {fr(mz['f1_macro'], 3)} pour la zone "
                            f"(exactitude {pct(mz['accuracy'])}).")
    y = _titre_section(fig, y - 0.02, "Limites de l'analyse")
    for l in LIMITES:
        y = _paragraphe(fig, y, l, puce=True, taille=8.5)
    pages.append(fig)
    return _pdf_bytes(pages)


# ----------------------------------------------------------------------------- rapport d'un lot
def batch_report_pdf(res: pd.DataFrame, nom_fichier: str, carte: dict) -> bytes:
    pages = []
    fig = _nouvelle_page("Rapport d'analyse par lot", f"Fichier : {nom_fichier}")
    y = 0.895
    y = _titre_section(fig, y, "Synthèse")
    niveaux = res["niveau_confiance"].value_counts()
    alertes = int((res["alertes"].astype(str) != "").sum())
    if "verdict" in res.columns:
        v = res["verdict"].value_counts()
        y = _paragraphe(fig, y, "Contrôle de l'origine déclarée : " + " · ".join(f"{k} : {int(n)}" for k, n in v.items()) + ".")
    y = _paragraphe(fig, y, f"{len(res)} échantillon(s) analysé(s). Confiance élevée : {int(niveaux.get('Élevée', 0))} · "
                            f"moyenne : {int(niveaux.get('Moyenne', 0))} · faible : {int(niveaux.get('Faible', 0))}. "
                            f"Échantillons avec alerte : {alertes}.")
    ax = fig.add_axes([0.12, y - 0.2, 0.8, 0.18])
    zones = res["zone_predite"].map(zone_label).value_counts()
    ax.bar(zones.index, zones.values, color=OLIVE)
    ax.set_title("Zones identifiées", fontsize=9, color=OLIVE_DARK, loc="left")
    ax.tick_params(axis="x", rotation=25, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    y -= 0.31
    y = _titre_section(fig, y, "Résultats détaillés")
    avec_verdict = "verdict" in res.columns
    lignes = [[str(r["reference"])[:18], region_label(r["region_predite"]), pct(r["confiance_region"], 0),
               zone_label(r["zone_predite"]), pct(r["confiance_zone"], 0), r["niveau_confiance"],
               (r["verdict"] if avec_verdict else ("Oui" if r["alertes"] else "Non"))] for _, r in res.iterrows()]
    colonnes = ["Référence", "Région", "Conf.", "Zone", "Conf.", "Niveau", "Verdict" if avec_verdict else "Alerte"]
    largeurs = [0.17, 0.16, 0.07, 0.22, 0.07, 0.12, 0.19 if avec_verdict else 0.09]
    premier = 16
    _tableau(fig, [0.06, 0.05, 0.88, y - 0.06], lignes[:premier], colonnes, largeurs, taille=7)
    pages.append(fig)
    for debut in range(premier, len(lignes), 38):
        fig = _nouvelle_page("Rapport d'analyse par lot", f"Fichier : {nom_fichier} (suite)")
        _tableau(fig, [0.06, 0.05, 0.88, 0.85], lignes[debut:debut + 38], colonnes, largeurs, taille=7)
        pages.append(fig)
    fig = _nouvelle_page("Rapport d'analyse par lot", "Méthode et limites")
    y = _titre_section(fig, 0.895, "Modèle utilisé")
    mz = carte["metriques"]["zone"]
    y = _paragraphe(fig, y, f"{carte['modele_retenu']} entraîné le {carte['date_entrainement']}. F1 macro mesuré par "
                            f"validation croisée : {fr(carte['metriques']['region']['f1_macro'], 3)} (région), "
                            f"{fr(mz['f1_macro'], 3)} (zone). Le même prétraitement que lors de l'entraînement "
                            "(standardisation) est appliqué à chaque échantillon.")
    y = _titre_section(fig, y - 0.01, "Limites de l'analyse")
    for l in LIMITES:
        y = _paragraphe(fig, y, l, puce=True)
    pages.append(fig)
    return _pdf_bytes(pages)


# ----------------------------------------------------------------------------- rapport global
def global_report_pdf(df: pd.DataFrame, carte: dict, tests: pd.DataFrame, n_analyses: int) -> bytes:
    pages = []
    fig = _nouvelle_page("Rapport de synthèse", "Données de référence et performances du modèle")
    y = _titre_section(fig, 0.895, "Données de référence")
    y = _paragraphe(fig, y, f"{len(df)} échantillons d'huile d'olive, {df['region'].nunique()} régions, "
                            f"{df['area'].nunique()} zones de production, {len(FEATURES)} acides gras mesurés (en %). "
                            f"Échantillons identifiés avec OliveTrace à ce jour : {n_analyses}.")
    lignes = []
    for r in ["Southern Italy", "Sardinia", "Northern Italy"]:
        d = df[df.region == r]
        lignes.append([region_label(r), str(len(d))] + [fr(d[f].mean()) for f in ["oleic", "palmitic", "linoleic", "eicosenoic"]])
    _tableau(fig, [0.06, y - 0.1, 0.88, 0.095], lignes,
             ["Région", "Échantillons", "Oléique", "Palmitique", "Linoléique", "Eicosénoïque"],
             [0.24, 0.14, 0.15, 0.15, 0.15, 0.17])
    y -= 0.13
    y = _titre_section(fig, y, "Performances du modèle")
    mr, mz = carte["metriques"]["region"], carte["metriques"]["zone"]
    perf = [["Région (3 classes)", pct(mr["accuracy"]), fr(mr["f1_macro"], 3), fr(mr["kappa"], 3), str(mr["erreurs"])],
            ["Zone (9 classes)", pct(mz["accuracy"]), fr(mz["f1_macro"], 3), fr(mz["kappa"], 3), str(mz["erreurs"])]]
    _tableau(fig, [0.06, y - 0.07, 0.88, 0.065], perf, ["Niveau", "Exactitude", "F1 macro", "Kappa", "Erreurs"],
             [0.3, 0.17, 0.17, 0.17, 0.19])
    y -= 0.09
    y = _paragraphe(fig, y, f"Modèle retenu : {carte['modele_retenu']}. {carte['validation_detaillee']}. "
                            f"Intervalle de confiance à 95 % du F1 macro (zones, bootstrap) : "
                            f"[{fr(mz['bootstrap']['ic95_bas'], 3)} ; {fr(mz['bootstrap']['ic95_haut'], 3)}].", taille=8)
    ax = fig.add_axes([0.24, 0.14, 0.56, y - 0.18])
    m = np.array(mz["matrice_confusion"])
    ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Greens", vmin=0, vmax=1)
    noms = [zone_label(c) for c in mz["classes"]]
    ax.set_xticks(range(len(noms)), noms, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(noms)), noms, fontsize=7)
    for i in range(len(noms)):
        for j in range(len(noms)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7,
                        color="white" if m[i, j] / m[i].sum() > 0.5 else TEXTE)
    ax.set_title("Matrice de confusion des zones (lignes = origine réelle)", fontsize=9, color=OLIVE_DARK, loc="left")
    pages.append(fig)

    fig = _nouvelle_page("Rapport de synthèse", "Variables discriminantes et limites")
    y = _titre_section(fig, 0.895, "Différences entre régions (test de Kruskal-Wallis)")
    kw = tests[tests.Test == "Kruskal-Wallis"].sort_values("η²", ascending=False)
    lignes = [[r["Variable"], r["Statistique"], r["p-value (texte)"], fr(r["η²"], 2), r["Conclusion"]] for _, r in kw.iterrows()]
    _tableau(fig, [0.06, y - 0.26, 0.88, 0.255], lignes, ["Variable", "Statistique", "p-value", "η²", "Conclusion"],
             [0.27, 0.16, 0.13, 0.1, 0.34])
    y -= 0.29
    y = _titre_section(fig, y, "Limites")
    for l in LIMITES:
        y = _paragraphe(fig, y, l, puce=True)
    pages.append(fig)
    return _pdf_bytes(pages)
