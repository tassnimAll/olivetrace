"""Analyses : qualité des données et tests statistiques sur les différences entre origines."""
import pandas as pd
import streamlit as st

from utils import visualization as viz
from utils.config import FEATURES, feature_label, fr
from utils.data_validation import iqr_outliers, quality_report_text, quality_summary
from utils.export import to_csv_bytes
from utils.ui import (chart, get_correlation_tests, get_data, get_effect_sizes, get_group_tests,
                      get_normality_tests, page_header, table)

df = get_data()
page_header("Analyses", "Qualité du référentiel et différences statistiques entre les origines")
onglet_qualite, onglet_stats = st.tabs(["Qualité des données", "Analyse statistique"])

STATUT_ICONE = {"Conforme": ":material/check_circle:", "À surveiller": ":material/visibility:",
                "À corriger": ":material/error:"}

# ============================================================================= QUALITÉ
with onglet_qualite:
    k = st.slider("Sensibilité de la détection des valeurs aberrantes (coefficient IQR)", 1.0, 3.0, 1.5, 0.25,
                  help="Une valeur est aberrante si elle sort de l'intervalle [Q1 − k·IQR ; Q3 + k·IQR]. "
                       "Plus k est grand, moins la détection est sensible.")
    qualite = quality_summary(df, k)
    somme = df[FEATURES].sum(axis=1)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Valeurs manquantes", int(qualite["Manquantes"].sum()))
    c2.metric("Valeurs négatives", int(qualite["Négatives"].sum()))
    c3.metric("Valeurs nulles (0 %)", int(qualite["Nulles (0 %)"].sum()))
    c4.metric("Valeurs aberrantes", int(qualite["Aberrantes (IQR)"].sum()))
    c5.metric("Doublons", int(df.duplicated(subset=FEATURES).sum()))

    st.subheader("Rapport synthétique")
    constats = quality_report_text(df, k)
    for titre, statut, texte in constats:
        with st.container(border=True):
            a, b = st.columns([0.28, 1])
            a.markdown(f"{STATUT_ICONE[statut]} **{titre}**")
            a.caption(statut)
            b.write(texte)

    st.subheader("Contrôle par variable")
    g1, g2 = st.columns([1.1, 1])
    with g1:
        vue_q = qualite[["Variable", "Manquantes", "Négatives", "Nulles (0 %)", "Aberrantes (IQR)", "Statut"]]
        table(vue_q, hide_index=True)
    with g2:
        with st.container(border=True):
            chart(viz.quality_bars(qualite), 360)

    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            chart(viz.sum_histogram(df), 380)
            st.caption(f"Somme des 8 acides : de {fr(somme.min())} % à {fr(somme.max())} %. "
                       "Les écarts à 100 % proviennent des arrondis de mesure.")
    with g2:
        with st.container(border=True):
            masque = iqr_outliers(df, k)
            var = st.selectbox("Examiner les valeurs aberrantes de", FEATURES, index=6, format_func=feature_label)
            chart(viz.outliers_strip(df, var, masque[var]), 330)

    with st.expander(f"Échantillons présentant au moins une valeur aberrante ({int(masque.any(axis=1).sum())})"):
        lignes = df[masque.any(axis=1)].copy()
        lignes.insert(3, "Variables concernées",
                      masque[masque.any(axis=1)].apply(lambda r: ", ".join(feature_label(f).replace("Acide ", "")
                                                                          for f in FEATURES if r[f]), axis=1))
        table(lignes, 300, hide_index=True)

    export_qualite = qualite.copy()
    st.download_button("Exporter le rapport de qualité (CSV)", to_csv_bytes(export_qualite), "olivetrace_qualite.csv",
                       "text/csv", icon=":material/download:", type="primary")

# ============================================================================= STATISTIQUES
with onglet_stats:
    cible = st.radio("Comparer les échantillons selon", ["region", "area"], horizontal=True,
                     format_func=lambda c: "la région (3 groupes)" if c == "region" else "la zone de production (9 groupes)")
    tests = get_group_tests(cible)
    kw = tests[tests.Test == "Kruskal-Wallis"]
    n_sig = int((kw["p-value"] < 0.05).sum())
    meilleur = kw.sort_values("η²", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Variables significatives (Kruskal-Wallis)", f"{n_sig} / {len(FEATURES)}", help="Seuil de 5 %")
    c2.metric("Variable la plus discriminante", meilleur["Variable"].replace("Acide ", "").capitalize(),
              f"η² = {fr(meilleur['η²'], 2)}", delta_color="off")
    normalite = get_normality_tests(cible)
    c3.metric("Groupes non normaux (Shapiro-Wilk)",
              f"{int((normalite['p-value'] < 0.05).sum())} / {len(normalite)}", help="Seuil de 5 %")

    st.subheader("Tests de comparaison des groupes")
    st.caption("ANOVA : compare les moyennes (suppose des distributions normales). Kruskal-Wallis : compare les "
               "distributions sans hypothèse de normalité. η² : part des variations expliquée par l'origine "
               "(effet fort au-delà de 0,14).")
    choix_test = st.radio("Test", ["Kruskal-Wallis", "ANOVA à un facteur", "Les deux"], horizontal=True)
    vue_tests = tests if choix_test == "Les deux" else tests[tests.Test == choix_test]
    table(vue_tests[["Test", "Variable", "Statistique", "p-value (texte)", "η²", "Interprétation", "Conclusion"]]
          .rename(columns={"p-value (texte)": "p-value"}).style.format({"η²": "{:.3f}"}), hide_index=True)

    g1, g2 = st.columns([1.2, 1])
    with g1:
        with st.container(border=True):
            chart(viz.effect_size_bars(get_effect_sizes()), 450)
    with g2:
        with st.container(border=True):
            var = st.selectbox("Détail d'une variable", FEATURES, index=7, format_func=feature_label, key="stat_var")
            chart(viz.boxplot(df, var, "Région" if cible == "region" else "Zone"), 380)
        ligne = kw[kw.code == var].iloc[0]
        st.info(f"**{ligne['Variable']}** — {ligne['Interprétation']} "
                f"(Kruskal-Wallis : {ligne['Statistique']}, p-value {ligne['p-value (texte)']}).",
                icon=":material/insights:")

    st.subheader("Tests de normalité")
    st.caption("Test de Shapiro-Wilk dans chaque groupe. Une p-value inférieure à 0,05 indique une distribution "
               "non normale : le test de Kruskal-Wallis est alors plus fiable que l'ANOVA.")
    pivot = normalite.pivot(index="Variable", columns="Groupe", values="p-value")
    table(pivot.style.format(lambda p: "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ","))
          .map(lambda p: "background-color: #F3DCD5" if p < 0.05 else "background-color: #E3EAD3"))
    with st.expander("Détail des tests de normalité"):
        table(normalite[["Test", "Variable", "Groupe", "Statistique", "p-value (texte)", "Interprétation", "Conclusion"]]
              .rename(columns={"p-value (texte)": "p-value"}), 320, hide_index=True)

    st.subheader("Corrélations entre variables")
    methode = st.radio("Coefficient", ["pearson", "spearman"], horizontal=True, key="corr_test",
                       format_func=lambda m: "Pearson" if m == "pearson" else "Spearman")
    correlations = get_correlation_tests(methode)
    table(correlations[["Test", "Variable", "Statistique", "p-value (texte)", "Interprétation", "Conclusion"]]
          .rename(columns={"p-value (texte)": "p-value"}), 360, hide_index=True)

    export = pd.concat([tests.drop(columns=["code"]), normalite, correlations.drop(columns=["r"])], ignore_index=True)
    st.download_button("Exporter tous les résultats statistiques (CSV)",
                       to_csv_bytes(export.drop(columns=["p-value (texte)"])), "olivetrace_tests_statistiques.csv",
                       "text/csv", icon=":material/download:", type="primary")
