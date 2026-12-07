"""Rapports : performances du modèle, comparaison des régions, historique et exports."""
import pandas as pd
import streamlit as st

from utils import statistics as stx
from utils import visualization as viz
from utils.config import FEATURES, feature_label, fr, region_label, zone_label
from utils.data_loader import clear_log
from utils.export import global_report_pdf, sample_report_pdf, to_csv_bytes
from utils.prediction import predict
from utils.insights import enrich, typicity_sentence
from utils.ui import chart, get_artifacts, get_data, get_group_tests, get_log, get_profiles, page_header, table

df = get_data()
artefacts = get_artifacts()
carte = artefacts["carte"]
log = get_log()

page_header("Rapports", "Performances du modèle, comparaison des origines, historique et exports")
onglets = st.tabs(["Performances du modèle", "Comparaison des origines", "Historique des analyses",
                   "Exports et rapport PDF"])

# ============================================================================= PERFORMANCES
with onglets[0]:
    niveau = st.radio("Niveau d'identification", ["zone", "region"], horizontal=True,
                      format_func=lambda n: "Zone de production (9 classes)" if n == "zone" else "Région (3 classes)")
    m = carte["metriques"][niveau]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Exactitude", f"{fr(m['accuracy'] * 100, 1)} %", help="Part des échantillons correctement identifiés")
    c2.metric("Exactitude équilibrée", f"{fr(m['accuracy_equilibree'] * 100, 1)} %",
              help="Moyenne des taux de réussite de chaque classe")
    c3.metric("F1 macro", fr(m["f1_macro"], 3), help="Compromis précision / rappel, moyenné sur les classes")
    c4.metric("Kappa de Cohen", fr(m["kappa"], 3), help="Accord avec la réalité au-delà du hasard (1 = parfait)")
    c5.metric("Échantillons mal classés", f"{m['erreurs']} / {carte['echantillons']}")
    b = m["bootstrap"]
    st.caption(f"{carte['validation_detaillee']}. Intervalle de confiance à 95 % du F1 macro "
               f"({carte['validation_bootstrap'].split(',')[0].lower()}) : [{fr(b['ic95_bas'], 3)} ; {fr(b['ic95_haut'], 3)}].")

    g1, g2 = st.columns([1.15, 1])
    with g1:
        with st.container(border=True):
            chart(viz.confusion_heatmap(m["matrice_confusion"], m["classes"], niveau), 480)
    with g2:
        with st.container(border=True):
            chart(viz.per_class_scores(m["par_classe"], niveau), 480)

    par_classe = pd.DataFrame(m["par_classe"]).T
    par_classe.index = [zone_label(i) if niveau == "zone" else region_label(i) for i in par_classe.index]
    par_classe = par_classe.rename(columns={"precision": "Précision", "rappel": "Rappel", "f1": "F1", "effectif": "Échantillons"})
    table(par_classe.style.format({"Précision": "{:.3f}", "Rappel": "{:.3f}", "F1": "{:.3f}", "Échantillons": "{:.0f}"})
          .background_gradient(subset=["F1"], cmap="RdYlGn", vmin=0.6, vmax=1))

    st.subheader("Modèles évalués")
    g1, g2 = st.columns([1.2, 1])
    with g1:
        with st.container(border=True):
            chart(viz.models_comparison(carte["comparaison"], niveau), 360)
    with g2:
        st.markdown(f"**Modèle retenu : {carte['modele_retenu']}**")
        st.write(f"Critère de sélection : {carte['critere_selection'].lower()}.")
        st.write(f"Prétraitement : {carte['pretraitement'].lower()}.")
        st.write(f"Comparaison : {carte['validation_comparaison'].lower()}.")
        st.caption(f"Entraîné le {carte['date_entrainement']} sur {carte['echantillons']} échantillons "
                   f"(scikit-learn {carte['version_sklearn']}).")

# ============================================================================= COMPARAISON
with onglets[1]:
    niveau_c = st.radio("Comparer", ["region", "area"], horizontal=True, key="comp_niveau",
                        format_func=lambda n: "les régions" if n == "region" else "les zones de production")
    table(stx.region_comparison(df, niveau_c))
    st.caption("Moyenne ± écart-type (en %).")
    g1, g2 = st.columns([1, 1.2])
    with g1:
        with st.container(border=True):
            chart(viz.group_profiles_radar(df, niveau_c), 480)
    with g2:
        with st.container(border=True):
            var = st.selectbox("Acide gras", FEATURES, index=7, format_func=feature_label)
            chart(viz.boxplot(df, var, "Région" if niveau_c == "region" else "Zone"), 400)
    tests = get_group_tests(niveau_c)
    kw = tests[tests.Test == "Kruskal-Wallis"].sort_values("η²", ascending=False)
    st.markdown("**Acides gras qui distinguent le plus les origines**")
    table(kw[["Variable", "Statistique", "p-value (texte)", "η²", "Conclusion"]]
          .rename(columns={"p-value (texte)": "p-value"}).style.format({"η²": "{:.3f}"})
          .bar(subset=["η²"], color="#C9D1B0", vmin=0, vmax=1), hide_index=True)

# ============================================================================= HISTORIQUE
with onglets[2]:
    if log.empty:
        st.info("L'historique est vide : aucune identification n'a encore été réalisée.", icon=":material/history:")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Échantillons identifiés", len(log))
        c2.metric("Confiance élevée", f"{(log['niveau_confiance'] == 'Élevée').mean() * 100:.0f} %")
        c3.metric("Avec alerte", int(log["alertes"].fillna("").astype(str).str.len().gt(0).sum()))
        f1, f2 = st.columns(2)
        sources = f1.multiselect("Source", sorted(log["source"].dropna().unique()),
                                 default=sorted(log["source"].dropna().unique()))
        niveaux = f2.multiselect("Niveau de confiance", ["Élevée", "Moyenne", "Faible"],
                                 default=["Élevée", "Moyenne", "Faible"], key="hist_niv")
        vue = log[log["source"].isin(sources) & log["niveau_confiance"].isin(niveaux)].iloc[::-1]
        affichage = pd.DataFrame({
            "Date": vue["date"], "Source": vue["source"], "Référence": vue["reference"],
            "Région prédite": vue["region_predite"].map(region_label), "Zone prédite": vue["zone_predite"].map(zone_label),
            "Confiance zone": vue["confiance_zone"].astype(float), "Niveau": vue["niveau_confiance"],
            "Typicité": vue["typicite"].fillna("").replace("", "—"),
            "Origine déclarée": vue["zone_declaree"].fillna("").map(lambda z: zone_label(z) if z else "—"),
            "Verdict": vue["verdict"].fillna("").replace("", "—"),
            "Alertes": vue["alertes"].fillna("").replace("", "—"),
        })
        table(affichage, 380, hide_index=True, column_config={
            "Confiance zone": st.column_config.ProgressColumn("Confiance zone", min_value=0.0, max_value=1.0, format="%.2f")})
        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                chart(viz.history_timeline(log), 320)
        with g2:
            with st.container(border=True):
                verdicts = log["verdict"].fillna("").astype(str)
                if verdicts.str.len().gt(0).any():
                    chart(viz.verdict_donut(verdicts[verdicts != ""]), 320)
                else:
                    chart(viz.batch_distribution(log), 320)
        e1, e2, _ = st.columns([1, 1, 2])
        e1.download_button("Exporter l'historique (CSV)", to_csv_bytes(affichage), "OliveTrace_historique.csv",
                           "text/csv", icon=":material/download:", type="primary", use_container_width=True)
        with e2.popover("Vider l'historique", use_container_width=True):
            st.write("Cette action supprime définitivement les analyses enregistrées.")
            if st.button("Confirmer la suppression", type="primary"):
                clear_log()
                st.rerun()

# ============================================================================= EXPORTS
with onglets[3]:
    st.markdown("**Rapports PDF**")
    r1, r2 = st.columns(2)
    with r1:
        with st.container(border=True):
            st.markdown("**Rapport de synthèse**")
            st.caption("Référentiel, performances du modèle, matrice de confusion, variables discriminantes et limites.")
            if st.button("Générer le rapport de synthèse", icon=":material/picture_as_pdf:", use_container_width=True):
                with st.spinner("Génération du rapport…"):
                    st.session_state["pdf_synthese"] = global_report_pdf(df, carte, get_group_tests("region"), len(log))
            if "pdf_synthese" in st.session_state:
                st.download_button("Télécharger le rapport de synthèse", st.session_state["pdf_synthese"],
                                   "OliveTrace_rapport_synthese.pdf", "application/pdf", type="primary",
                                   icon=":material/download:", use_container_width=True)
    with r2:
        with st.container(border=True):
            st.markdown("**Rapport d'un échantillon identifié**")
            if log.empty:
                st.caption("Disponible après une première identification.")
            else:
                choix = st.selectbox("Échantillon", range(len(log))[::-1],
                                     format_func=lambda i: f"{log.iloc[i]['date']} — {log.iloc[i]['reference']}")
                ligne = log.iloc[choix]
                entree = pd.DataFrame([{**ligne[FEATURES].astype(float).to_dict(), "reference": ligne["reference"]}])
                recalcul = enrich(predict(entree, artefacts), get_profiles()).iloc[0]
                phrase = typicity_sentence({"centile": recalcul["indice_typicite"], "typicite": recalcul["typicite"]})
                st.caption("Les probabilités sont recalculées avec le modèle actif.")
                st.download_button("Télécharger le rapport de l'échantillon", sample_report_pdf(recalcul, carte, {"typicite": phrase}),
                                   f"OliveTrace_rapport_{str(ligne['reference']).replace(' ', '_')}.pdf",
                                   "application/pdf", type="primary", icon=":material/download:", use_container_width=True)

    st.markdown("**Données et résultats (CSV)**")
    x1, x2, x3 = st.columns(3)
    ref = df.copy()
    ref["region"] = ref["region"].map(region_label)
    ref["area"] = ref["area"].map(zone_label)
    x1.download_button("Référentiel complet", to_csv_bytes(ref), "OliveTrace_referentiel.csv", "text/csv",
                       icon=":material/table_view:", use_container_width=True)
    perf = pd.DataFrame([{"Niveau": n, "Exactitude": carte["metriques"][n]["accuracy"],
                          "Exactitude équilibrée": carte["metriques"][n]["accuracy_equilibree"],
                          "F1 macro": carte["metriques"][n]["f1_macro"], "Kappa": carte["metriques"][n]["kappa"],
                          "Erreurs": carte["metriques"][n]["erreurs"]} for n in ["region", "zone"]])
    x2.download_button("Performances du modèle", to_csv_bytes(perf), "OliveTrace_performances.csv", "text/csv",
                       icon=":material/analytics:", use_container_width=True)
    comparaison = pd.DataFrame(carte["comparaison"])
    x3.download_button("Comparaison des modèles", to_csv_bytes(comparaison), "OliveTrace_comparaison_modeles.csv",
                       "text/csv", icon=":material/compare:", use_container_width=True)
