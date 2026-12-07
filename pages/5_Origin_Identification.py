"""Identification intelligente de l'origine : analyse individuelle (avec explication et simulateur) et par fichier."""
import pandas as pd
import streamlit as st

from utils import visualization as viz
from utils.config import FEATURES, feature_label, fr, region_label, zone_label
from utils.data_loader import append_log
from utils.data_validation import read_uploaded_csv, validate_batch, validate_sample
from utils.export import batch_report_pdf, sample_report_pdf, to_csv_bytes
from utils.insights import (enrich, explain, explanation_sentence, position_vs_zone, sensitivity, typicity_sentence)
from utils.prediction import pca_coordinates, predict, probabilities, results_for_display
from utils.ui import (chart, confidence_message, get_artifacts, get_data, get_pca_coordinates, get_profiles, page_header,
                      sample_form, show_messages, table)

df = get_data()
artefacts = get_artifacts()
carte = artefacts["carte"]
profils = get_profiles()
coords_ref = get_pca_coordinates(carte["date_entrainement"])

page_header("Identification intelligente",
            "Déterminez l'origine géographique probable d'un échantillon à partir de son profil en acides gras")
onglet_un, onglet_lot = st.tabs(["Analyse individuelle", "Analyse par fichier"])


def resultat_individuel(res):
    ligne = res.iloc[0]
    p_reg, p_zone = probabilities(ligne, "region"), probabilities(ligne, "zone")
    zone, rivale = p_zone.index[0], p_zone.index[1]
    expl = explain(ligne, zone, rivale, profils)
    phrase_typ = typicity_sentence({"centile": ligne["indice_typicite"], "typicite": ligne["typicite"]})
    phrase_expl = explanation_sentence(expl, zone, rivale)
    confiance = min(ligne["confiance_region"], ligne["confiance_zone"])

    st.subheader(f"Résultat — {ligne['reference']}")
    c1, c2, c3 = st.columns([1, 1, 1.15])
    with c1:
        with st.container(border=True):
            st.metric("Région d'origine prédite", region_label(ligne["region_predite"]),
                      f"probabilité {fr(ligne['confiance_region'] * 100, 1)} %", delta_color="off")
            st.metric("Zone de production prédite", zone_label(zone),
                      f"probabilité {fr(ligne['confiance_zone'] * 100, 1)} %", delta_color="off")
    with c2:
        with st.container(border=True):
            st.plotly_chart(viz.confidence_gauge(confiance, "Confiance globale"), use_container_width=True,
                            config=viz.CONFIG)
            st.metric("Typicité du profil", ligne["typicite"], f"indice {fr(ligne['indice_typicite'], 0)} / 100",
                      delta_color="off", help="Position de l'échantillon par rapport aux 572 huiles de référence : "
                                              "vigilance au-delà de 95, alerte au-delà de 99.")
    with c3:
        with st.container(border=True):
            st.markdown("**Interprétation**")
            confidence_message(ligne["niveau_confiance"], confiance)
            if ligne["alertes"]:
                for a in ligne["alertes"].split(" · "):
                    st.warning(a, icon=":material/warning:")
            st.caption(phrase_typ)
            st.caption(f"Deuxième zone la plus probable : {zone_label(rivale)} ({fr(p_zone.iloc[1] * 100, 1)} %).")

    o1, o2, o3, o4 = st.tabs(["Probabilités", "Pourquoi cette prédiction ?", "Simulateur", "Position dans le référentiel"])
    with o1:
        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                chart(viz.probability_bars(p_reg, "region"), 250)
                chart(viz.probability_bars(p_zone, "zone"), 400)
        with g2:
            with st.container(border=True):
                chart(viz.pca_individuals(coords_ref, df, 0, 1, "Région", carte["variance_pca"],
                                          nouveaux=pca_coordinates(res, artefacts)), 330)
            with st.container(border=True):
                fig = viz.group_profiles_radar(df[df["area"] == zone], "area", ligne[FEATURES].astype(float),
                                               "Échantillon analysé")
                chart(fig.update_layout(title=dict(text=f"Profil comparé à la zone {zone_label(zone)}")), 330)
    with o2:
        st.info(phrase_expl, icon=":material/lightbulb:")
        g1, g2 = st.columns([1.2, 1])
        with g1:
            with st.container(border=True):
                chart(viz.explanation_bars(expl, zone, rivale), 420)
        with g2:
            vue = expl.drop(columns=["acide", "score"])
            table(vue.style.format({c: "{:.2f}" for c in vue.columns if "(%)" in c}), hide_index=True)
            st.caption("Lecture acide par acide : pour chaque acide, l'écart à la moyenne de chaque zone est mesuré en "
                       "nombre d'écarts-types de cette zone. Une barre verte signifie que la teneur ressemble davantage à "
                       "la zone prédite. Cette lecture est indicative : le modèle combine aussi les acides entre eux.")
    with o3:
        st.caption("Faites varier la teneur d'un acide, les autres restant fixes, et observez comment évoluent les "
                   "probabilités du modèle. Utile pour comprendre quelle mesure fait basculer la décision.")
        s1, s2 = st.columns([1, 2])
        acide = s1.selectbox("Acide gras à faire varier", FEATURES, index=7, format_func=feature_label,
                             key="simu_acide")
        sens = sensitivity(ligne, acide, artefacts["zone"], df)
        bascule = sens.iloc[:, 1:].idxmax(axis=1)
        changements = sens.loc[bascule != bascule.shift(), "valeur"].iloc[1:]
        if len(changements):
            s2.info("La zone prédite change pour une teneur de " +
                    ", ".join(f"{fr(v)} %" for v in changements.values[:3]) + ".", icon=":material/swap_horiz:")
        else:
            s2.success(f"Sur toute la plage observée, la zone prédite reste {zone_label(bascule.iloc[0])} : "
                       "la décision ne dépend pas de cet acide seul.", icon=":material/check_circle:")
        with st.container(border=True):
            chart(viz.sensitivity_lines(sens, acide, float(ligne[acide])), 420)
    with o4:
        pos = position_vs_zone(ligne, df, zone)
        g1, g2 = st.columns([1.2, 1])
        with g1:
            with st.container(border=True):
                chart(viz.range_position(pos, zone), 420)
        with g2:
            with st.container(border=True):
                chart(viz.typicity_histogram(profils["reference"], [ligne["distance_typicite"]], ["Échantillon"]), 420)
        vue = pos[["Acide gras", "Échantillon", "5e centile", "Médiane", "95e centile", "Situation"]]
        table(vue.style.format({c: "{:.2f}" for c in ["Échantillon", "5e centile", "Médiane", "95e centile"]}),
              hide_index=True)

    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button("Télécharger le rapport PDF",
                       sample_report_pdf(ligne, carte, {"typicite": phrase_typ, "explication": phrase_expl}),
                       f"OliveTrace_rapport_{str(ligne['reference']).replace(' ', '_')}.pdf", "application/pdf",
                       icon=":material/picture_as_pdf:", type="primary", use_container_width=True)
    b2.download_button("Exporter le résultat (CSV)", to_csv_bytes(results_for_display(res)),
                       "OliveTrace_resultat.csv", "text/csv", icon=":material/download:", use_container_width=True)


# ============================================================================= ANALYSE INDIVIDUELLE
with onglet_un:
    reference, valeurs, envoye, _ = sample_form("ident", carte, "Identifier l'origine", ":material/biotech:")
    if envoye:
        controle = validate_sample(valeurs)
        if controle["erreurs"]:
            show_messages(controle)
        else:
            for m in controle["avertissements"]:
                st.warning(m, icon=":material/warning:")
            with st.spinner("Identification en cours…"):
                res = enrich(predict(pd.DataFrame([{**valeurs, "reference": reference}]), artefacts), profils)
                append_log(res, "Saisie manuelle")
            st.session_state["analyse_individuelle"] = res

    if "analyse_individuelle" in st.session_state:
        resultat_individuel(st.session_state["analyse_individuelle"])
        if st.button("Effacer le résultat", icon=":material/restart_alt:"):
            del st.session_state["analyse_individuelle"]
            st.rerun()

# ============================================================================= ANALYSE PAR FICHIER
with onglet_lot:
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("Importez un fichier CSV contenant une ligne par échantillon et les **8 colonnes d'acides gras** : "
                    + ", ".join(f"`{f}`" for f in FEATURES) + ". Une colonne `reference` est facultative. "
                    "Les séparateurs virgule et point-virgule sont acceptés.")
    with c2:
        modele = df.sample(10, random_state=7)[["echantillon"] + FEATURES].rename(columns={"echantillon": "reference"})
        st.download_button("Télécharger un fichier modèle", to_csv_bytes(modele), "OliveTrace_modele_import.csv",
                           "text/csv", icon=":material/description:", use_container_width=True)

    fichier = st.file_uploader("Fichier d'échantillons (CSV)", type=["csv"], accept_multiple_files=False, key="ident_file")
    if fichier is None:
        st.session_state.pop("lot", None)
        st.info("Aucun fichier importé.", icon=":material/upload_file:")
    else:
        identifiant = f"{fichier.name}-{fichier.size}"
        if st.session_state.get("lot", {}).get("id") != identifiant:
            st.session_state.pop("lot", None)
        try:
            brut = read_uploaded_csv(fichier)
        except Exception as e:
            st.error(f"Le fichier n'a pas pu être lu : {e}", icon=":material/error:")
            st.stop()
        validation = validate_batch(brut)

        st.subheader("Contrôle du fichier")
        show_messages(validation["rapport"])
        if validation["detail"] is not None:
            with st.expander("Détail du contrôle par colonne", expanded=bool(validation["rapport"]["avertissements"])):
                table(validation["detail"], hide_index=True)
            with st.expander("Aperçu des données importées"):
                apercu = validation["donnees"].copy()
                apercu.insert(1, "Ligne exploitable", validation["lignes_valides"])
                table(apercu.head(50), 260, hide_index=True)

        lancer = st.button("Lancer l'identification", type="primary", icon=":material/biotech:",
                           disabled=not validation["valide"])
        if lancer and validation["valide"]:
            donnees = validation["donnees"][validation["lignes_valides"]]
            with st.spinner(f"Identification de {len(donnees)} échantillon(s)…"):
                res = enrich(predict(donnees, artefacts), profils)
                append_log(res, f"Fichier {fichier.name}")
            st.session_state["lot"] = {"id": identifiant, "nom": fichier.name, "res": res}

        if "lot" in st.session_state:
            res = st.session_state["lot"]["res"]
            nom = st.session_state["lot"]["nom"]
            st.subheader("Résultats")
            niveaux = res["niveau_confiance"].value_counts()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Échantillons identifiés", len(res))
            k2.metric("Confiance élevée", int(niveaux.get("Élevée", 0)))
            k3.metric("Confiance moyenne ou faible", int(niveaux.get("Moyenne", 0) + niveaux.get("Faible", 0)))
            k4.metric("Profils hors référentiel", int((res["typicite"] == "Hors référentiel").sum()),
                      help="Échantillons trop éloignés des huiles connues : origine possible hors référentiel ou mélange")

            vue = results_for_display(res)
            vue.insert(6, "Typicité", res["typicite"].values)
            filtre = st.multiselect("Afficher les niveaux de confiance", ["Élevée", "Moyenne", "Faible"],
                                    default=["Élevée", "Moyenne", "Faible"])
            table(vue[vue["Niveau de confiance"].isin(filtre)], 380, hide_index=True, column_config={
                "Confiance région": st.column_config.ProgressColumn("Confiance région", min_value=0.0, max_value=1.0, format="%.2f"),
                "Confiance zone": st.column_config.ProgressColumn("Confiance zone", min_value=0.0, max_value=1.0, format="%.2f"),
            })
            g1, g2 = st.columns(2)
            with g1:
                with st.container(border=True):
                    chart(viz.batch_distribution(res), 380)
            with g2:
                with st.container(border=True):
                    chart(viz.pca_individuals(coords_ref, df, 0, 1, "Région", carte["variance_pca"],
                                              nouveaux=pca_coordinates(res, artefacts)), 380)
            e1, e2, _ = st.columns([1, 1, 2])
            e1.download_button("Exporter les prédictions (CSV)", to_csv_bytes(vue),
                               f"OliveTrace_predictions_{nom.rsplit('.', 1)[0]}.csv", "text/csv",
                               icon=":material/download:", type="primary", use_container_width=True)
            e2.download_button("Rapport PDF du lot", batch_report_pdf(res, nom, carte),
                               f"OliveTrace_rapport_{nom.rsplit('.', 1)[0]}.pdf", "application/pdf",
                               icon=":material/picture_as_pdf:", use_container_width=True)
