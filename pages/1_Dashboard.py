"""Vue d'ensemble : indicateurs clés, provenance des échantillons et dernières analyses."""
import pandas as pd
import streamlit as st

from utils import visualization as viz
from utils.config import FEATURES, LOGO_DARK_PATH, fr, region_label, zone_label
from utils.ui import chart, get_artifacts, get_data, get_log, page_header, table

df = get_data()
artefacts = get_artifacts()
carte = artefacts["carte"]
log = get_log()

with st.container(border=True):
    h1, h2 = st.columns([1, 2.2], vertical_alignment="center")
    h1.image(str(LOGO_DARK_PATH), use_container_width=True)
    with h2:
        st.markdown("### Identifier, contrôler et documenter l'origine des huiles d'olive")
        st.caption("Plateforme d'aide à la décision pour les laboratoires d'analyse et les organismes de contrôle : "
                   "à partir de 8 acides gras, OliveTrace identifie la région et la zone de production, vérifie "
                   "l'origine déclarée et signale les profils inhabituels.")
        a1, a2, a3 = st.columns(3)
        a1.page_link("pages/5_Origin_Identification.py", label="Identifier un échantillon", icon=":material/biotech:")
        a2.page_link("pages/7_Compliance_Check.py", label="Contrôler une origine", icon=":material/fact_check:")
        a3.page_link("pages/8_Origin_Atlas.py", label="Référentiel des origines", icon=":material/menu_book:")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Échantillons de référence", f"{len(df)}")
c2.metric("Régions · zones", f"{df['region'].nunique()} · {df['area'].nunique()}",
          help="Italie du Sud, Sardaigne, Italie du Nord ; 9 zones de production")
c3.metric("Caractéristiques chimiques", f"{len(FEATURES)}", help="Teneurs en 8 acides gras (en %)")
c4.metric("Échantillons identifiés", f"{len(log)}",
          help="Nombre d'échantillons analysés avec OliveTrace (historique local)")
nb_controles = int(log["verdict"].fillna("").astype(str).str.len().gt(0).sum()) if "verdict" in log else 0
c5.metric("Contrôles de conformité", f"{nb_controles}")

st.write("")
col_carte, col_compo = st.columns([1.35, 1])
with col_carte:
    with st.container(border=True):
        chart(viz.zones_map(df), 470)
with col_compo:
    with st.container(border=True):
        chart(viz.mean_composition(df), 470)

col_a, col_b = st.columns([1.35, 1])
with col_a:
    with st.container(border=True):
        chart(viz.region_profiles(df), 420)
with col_b:
    with st.container(border=True):
        chart(viz.samples_by_zone(df), 420)

st.subheader("Performance du modèle d'identification")
mr, mz = carte["metriques"]["region"], carte["metriques"]["zone"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Exactitude — région", f"{fr(mr['accuracy'] * 100, 1)} %", help=carte["validation_detaillee"])
c2.metric("Exactitude — zone", f"{fr(mz['accuracy'] * 100, 1)} %", help=carte["validation_detaillee"])
c3.metric("F1 macro — zone", fr(mz["f1_macro"], 3),
          help="Moyenne des scores F1 des 9 zones : chaque zone compte autant, quelle que soit sa taille.")
c4.metric("Modèle", carte["modele_retenu"].split("(")[-1].replace(")", "") if "(" in carte["modele_retenu"]
          else carte["modele_retenu"], help=carte["modele_retenu"])
st.caption(f"Performances mesurées sur des échantillons non vus pendant l'apprentissage "
           f"({carte['validation_detaillee'].lower()}). Détail dans la page Rapports.")

st.subheader("Dernières analyses")
if log.empty:
    st.info("Aucun échantillon n'a encore été analysé. Utilisez le module Identification intelligente pour "
            "identifier l'origine d'un échantillon ou d'un lot.", icon=":material/info:")
    st.page_link("pages/5_Origin_Identification.py", label="Lancer une identification", icon=":material/biotech:")
else:
    recents = log.tail(10).iloc[::-1]
    vue = pd.DataFrame({
        "Date": recents["date"], "Source": recents["source"], "Référence": recents["reference"],
        "Région prédite": recents["region_predite"].map(region_label),
        "Zone prédite": recents["zone_predite"].map(zone_label),
        "Confiance zone": recents["confiance_zone"].astype(float), "Niveau": recents["niveau_confiance"],
        "Verdict": recents["verdict"].fillna("").replace("", "—"),
    })
    table(vue, column_config={"Confiance zone": st.column_config.ProgressColumn(
        "Confiance zone", min_value=0.0, max_value=1.0, format="%.2f")}, hide_index=True)
