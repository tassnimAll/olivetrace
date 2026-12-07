"""Analyse multivariée : Analyse en Composantes Principales (PCA)."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import visualization as viz
from utils.config import FEATURES, feature_label, fr
from utils.ui import chart, get_artifacts, get_data, get_pca_coordinates, page_header, table

df = get_data()
artefacts = get_artifacts()
pca = artefacts["pca"]
variance = np.array(artefacts["carte"]["variance_pca"])
coords = get_pca_coordinates(artefacts["carte"]["date_entrainement"])

page_header("Analyse multivariée", "Visualiser les différences entre origines à partir des 8 acides gras simultanément")

cumul = np.cumsum(variance)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Variance — 1re composante", f"{fr(variance[0] * 100, 1)} %")
c2.metric("Variance — plan principal (CP1 + CP2)", f"{fr(cumul[1] * 100, 1)} %")
c3.metric("Composantes pour 90 % de variance", int(np.argmax(cumul >= 0.9) + 1))
c4.metric("Variables analysées", len(FEATURES), help="Teneurs standardisées (moyenne 0, écart-type 1)")

with st.container(border=True):
    r1, r2, r3, r4 = st.columns([1, 1, 1.4, 1])
    cx = r1.selectbox("Axe horizontal", range(8), index=0, format_func=lambda i: f"CP{i + 1}")
    cy = r2.selectbox("Axe vertical", range(8), index=1, format_func=lambda i: f"CP{i + 1}")
    groupe = r3.radio("Colorer par", ["Région", "Zone"], horizontal=True)
    ellipses = r4.toggle("Ellipses de groupe", value=True)
if cx == cy:
    st.warning("Choisissez deux composantes différentes.", icon=":material/warning:")
    st.stop()

onglets = st.tabs(["Projection des échantillons", "Cercle des corrélations", "Biplot", "Vue 3D", "Comparaison des groupes"])

with onglets[0]:
    g1, g2 = st.columns([1.6, 1])
    with g1:
        with st.container(border=True):
            chart(viz.pca_individuals(coords, df, cx, cy, groupe, variance, ellipses=ellipses), 560)
    with g2:
        with st.container(border=True):
            chart(viz.scree(variance), 360)
        st.caption("Chaque point est un échantillon. Deux échantillons proches ont une composition chimique proche. "
                   "Les ellipses contiennent environ 95 % des échantillons de chaque groupe.")

with onglets[1]:
    g1, g2 = st.columns([1.1, 1])
    with g1:
        with st.container(border=True):
            chart(viz.correlation_circle(pca, df[FEATURES].values, cx, cy, variance), 560)
    with g2:
        with st.container(border=True):
            chart(viz.loadings_heatmap(pca, 4), 380)
        st.caption("Une flèche proche du cercle indique un acide bien représenté sur le plan. Deux flèches dans la "
                   "même direction indiquent des acides corrélés ; des flèches opposées, des acides qui varient en sens "
                   "inverse.")

with onglets[2]:
    with st.container(border=True):
        chart(viz.biplot(coords, df, pca, cx, cy, variance, groupe), 620)
    st.caption("Les échantillons situés dans la direction d'une flèche sont riches en cet acide gras.")

with onglets[3]:
    with st.container(border=True):
        chart(viz.pca_3d(coords, df, groupe), 640)

with onglets[4]:
    comp = st.selectbox("Composante", range(8), format_func=lambda i: f"CP{i + 1} ({fr(variance[i] * 100, 1)} %)",
                        key="comp_groupes")
    g1, g2 = st.columns([1.5, 1])
    with g1:
        with st.container(border=True):
            chart(viz.pca_group_boxes(coords, df, comp, groupe), 460)
    with g2:
        scores = pd.DataFrame(coords[:, :4], columns=["CP1", "CP2", "CP3", "CP4"])
        scores[groupe] = viz.with_labels(df)[groupe].values
        centres = scores.groupby(groupe)[["CP1", "CP2", "CP3", "CP4"]].mean()
        st.markdown("**Position moyenne de chaque groupe**")
        table(centres.style.format("{:+.2f}").background_gradient(cmap="RdBu_r", vmin=-4, vmax=4))
