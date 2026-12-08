"""Profils naturels : regroupement des échantillons selon leur seule composition chimique."""
import numpy as np
import streamlit as st

from utils import clustering as cl
from utils import visualization as viz
from utils.config import fr
from utils.ui import chart, get_artifacts, get_data, get_pca_coordinates, page_header, table


@st.cache_data(show_spinner="Calcul des regroupements…")
def _scan():
    return cl.scan(get_data())


@st.cache_data(show_spinner=False)
def _groupes(methode, k):
    return cl.fit_groups(cl.standardize(get_data()), methode, k)


df = get_data()
artefacts = get_artifacts()
variance = np.array(artefacts["carte"]["variance_pca"])
coords = get_pca_coordinates(artefacts["carte"]["date_entrainement"])
scan = _scan()

page_header("Profils naturels",
            "Regroupement automatique des échantillons à partir de leur seule composition, sans utiliser leur "
            "origine, puis comparaison avec les origines réelles")

with st.container(border=True):
    c1, c2 = st.columns([1.2, 2])
    methode = c1.radio("Méthode de regroupement", list(cl.METHODES), format_func=cl.METHODES.get,
                       index=1, horizontal=True)
    k = c2.slider("Nombre de groupes", 2, 10, 7)

groupes = _groupes(methode, k)
ligne = scan[(scan["methode"] == methode) & (scan["k"] == k)].iloc[0]
meilleur = scan[scan["methode"] == methode].sort_values("accord_zone", ascending=False).iloc[0]
resume = cl.group_summary(df, groupes)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Netteté des groupes", fr(ligne["silhouette"], 2),
          help="Score de silhouette, de −1 à 1 : plus il est élevé, plus les groupes sont séparés.")
m2.metric("Accord avec les zones", fr(ligne["accord_zone"], 2),
          help="Indice de Rand ajusté : 1 = les groupes reproduisent exactement les 9 zones, 0 = aucun lien.")
m3.metric("Accord avec les régions", fr(ligne["accord_region"], 2))
m4.metric("Groupes presque purs", f"{int((resume['Part de la zone dominante'] >= 0.9).sum())} / {k}",
          help="Groupes dont au moins 90 % des échantillons viennent d'une même zone.")

onglets = st.tabs(["Carte des groupes", "Composition des groupes", "Signature chimique", "Choix du nombre de groupes"])

with onglets[0]:
    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            chart(viz.clusters_pca(coords, groupes, variance), 520)
    with g2:
        with st.container(border=True):
            chart(viz.pca_individuals(coords, df, 0, 1, "Zone", variance), 520)
    st.caption("À gauche, les groupes formés sans connaître l'origine ; à droite, les zones réelles, sur le même plan.")

with onglets[1]:
    g1, g2 = st.columns([1.5, 1])
    with g1:
        with st.container(border=True):
            chart(viz.clusters_composition(cl.composition(df, groupes)), 470)
    with g2:
        st.markdown("**Synthèse par groupe**")
        aff = resume.copy()
        aff["Part de la zone dominante"] = (aff["Part de la zone dominante"] * 100).map(lambda v: f"{fr(v, 0)} %")
        table(aff, hide_index=True)

with onglets[2]:
    with st.container(border=True):
        chart(viz.clusters_profiles(cl.group_profiles(df, groupes)), 440)
    st.caption("Rouge : teneur supérieure à la moyenne générale ; bleu : teneur inférieure.")

with onglets[3]:
    with st.container(border=True):
        chart(viz.clustering_scan(scan, methode), 430)
    st.info(f"Avec la méthode « {cl.METHODES[methode]} », l'accord avec les zones est maximal pour "
            f"**{int(meilleur['k'])} groupes** ({fr(meilleur['accord_zone'], 2)}). Les groupes retrouvent "
            "spontanément plusieurs origines (Ombrie, Pouilles du Sud, Sardaigne, Ligurie occidentale), mais réunissent "
            "les deux zones de Sardaigne et mélangent la Calabre et la Sicile : l'identification précise des 9 zones "
            "nécessite le modèle d'identification.",
            icon=":material/insights:")
