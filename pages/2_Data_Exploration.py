"""Données & exploration : consultation, filtres, statistiques descriptives et visualisations."""
import pandas as pd
import streamlit as st

from utils import statistics as stx
from utils import visualization as viz
from utils.config import FEATURES, REGIONS, ZONES, ZONE_TO_REGION, feature_label, region_label, zone_label
from utils.export import to_csv_bytes
from utils.ui import chart, get_data, page_header, table

df = get_data()
page_header("Données & exploration", "Consultez, filtrez et comparez les échantillons du référentiel")

# ----------------------------------------------------------------------------- filtres
with st.container(border=True):
    f1, f2, f3 = st.columns([1, 1.6, 1])
    regions = f1.multiselect("Région", REGIONS, default=REGIONS, format_func=region_label)
    zones_dispo = [z for z in ZONES if ZONE_TO_REGION[z] in regions]
    zones = f2.multiselect("Zone de production", zones_dispo, default=zones_dispo, format_func=zone_label)
    recherche = f3.text_input("Rechercher un échantillon", placeholder="ex. E-042")
    with st.expander("Filtrer sur une teneur en acide gras"):
        g1, g2 = st.columns([1, 2])
        var_filtre = g1.selectbox("Acide gras", FEATURES, format_func=feature_label)
        lo, hi = float(df[var_filtre].min()), float(df[var_filtre].max())
        plage = g2.slider("Plage de valeurs (%)", lo, hi, (lo, hi), step=0.01)

vue = df[df["region"].isin(regions) & df["area"].isin(zones) & df[var_filtre].between(*plage)]
if recherche.strip():
    vue = vue[vue["echantillon"].str.contains(recherche.strip(), case=False, regex=False)]

if vue.empty:
    st.warning("Aucun échantillon ne correspond aux filtres sélectionnés.", icon=":material/filter_alt_off:")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Échantillons sélectionnés", f"{len(vue)}", f"{len(vue) / len(df):.0%} du référentiel".replace(".", ","),
          delta_color="off")
c2.metric("Régions", vue["region"].nunique())
c3.metric("Zones", vue["area"].nunique())
c4.metric("Acide oléique moyen", f"{vue['oleic'].mean():.2f} %".replace(".", ","))

onglets = st.tabs(["Tableau des échantillons", "Statistiques descriptives", "Distributions", "Corrélations",
                   "Comparaison des régions"])

# ----------------------------------------------------------------------------- tableau
with onglets[0]:
    affichage = vue.copy()
    affichage["region"] = affichage["region"].map(region_label)
    affichage["area"] = affichage["area"].map(zone_label)
    affichage = affichage.rename(columns={"echantillon": "Échantillon", "region": "Région", "area": "Zone",
                                          **{f: feature_label(f).replace("Acide ", "").capitalize() for f in FEATURES}})
    table(affichage, 430, hide_index=True,
          column_config={c: st.column_config.NumberColumn(c, format="%.2f %%") for c in affichage.columns[3:]})
    st.download_button("Exporter la sélection (CSV)", to_csv_bytes(affichage), "olivetrace_echantillons.csv",
                       "text/csv", icon=":material/download:", type="primary")

# ----------------------------------------------------------------------------- statistiques
with onglets[1]:
    desc = stx.descriptive(vue)
    table(desc.style.format("{:.2f}").background_gradient(subset=["Coef. de variation (%)"], cmap="YlOrBr"))
    st.caption("Coefficient de variation = écart-type / moyenne : il mesure la variabilité relative de chaque acide. "
               "Asymétrie : 0 = distribution symétrique, valeur positive = étirée vers les valeurs hautes.")
    niveau = st.radio("Moyennes par", ["region", "area"], horizontal=True,
                      format_func=lambda x: "Région" if x == "region" else "Zone de production")
    moy = vue.groupby(niveau)[FEATURES].mean()
    moy.index = [region_label(i) if niveau == "region" else zone_label(i) for i in moy.index]
    moy.columns = [feature_label(f).replace("Acide ", "").capitalize() for f in FEATURES]
    table(moy.style.format("{:.2f}").background_gradient(axis=0, cmap="Greens"))
    st.download_button("Exporter les statistiques (CSV)", to_csv_bytes(desc.reset_index(names="Variable")),
                       "olivetrace_statistiques.csv", "text/csv", icon=":material/download:")

# ----------------------------------------------------------------------------- distributions
with onglets[2]:
    c1, c2, c3 = st.columns([1.2, 1, 1])
    var = c1.selectbox("Caractéristique", FEATURES, index=7, format_func=feature_label, key="dist_var")
    groupe = c2.radio("Comparer par", ["Région", "Zone"], horizontal=True, key="dist_grp")
    points = c3.toggle("Afficher tous les points", value=False)
    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            chart(viz.histogram(vue, var, groupe), 450)
    with g2:
        with st.container(border=True):
            chart(viz.boxplot(vue, var, groupe, points), 450)
    st.markdown("**Relation entre deux caractéristiques**")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 0.8])
    vx = c1.selectbox("Axe horizontal", FEATURES, index=4, format_func=feature_label)
    vy = c2.selectbox("Axe vertical", FEATURES, index=7, format_func=feature_label)
    vz = c3.selectbox("Troisième axe (vue 3D)", [None] + FEATURES, format_func=lambda f: "—" if f is None else feature_label(f))
    groupe2 = c4.radio("Couleur", ["Région", "Zone"], key="sc_grp")
    with st.container(border=True):
        if vz:
            chart(viz.scatter3d(vue, vx, vy, vz, groupe2), 600)
        else:
            chart(viz.scatter(vue, vx, vy, groupe2), 520)

# ----------------------------------------------------------------------------- corrélations
with onglets[3]:
    methode = st.radio("Coefficient", ["pearson", "spearman"], horizontal=True,
                       format_func=lambda m: "Pearson (linéaire)" if m == "pearson" else "Spearman (rangs)")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        with st.container(border=True):
            chart(viz.correlation_heatmap(vue, methode), 540)
    with c2:
        c = vue[FEATURES].corr(method=methode)
        paires = [(feature_label(a), feature_label(b), c.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]]
        top = pd.DataFrame(paires, columns=["Variable 1", "Variable 2", "Corrélation"])
        top = top.reindex(top["Corrélation"].abs().sort_values(ascending=False).index).head(8)
        st.markdown("**Liaisons les plus fortes**")
        table(top.style.format({"Corrélation": "{:+.2f}"}).background_gradient(subset=["Corrélation"], cmap="RdBu_r",
                                                                              vmin=-1, vmax=1), hide_index=True)
        st.caption("Les teneurs étant des pourcentages d'un même total, l'augmentation d'un acide majoritaire "
                   "(oléique) s'accompagne mécaniquement d'une baisse des autres.")

# ----------------------------------------------------------------------------- comparaison des régions
with onglets[4]:
    c1, c2 = st.columns([1, 1.25])
    with c1:
        with st.container(border=True):
            chart(viz.group_profiles_radar(vue, "region"), 470)
    with c2:
        with st.container(border=True):
            chart(viz.region_profiles(vue, FEATURES), 470)
    table(stx.region_comparison(vue, "region"))
    st.caption("Moyenne ± écart-type de chaque acide gras (en %).")
    with st.container(border=True):
        chart(viz.parallel_coordinates(vue), 480)
