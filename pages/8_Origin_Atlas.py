"""Référentiel des origines : la fiche d'identité chimique de chaque zone de production."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import visualization as viz
from utils.config import FEATURES, ZONE_TO_REGION, ZONES, feature_label, fr, region_label, zone_label
from utils.export import to_csv_bytes
from utils.insights import zone_ranges
from utils.ui import chart, get_artifacts, get_data, get_profiles, page_header, table, zone_option_label

df = get_data()
carte = get_artifacts()["carte"]
profils = get_profiles()

page_header("Référentiel des origines",
            "La fiche d'identité chimique de chaque zone de production, telle que la connaît le modèle")

zone = st.selectbox("Zone de production", ZONES, format_func=zone_option_label, index=3, key="atlas_zone")
d_zone = df[df["area"] == zone]
metr = carte["metriques"]["zone"]
par_classe = metr["par_classe"][zone]
i = metr["classes"].index(zone)
ligne_conf = np.array(metr["matrice_confusion"][i])

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Région", region_label(ZONE_TO_REGION[zone]))
c2.metric("Échantillons de référence", len(d_zone), f"{fr(len(d_zone) / len(df) * 100, 1)} % du référentiel",
          delta_color="off")
c3.metric("Reconnaissance par le modèle (rappel)", f"{fr(par_classe['rappel'] * 100, 1)} %",
          help="Part des huiles de cette zone correctement identifiées en validation croisée")
c4.metric("Fiabilité de la prédiction (précision)", f"{fr(par_classe['precision'] * 100, 1)} %",
          help="Quand le modèle prédit cette zone, part des cas où c'est exact (validation croisée)")
c5.metric("F1", fr(par_classe["f1"], 3))

g1, g2 = st.columns([1, 1.1])
with g1:
    with st.container(border=True):
        chart(viz.zone_map_highlight(df, zone), 440)
with g2:
    with st.container(border=True):
        chart(viz.zone_vs_global(df, zone), 440)

st.subheader("Plages de référence")
r = zone_ranges(df, zone).drop(columns=["acide"])
table(r.style.format({c: "{:.2f}" for c in r.columns[1:]}), hide_index=True)
st.caption("90 % des huiles de la zone ont une teneur comprise entre le 5e et le 95e centile. "
           "Une valeur hors de cette plage n'exclut pas la zone, mais elle est peu fréquente.")

g1, g2 = st.columns(2)
with g1:
    with st.container(border=True):
        centres = pd.DataFrame({z: p["mean"] for z, p in profils["zones"].items()}).T
        dist = np.sqrt(((centres - centres.loc[zone]) ** 2).sum(axis=1))
        chart(viz.nearest_zones(dist, zone), 400)
        proche = dist.drop(zone).idxmin()
        st.caption(f"La zone chimiquement la plus proche est {zone_label(proche)} : c'est avec elle que le risque de "
                   "confusion est le plus élevé.")
with g2:
    with st.container(border=True):
        st.markdown("**Confusions du modèle (validation croisée)**")
        conf = pd.DataFrame({"Zone prédite": [zone_label(c) for c in metr["classes"]], "Huiles": ligne_conf})
        conf = conf[conf["Huiles"] > 0].sort_values("Huiles", ascending=False)
        conf["Part"] = conf["Huiles"] / ligne_conf.sum()
        table(conf, hide_index=True, column_config={
            "Part": st.column_config.ProgressColumn("Part", min_value=0.0, max_value=1.0, format="%.2f")})
        erreurs = int(ligne_conf.sum() - ligne_conf[i])
        st.caption(f"Sur {int(ligne_conf.sum())} huiles de {zone_label(zone)}, {erreurs} ont été attribuées à une autre "
                   "zone par le modèle." if erreurs else
                   f"Les {int(ligne_conf.sum())} huiles de {zone_label(zone)} ont toutes été correctement identifiées.")

with st.container(border=True):
    region = ZONE_TO_REGION[zone]
    voisines = df[df["region"] == region]
    chart(viz.group_profiles_radar(voisines, "area").update_layout(
        title=dict(text=f"Comparaison avec les autres zones de la région {region_label(region)}")), 460)

fiche = zone_ranges(df, zone).drop(columns=["acide"])
fiche.insert(0, "Zone", zone_label(zone))
st.download_button(f"Exporter la fiche {zone_label(zone)} (CSV)", to_csv_bytes(fiche),
                   f"OliveTrace_fiche_{zone}.csv", "text/csv", icon=":material/download:", type="primary")
