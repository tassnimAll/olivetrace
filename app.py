"""OliveTrace — plateforme d'identification de l'origine des huiles d'olive.

Lancement :  python -m streamlit run app.py
"""
import streamlit as st

from utils.config import APP_NAME, FAVICON_PATH, LOGO_PATH
from utils.ui import get_artifacts, get_data, get_log, inject_css

st.set_page_config(page_title=f"{APP_NAME} · Origine des huiles d'olive", page_icon=str(FAVICON_PATH),
                   layout="wide", initial_sidebar_state="expanded")
inject_css()
st.logo(str(LOGO_PATH), icon_image=str(FAVICON_PATH), size="large")

pages = {
    "Pilotage": [
        st.Page("pages/1_Dashboard.py", title="Vue d'ensemble", icon=":material/space_dashboard:", default=True),
    ],
    "Explorer": [
        st.Page("pages/2_Data_Exploration.py", title="Données & exploration", icon=":material/database:"),
        st.Page("pages/3_Data_Analysis.py", title="Analyses", icon=":material/monitoring:"),
        st.Page("pages/4_Multivariate_Analysis.py", title="Analyse multivariée", icon=":material/scatter_plot:"),
        st.Page("pages/9_Natural_Profiles.py", title="Profils naturels", icon=":material/hub:"),
        st.Page("pages/8_Origin_Atlas.py", title="Référentiel des origines", icon=":material/menu_book:"),
    ],
    "Identifier": [
        st.Page("pages/5_Origin_Identification.py", title="Identification intelligente", icon=":material/biotech:"),
        st.Page("pages/7_Compliance_Check.py", title="Contrôle de conformité", icon=":material/fact_check:"),
    ],
    "Restituer": [
        st.Page("pages/6_Reports.py", title="Rapports", icon=":material/description:"),
    ],
}
navigation = st.navigation(pages)

with st.sidebar:
    artefacts = get_artifacts()
    carte = artefacts["carte"]
    st.divider()
    st.caption("MODÈLE ACTIF")
    st.markdown(f"**{carte['modele_retenu']}**")
    st.caption(f"Entraîné le {carte['date_entrainement']} · F1 zones "
               f"{carte['metriques']['zone']['f1_macro']:.3f}".replace(".", ","))
    st.caption("RÉFÉRENTIEL")
    st.markdown(f"**{len(get_data())}** échantillons · **{len(get_log())}** analyses réalisées")

navigation.run()
