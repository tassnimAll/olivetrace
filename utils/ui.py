"""Éléments d'interface communs et accès mis en cache aux données et aux modèles."""
import pandas as pd
import streamlit as st

from datetime import datetime

from utils import statistics as stx
from utils.config import CSS_PATH, FEATURES, REGION_LABELS, ZONE_TO_REGION, ZONES, feature_label, fr, zone_label
from utils.insights import build_profiles
from utils.data_loader import load_dataset, load_log
from utils.prediction import ModelesIndisponibles, artifacts_status, load_artifacts
from utils.training import train_and_save
from utils.visualization import CONFIG


# ----------------------------------------------------------------------------- style et mise en page
def inject_css():
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_header(titre: str, sous_titre: str = ""):
    st.title(titre)
    if sous_titre:
        st.caption(sous_titre)


def chart(fig, hauteur=None, key=None):
    if hauteur:
        fig.update_layout(height=hauteur)
    st.plotly_chart(fig, use_container_width=True, config=CONFIG, key=key)


def table(df, hauteur=None, **kwargs):
    if hauteur:
        st.dataframe(df, use_container_width=True, height=hauteur, **kwargs)
    else:
        st.dataframe(df, use_container_width=True, **kwargs)


def show_messages(rapport: dict):
    for m in rapport.get("erreurs", []):
        st.error(m, icon=":material/error:")
    for m in rapport.get("avertissements", []):
        st.warning(m, icon=":material/warning:")
    for m in rapport.get("infos", []):
        st.info(m, icon=":material/info:")


def confidence_message(niveau: str, valeur: float):
    texte = f"Confiance {niveau.lower()} ({valeur * 100:.1f} %)".replace(".", ",")
    if niveau == "Élevée":
        st.success(texte, icon=":material/verified:")
    elif niveau == "Moyenne":
        st.warning(texte + " : résultat à confirmer.", icon=":material/help:")
    else:
        st.error(texte + " : origine incertaine, une analyse complémentaire est recommandée.", icon=":material/report:")


# ----------------------------------------------------------------------------- données
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_dataset()


def get_log() -> pd.DataFrame:
    return load_log()


@st.cache_data(show_spinner=False)
def get_group_tests(cible: str) -> pd.DataFrame:
    return stx.group_tests(get_data(), cible)


@st.cache_data(show_spinner=False)
def get_normality_tests(cible: str) -> pd.DataFrame:
    return stx.normality_tests(get_data(), cible)


@st.cache_data(show_spinner=False)
def get_correlation_tests(methode: str) -> pd.DataFrame:
    return stx.correlation_tests(get_data(), methode)


@st.cache_data(show_spinner=False)
def get_effect_sizes() -> pd.DataFrame:
    return stx.effect_sizes(get_data())


# ----------------------------------------------------------------------------- modèles
@st.cache_resource(show_spinner=False)
def _load_artifacts_cached():
    return load_artifacts()


def get_artifacts() -> dict:
    """Charge le modèle sauvegardé ; le réentraîne automatiquement s'il est absent ou incompatible."""
    ok, raison = artifacts_status()
    if not ok:
        with st.status("Préparation du modèle d'identification…", expanded=True) as statut:
            st.write(f"{raison} Le modèle est entraîné à partir des données de référence (environ 30 secondes).")
            barre = st.progress(0.0)
            train_and_save(progress=lambda texte, valeur: barre.progress(min(float(valeur), 1.0), text=texte))
            statut.update(label="Modèle prêt", state="complete", expanded=False)
        _load_artifacts_cached.clear()
    try:
        return _load_artifacts_cached()
    except ModelesIndisponibles as e:
        st.error(f"Le modèle d'identification n'a pas pu être chargé. {e}", icon=":material/error:")
        st.stop()


@st.cache_data(show_spinner=False)
def get_pca_coordinates(_artefacts_date: str):
    """Coordonnées PCA des échantillons de référence (la clé de cache est la date d'entraînement)."""
    a = get_artifacts()
    return a["pca"].transform(get_data()[FEATURES].values)


@st.cache_resource(show_spinner=False)
def get_profiles():
    """Profils chimiques des 9 zones (moyenne, forme du nuage) et distribution de typicité du référentiel."""
    return build_profiles(get_data())


# ----------------------------------------------------------------------------- formulaires partagés
def zone_option_label(z: str) -> str:
    return f"{zone_label(z)} · {REGION_LABELS[ZONE_TO_REGION[z]]}"


def sample_form(prefixe: str, carte: dict, titre_bouton: str, icone: str, avant_champs=None):
    """Formulaire de saisie des 8 teneurs. Retourne (référence, valeurs, envoyé, extra)."""
    df = get_data()
    with st.container(border=True):
        p1, p2 = st.columns([1, 1.4])
        mode = p1.radio("Valeurs initiales", ["Profil moyen du référentiel", "Échantillon du référentiel"],
                        key=f"{prefixe}_mode",
                        help="Permet de pré-remplir le formulaire avant de saisir vos propres mesures.")
        if mode == "Échantillon du référentiel":
            choix = p2.selectbox("Échantillon", df["echantillon"], key=f"{prefixe}_choix",
                                 format_func=lambda e: f"{e} — {zone_label(df.loc[df.echantillon == e, 'area'].iloc[0])}")
            base, cle = df.loc[df.echantillon == choix, FEATURES].iloc[0], choix
        else:
            base, cle = df[FEATURES].mean(), "moyen"
            p2.caption("Le formulaire est pré-rempli avec la composition moyenne des 572 échantillons. "
                       "Remplacez ces valeurs par les mesures de votre échantillon.")
    with st.form(f"{prefixe}_form"):
        extra = avant_champs() if avant_champs else None
        reference = st.text_input("Référence de l'échantillon", value=f"Échantillon du {datetime.now():%d/%m/%Y}",
                                  max_chars=60, key=f"{prefixe}_ref")
        st.markdown("**Teneurs en acides gras (% de la fraction lipidique)**")
        cols = st.columns(4)
        valeurs = {}
        for i, f in enumerate(FEATURES):
            pl = carte["plages"][f]
            valeurs[f] = cols[i % 4].number_input(
                feature_label(f), min_value=0.0, max_value=100.0, value=round(float(base[f]), 2), step=0.01,
                format="%.2f", key=f"{prefixe}_{f}_{cle}",
                help=f"Plage observée dans le référentiel : {fr(pl['min'])} – {fr(pl['max'])} %")
        envoye = st.form_submit_button(titre_bouton, type="primary", icon=icone, use_container_width=True)
    return reference.strip() or "Échantillon sans référence", valeurs, envoye, extra
