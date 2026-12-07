"""Paramètres centraux de l'application OliveTrace (chemins, libellés, couleurs)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset.csv"
LOG_PATH = ROOT / "data" / "predictions_log.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "trained_model.pkl"
PREPROCESSING_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"
PCA_PATH = MODELS_DIR / "pca_model.pkl"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
CSS_PATH = ROOT / "styles" / "custom.css"
LOGO_PATH = ROOT / "assets" / "logo_light.png"
LOGO_DARK_PATH = ROOT / "assets" / "logo.png"
ICON_PATH = ROOT / "assets" / "logo_icon_light.png"
FAVICON_PATH = ROOT / "assets" / "logo_icon.png"

APP_NAME = "OliveTrace"
APP_TAGLINE = "Identification de l'origine des huiles d'olive"

# --- Variables du dataset
FEATURES = ["palmitic", "palmitoleic", "stearic", "oleic", "linoleic", "linolenic", "arachidic", "eicosenoic"]
FEATURE_LABELS = {
    "palmitic": "Acide palmitique", "palmitoleic": "Acide palmitoléique", "stearic": "Acide stéarique",
    "oleic": "Acide oléique", "linoleic": "Acide linoléique", "linolenic": "Acide linolénique",
    "arachidic": "Acide arachidique", "eicosenoic": "Acide eicosénoïque",
}
TARGET_REGION = "region"
TARGET_ZONE = "area"
TARGET_LABELS = {"region": "Région", "area": "Zone de production"}

REGIONS = ["Southern Italy", "Sardinia", "Northern Italy"]
REGION_LABELS = {"Southern Italy": "Italie du Sud", "Sardinia": "Sardaigne", "Northern Italy": "Italie du Nord"}
ZONES = ["North-Apulia", "Calabria", "South-Apulia", "Sicily", "Inland-Sardinia",
         "Coast-Sardinia", "Umbria", "East-Liguria", "West-Liguria"]
ZONE_LABELS = {
    "North-Apulia": "Pouilles du Nord", "Calabria": "Calabre", "South-Apulia": "Pouilles du Sud",
    "Sicily": "Sicile", "Inland-Sardinia": "Sardaigne intérieure", "Coast-Sardinia": "Sardaigne côtière",
    "Umbria": "Ombrie", "East-Liguria": "Ligurie orientale", "West-Liguria": "Ligurie occidentale",
}
ZONE_TO_REGION = {
    "North-Apulia": "Southern Italy", "Calabria": "Southern Italy", "South-Apulia": "Southern Italy",
    "Sicily": "Southern Italy", "Inland-Sardinia": "Sardinia", "Coast-Sardinia": "Sardinia",
    "Umbria": "Northern Italy", "East-Liguria": "Northern Italy", "West-Liguria": "Northern Italy",
}
# Positions indicatives des zones (centre géographique approximatif), pour la carte
ZONE_COORDS = {
    "North-Apulia": (41.46, 15.55), "Calabria": (38.90, 16.60), "South-Apulia": (40.35, 18.17),
    "Sicily": (37.60, 14.02), "Inland-Sardinia": (40.10, 9.05), "Coast-Sardinia": (39.25, 8.45),
    "Umbria": (43.05, 12.45), "East-Liguria": (44.10, 9.82), "West-Liguria": (43.89, 7.95),
}

# --- Identité visuelle
OLIVE = "#556B2F"
OLIVE_DARK = "#2F3A1E"
SAUGE = "#8A9A5B"
SAUGE_LIGHT = "#C9D1B0"
CREME = "#F7F4EC"
BLANC = "#FFFDF8"
OR = "#B8963E"
TEXTE = "#2B3220"
GRIS = "#7A7F6E"
ROUGE = "#A64B3C"

REGION_COLORS = {"Southern Italy": "#556B2F", "Sardinia": "#B8963E", "Northern Italy": "#5B7F95"}
ZONE_COLORS = {
    "North-Apulia": "#2F3A1E", "Calabria": "#556B2F", "South-Apulia": "#8A9A5B", "Sicily": "#B9C49A",
    "Inland-Sardinia": "#8C6D23", "Coast-Sardinia": "#D4B670",
    "Umbria": "#2F4E5F", "East-Liguria": "#5B7F95", "West-Liguria": "#9DB6C4",
}
SEQUENCE = ["#556B2F", "#B8963E", "#5B7F95", "#8A9A5B", "#A64B3C", "#7A6A8C", "#C9D1B0", "#2F3A1E"]

# --- Seuils métier
CONFIDENCE_HIGH = 0.90
CONFIDENCE_MEDIUM = 0.60
SUM_TOLERANCE = 2.0          # écart toléré (en points) entre la somme des 8 acides et 100 %
RANGE_MARGIN = 0.10          # marge autour de la plage observée avant de signaler une valeur atypique
RANDOM_STATE = 42


def region_label(code):
    return REGION_LABELS.get(code, code)


def zone_label(code):
    return ZONE_LABELS.get(code, code)


def feature_label(code):
    return FEATURE_LABELS.get(code, code)


def fr(x, d=2):
    """Nombre au format français (virgule décimale, espace pour les milliers)."""
    try:
        return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    except (TypeError, ValueError):
        return str(x)


def pct(x, d=1):
    return f"{fr(x * 100, d)} %"
