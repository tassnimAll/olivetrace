# OliveTrace — Intelligent Olive Oil Analytics

Plateforme d'aide à la décision qui identifie l'origine géographique d'une huile d'olive
(région et zone de production) à partir de sa composition en 8 acides gras.

## Lancement

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

L'application s'ouvre dans le navigateur à l'adresse http://localhost:8501.

Au premier lancement, si la version de scikit-learn installée diffère de celle utilisée pour
entraîner le modèle fourni, l'application réentraîne automatiquement le modèle (environ 30 secondes).
Le réentraînement peut aussi être lancé manuellement : `python train_model.py`.

## Modules

Le menu est organisé en quatre rubriques.

| Rubrique | Page | Fonctionnalités |
|---|---|---|
| Pilotage | Vue d'ensemble | Bandeau d'accueil et raccourcis, indicateurs clés, carte de provenance, composition moyenne, comparaison des régions, performance du modèle, dernières analyses |
| Explorer | Données & exploration | Tableau filtrable, export CSV, statistiques descriptives, histogrammes, boxplots, nuages 2D/3D, corrélations, comparaison des régions, coordonnées parallèles |
| Explorer | Analyses | Qualité des données et tests statistiques (Shapiro-Wilk, ANOVA, Kruskal-Wallis, η², corrélations) |
| Explorer | Analyse multivariée | PCA : variance, projection avec ellipses, cercle des corrélations, biplot, vue 3D, comparaison des groupes |
| Explorer | Profils naturels | Regroupement automatique des échantillons sans leur origine (K-means, hiérarchique de Ward), netteté (silhouette), accord avec les zones et régions (indice de Rand ajusté), signature chimique des groupes |
| Explorer | Référentiel des origines | Fiche de chaque zone : signature chimique, plages de référence, zones les plus proches, confusions du modèle, export |
| Identifier | Identification intelligente | Échantillon ou fichier : probabilités, confiance, **typicité** (détection des profils hors référentiel), **explication acide par acide**, **simulateur**, rapport PDF |
| Identifier | Contrôle de conformité | Vérification de l'**origine déclarée** (échantillon ou lot) : verdict Conforme / À vérifier / Non conforme / Hors référentiel, justification, rapport PDF |
| Restituer | Rapports | Performances du modèle, comparaison des origines, historique (avec verdicts), rapports PDF et exports |

## Structure du projet

```
OliveTrace/
├── app.py                      Point d'entrée : configuration, navigation, barre latérale
├── train_model.py              Réentraînement manuel des modèles
├── requirements.txt
├── .streamlit/config.toml      Thème (couleurs, police)
├── assets/                     Logos (make_logo.py les régénère)
├── data/
│   ├── dataset.csv             Référentiel : 572 huiles, 3 régions, 9 zones, 8 acides gras
│   └── predictions_log.csv     Historique des identifications (créé automatiquement)
├── models/
│   ├── trained_model.pkl       Pipelines entraînés (standardisation + classifieur) pour la région et la zone
│   ├── preprocessing_pipeline.pkl  Étape de standardisation ajustée
│   ├── pca_model.pkl           Pipeline standardisation + PCA
│   └── model_card.json         Fiche modèle : performances mesurées, comparaison, paramètres, versions
├── pages/                      Les 8 pages de l'application
├── utils/
│   ├── config.py               Chemins, libellés français, couleurs, seuils
│   ├── data_loader.py          Lecture du dataset et de l'historique
│   ├── data_validation.py      Contrôles de qualité, de saisie et de fichiers importés
│   ├── preprocessing.py        Pipeline de prétraitement et modèles candidats
│   ├── training.py             Comparaison, évaluation et sauvegarde des modèles
│   ├── statistics.py           Tests statistiques et interprétations
│   ├── visualization.py        Graphiques Plotly
│   ├── prediction.py           Chargement des modèles et prédiction
│   ├── insights.py             Typicité, explication, conformité, simulateur
│   ├── clustering.py           Regroupement non supervisé (K-means, Ward) et comparaison aux origines
│   ├── export.py               Exports CSV et rapports PDF
│   └── ui.py                   Éléments d'interface et cache
├── styles/custom.css
└── docs/DOCUMENTATION_TECHNIQUE.md
```

## Format du fichier d'import

Fichier CSV (séparateur virgule ou point-virgule, décimales point ou virgule) contenant les colonnes
`palmitic, palmitoleic, stearic, oleic, linoleic, linolenic, arachidic, eicosenoic` (les noms français
« palmitique », « acide oléique »… sont aussi reconnus) et, de façon facultative, une colonne `reference`.
Un fichier modèle est téléchargeable dans la page Identification intelligente.
