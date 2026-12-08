# OliveTrace — Documentation technique

Ce document rassemble les éléments méthodologiques volontairement absents de l'interface.

## 1. Données

- **Source :** Forina, M., Armanino, C., Lanteri, S. & Tiscornia, E. (1983). *Classification of olive oils
  from their fatty acid composition*. Food Research and Data Analysis, pp. 189–214. Université de Gênes.
- **Contenu :** 572 huiles d'olive italiennes ; `region` (3 classes), `area` (9 zones imbriquées dans les
  régions) ; 8 acides gras exprimés en % de la fraction lipidique.
- **Qualité :** aucune valeur manquante, négative ou dupliquée ; somme des 8 acides entre 98,1 et 101,0 %.
  56 valeurs nulles (linolénique, arachidique), presque toutes en Ligurie occidentale : quantités sous le seuil
  de détection, conservées car caractéristiques de la zone. Les valeurs « aberrantes » au sens de l'IQR
  correspondent à des profils typiques de zones et sont conservées.

## 2. Méthodologie (CRISP-DM)

1. **Compréhension métier :** détecter les fraudes sur l'origine en identifiant la région et la zone de
   production à partir d'une analyse chimique.
2. **Compréhension des données :** statistiques descriptives, contrôle qualité, tests de Shapiro-Wilk
   (distributions non normales), ANOVA et Kruskal-Wallis (7 acides sur 8 liés à la région, eicosénoïque
   η² ≈ 0,80 ; acide stéarique non lié à la région mais lié aux zones), PCA (2 composantes ≈ 69 % de la variance).
3. **Préparation :** standardisation (StandardScaler) intégrée dans un pipeline scikit-learn, recalculée
   uniquement sur les données d'apprentissage à chaque découpage (pas de fuite de données). La PCA n'est pas
   utilisée pour la modélisation car elle dégrade la séparation des zones. Une transformation log-ratio centrée
   (adaptée aux pourcentages) a été testée puis écartée (résultats inférieurs).
4. **Modélisation :** 13 algorithmes comparés dans le notebook du projet ; les réglages des meilleurs ont été
   choisis par validation croisée imbriquée. L'application compare les 5 meilleurs candidats à chaque
   entraînement (`utils/preprocessing.py`).
5. **Évaluation :** voir section 3.
6. **Déploiement :** cette application.

## 3. Modèle déployé

Toutes les valeurs ci-dessous sont produites par `utils/training.py` et enregistrées dans
`models/model_card.json` (l'interface lit ce fichier ; aucune performance n'est saisie à la main).

| Modèle candidat | F1 macro — zone (CV 5 × 3) |
|---|---|
| Analyse discriminante quadratique (QDA, reg_param = 0,01) | 0,957 ± 0,017 |
| SVM à noyau RBF (C = 10, γ = 0,05) | 0,949 ± 0,021 |
| Extra Trees (300 arbres) | 0,944 ± 0,020 |
| Régression logistique (C = 10) | 0,934 ± 0,025 |
| Random Forest (300 arbres) | 0,932 ± 0,030 |

**Critère de sélection :** F1 macro le plus élevé sur les 9 zones → **QDA**. Le même algorithme est utilisé
pour la région.

**Évaluation détaillée** (prédictions hors échantillon, validation croisée stratifiée à 10 plis) :

| Niveau | Exactitude | Exactitude équilibrée | F1 macro | Kappa | Erreurs | IC 95 % F1 (bootstrap OOB, 200 tirages) |
|---|---|---|---|---|---|---|
| Région | 100 % | 100 % | 1,000 | 1,000 | 0 / 572 | [0,994 ; 1,000] |
| Zone | 97,2 % | 96,0 % | 0,964 | 0,966 | 16 / 572 | [0,902 ; 0,973] |

Les erreurs ne concernent que des zones voisines d'une même région (Sicile, Calabre, Pouilles ; Ligurie
orientale / occidentale). Remarque : le notebook du projet obtient F1 = 0,955 sur les zones avec un autre
découpage aléatoire ; l'écart reste dans l'intervalle de confiance.

## 4. Prédiction

- Les colonnes importées sont normalisées (noms anglais ou français, séparateur `,` ou `;`, décimales `.` ou `,`).
- Lignes rejetées : valeur manquante, non numérique, négative ou supérieure à 100 %.
- Le pipeline sauvegardé applique exactement la standardisation de l'entraînement.
- **Niveau de confiance** = plus petite des deux probabilités maximales (région, zone) :
  élevée ≥ 90 %, moyenne ≥ 60 %, faible sinon.
- **Alertes :** teneur hors de la plage du référentiel (± 10 % de l'étendue), somme des acides à plus de
  2 points de 100 %, zone prédite incohérente avec la région prédite.
- La QDA produit des probabilités très tranchées : une confiance élevée signifie que l'échantillon ressemble
  nettement à une zone connue, pas qu'il est certainement authentique.

## 5. Analyses avancées (`utils/insights.py`)

- **Typicité.** Chaque zone est décrite par la moyenne et la covariance (régularisée à 5 %) des 8 acides
  standardisés. La distance de Mahalanobis d'un échantillon à la zone la plus proche est comparée à celle des
  572 huiles du référentiel : au-delà du 95e centile le profil est « inhabituel », au-delà du 99e il est
  « hors référentiel ». Un profil hors référentiel ramène la confiance à « Faible », un profil inhabituel à
  « Moyenne » au plus. Exemple : une huile au profil espagnol (oléique 77 %, linoléique 5,5 %, linolénique 0,65 %)
  est classée Calabre à 100 % par le modèle, mais signalée hors référentiel (indice 100 / 100).
- **Explication acide par acide.** Pour la zone prédite et la zone rivale, l'écart de chaque acide est mesuré en
  écarts-types de la zone ; score = (écart à la rivale² − écart à la prédite²) / 2. Lecture indicative : elle
  ignore les corrélations entre acides, que le modèle utilise.
- **Conformité.** Conforme si la zone déclarée a une probabilité ≥ 50 % et un profil typique ; À vérifier si elle
  est probable mais le profil inhabituel, ou si seule la région déclarée est confirmée (≥ 50 %) ; Non conforme si
  la région déclarée n'est pas confirmée ; Hors référentiel si le profil dépasse le 99e centile de typicité.
- **Simulateur.** Probabilités du modèle recalculées sur 60 valeurs d'un acide (plage observée ± 10 %), les autres
  teneurs restant fixes.

## 6. Reproductibilité

- Graine aléatoire unique : `RANDOM_STATE = 42` (`utils/config.py`).
- `python train_model.py` régénère les modèles et la fiche modèle de façon identique.
- La fiche modèle enregistre les versions de Python et de scikit-learn ; si la version installée diffère,
  l'application réentraîne automatiquement le modèle au démarrage plutôt que de charger un fichier incompatible.

## 7. Limites

- Référentiel limité à l'Italie (1983) : une huile d'une autre origine est rattachée à la zone connue la plus proche.
- Petites zones (25 à 36 échantillons) : performances plus fragiles (Sicile : F1 ≈ 0,80–0,85).
- La QDA nécessite au moins 9 échantillons par zone pour être réentraînée.
- L'historique des analyses est stocké localement (`data/predictions_log.csv`) : il n'y a pas de gestion
  multi-utilisateur ni d'authentification.


## Approche non supervisée (`utils/clustering.py`, page « Profils naturels »)

- Variables : les 8 acides gras standardisés ; l'origine n'est **pas** utilisée pour former les groupes.
- Méthodes : K-means (20 initialisations, graine 42) et classification hiérarchique de Ward, de 2 à 10 groupes.
- Indicateurs : score de silhouette (netteté) et indice de Rand ajusté (accord avec les régions et les zones).
- Résultats de référence : meilleure silhouette K-means pour 5 groupes (0,39) ; meilleur accord avec les zones pour Ward à 7 groupes (0,84) ; à 9 groupes l'accord retombe vers 0,6. Les deux zones de Sardaigne sont réunies, Calabre et Sicile se mélangent : le clustering confirme la structure géographique mais ne remplace pas le modèle supervisé.
