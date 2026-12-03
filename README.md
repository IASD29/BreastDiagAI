# BreastDiagAI

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%E2%89%A51.2-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![Données](https://img.shields.io/badge/Donn%C3%A9es-500%20000%20%C3%97%2040-informational)
![Modèle](https://img.shields.io/badge/Mod%C3%A8le-R%C3%A9gression%20logistique-brightgreen)
![Octobre Rose](https://img.shields.io/badge/Octobre-Rose-E91E63)

**Aide au diagnostic du cancer du sein (bénin / malin) par Data Mining et Machine Learning.** Projet académique du **Groupe IASD29**.

> ⚠️ **Avertissement :** outil d'aide à la décision à but pédagogique. Il ne remplace en aucun cas un avis médical. Les prédictions viennent d'un modèle entraîné (régression logistique). Sur un jeu de données externe (Wisconsin), son Recall tombe à 0,76.

---

## Sommaire

- [Notre histoire](#notre-histoire)
- [Résultats clés](#résultats-clés)
- [Pipeline](#pipeline)
- [Structure des dossiers](#structure-des-dossiers)
- [Exécution en une ligne](#exécution-en-une-ligne-python-311--313)
- [Variables d'environnement](#variables-denvironnement)
- [API](#api-fastapi)
- [Tests](#tests)
- [Qualité du code](#qualité-du-code-ruff-black-pre-commit)
- [Documentation](#documentation)
- [Contributions](#contributions)

---

## Notre histoire

Le projet est né d'une expérience personnelle : la découverte d'une anomalie mammaire chez la mère d'un membre de l'équipe, puis un parcours médical long et angoissant (mammographie, échographie, biopsie). BreastDiagAI ne cherche pas à remplacer le médecin. Le but est d'estimer si une tumeur présente des caractéristiques bénignes ou malignes, et d'**expliquer pourquoi**.

## Résultats clés

Les résultats proviennent de `cleaning_report.log`, `pre/preprocessing.log` et du notebook `02_statistical_eda_validation.ipynb`.

| Étape | Résultat |
|---|---|
| Données | 500 000 observations × 40 variables + cible `diagnosis` ; 65 % bénin / 35 % malin |
| Qualité | 0 valeur manquante, 0 doublon ; outliers conservés (max. 1,78 % sur `area_worst`) |
| EDA | 5 variables géométriques discriminantes : `area_worst`, `area_mean`, `radius_mean`, `radius_worst`, `perimeter_mean` |
| Tests statistiques | Shapiro-Wilk, Mann-Whitney U, ANOVA/Kruskal-Wallis, Chi-deux : mêmes 5 variables ; `area_worst` : V de Cramér = 0,858 |
| Prétraitement | Split stratifié 80/20 (400 000 / 100 000), `SimpleImputer(median)` + `RobustScaler`, fit sur TRAIN uniquement |
| Benchmark (Recall / ROC-AUC) | Régression logistique retenue (`results/models/best_model.joblib`) : Recall 0,9998, ROC-AUC 0,999999 sur le test (7 FN, 77 FP) |
| Explicabilité SHAP | Top 10 des variables dans `results/explainability/` ; 5 raisons SHAP affichées pour chaque prédiction |
| Validation externe | Wisconsin (569 patients) : Recall 0,76, ROC-AUC 0,97 (décalage de distribution) |

## Pipeline

```
CSV brut ──► clean_data.py ──► breast_cancer_cleaned.csv ──► exploratory_analysis.py ─┐
                                                                                       ├─► preprocessing.py ──► X/y train/test + preprocessor.joblib ──► train_model.py ──► best_model.joblib
             notebooks/01 (audit) · notebooks/02 + statistical_tests.py (EDA + 4 tests) ┘
                                                                                                    app/backend (FastAPI) ◄──► app/frontend (React)
```

## Structure des dossiers

```
BreastDiagAI/
├── app/
│   ├── backend/                 API FastAPI + SQLite
│   │   ├── main.py              Point d'entrée (CORS, routes, fichiers statiques)
│   │   ├── config.py · database.py
│   │   ├── models/              Modèle SQLAlchemy « predictions »
│   │   ├── schemas/             Schémas Pydantic (entrée / sortie)
│   │   ├── routers/             predictions.py, analytics.py
│   │   ├── services/            prediction_service.py (modèle best_model.joblib + SHAP)
│   │   └── static/eda_plots/    Graphiques EDA servis au frontend
│   ├── frontend/                React + Vite + Tailwind (5 pages)
│   └── *.bat                    Lanceurs Windows (backend, frontend, les deux)
├── data/
│   ├── raw/README.md            Téléchargement du dataset Kaggle
│   └── processed/README.md      Régénération des données traitées
├── docs/                        Toute la documentation (index : docs/README.md)
│   ├── Rapport_Projet.pdf       Rapport scientifique (21 pages)
│   └── build_report.py          Script de génération du rapport (lit les figures de results/eda/)
├── notebooks/
│   ├── 01_data_cleaning_audit.ipynb          Nettoyage, types, audit
│   └── 02_statistical_eda_validation.ipynb   EDA approfondie + 4 tests
├── results/
│   ├── cleaning/                cleaning_report.log, RAPPORT_NETTOYAGE.md
│   └── eda/                     12 figures, stats_by_group.csv, rapport EDA
├── src/
│   ├── clean_data.py            Nettoyage & audit
│   ├── exploratory_analysis.py  Statistiques par groupe (stats_by_group.csv)
│   ├── statistical_tests.py     Shapiro, Mann-Whitney, ANOVA/Kruskal, Chi-deux
│   └── preprocessing.py         Split, imputation, RobustScaler, export
├── requirements.txt          Dépendances d'exécution (versions fixées)
├── requirements-dev.txt      Dépendances de développement (tests, qualité, notebooks)
└── README.md
```

> Les CSV (`breast_cancer_40_features_1M.csv`, `breast_cancer_cleaned.csv`, `X_*.csv`, `y_*.csv`) et les `.joblib` ne sont pas versionnés (taille > 100 Mo). Voir `data/raw/README.md`.

## Exécution en une ligne (Python 3.11 / 3.13)

Chaque commande se lance depuis la racine du dépôt. Remplacez `3.11` par `3.13` selon la version installée. Sous Windows, utilisez `py -3.11` au lieu de `python3.11`.

| Action | Commande (une ligne) |
|---|---|
| Installer l'environnement | `python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt` (ou `requirements.txt` pour l'exécution seule) |
| Nettoyer les données | `python src/clean_data.py --input data/raw/breast_cancer_40_features_1M.csv` |
| Analyse exploratoire | `python src/exploratory_analysis.py --input breast_cancer_cleaned.csv` |
| Prétraitement | `python src/preprocessing.py --input breast_cancer_cleaned.csv` |
| Notebook d'audit | `pip install jupyter && jupyter nbconvert --to notebook --execute notebooks/01_data_cleaning_audit.ipynb` |
| Régénérer le rapport PDF | `pip install reportlab && cd docs && python build_report.py` |
| API FastAPI | `cd app/backend && uvicorn main:app --reload` → http://localhost:8000/docs |
| Frontend React | `cd app/frontend && npm install && npm run dev` → http://localhost:5173 |
| Application complète (Windows) | `app\start_app.bat` |
| Application complète (Linux / Mac) | `./app/start_app.sh` (ou `./app/run_backend.sh` et `./app/run_frontend.sh` séparément) |
| Optimisation du modèle (tâches 4 à 8) | `python src/hyperparameter_tuning.py`, puis `learning_curves.py`, `calibration.py`, `threshold_analysis.py`, `ablation_study.py` (tous dans `src/`, sorties dans `results/<dossier>/`, journal dans `run.log`) |
| Fichiers utilisés par l'API | `python src/export_api_assets.py` → `results/models/shap_background.csv`, `tests/data/patients_test.json` |
| Notebook 05 | `jupyter nbconvert --to notebook --execute --inplace notebooks/05_model_optimisation.ipynb` (avec `RELANCER = True` il relance les scripts, sinon il relit `results/`) |
| Interface Streamlit `streamlit run app/streamlit_app.py` | **Non disponible** : `app/streamlit_app.py` n'existe pas encore dans le projet |

Le notebook d'audit trouve le CSV brut automatiquement (dossier courant ou parents). Sinon, définissez `BREASTDIAG_ROOT=<dossier du CSV>`.

Les scripts d'optimisation reproduisent exactement le split de `src/train_model.py` (`test_size=0.20`, `stratify=y`, `random_state=42`). Ils acceptent `--data <csv>`, et `--n-jobs` règle le parallélisme (3 ou 4 avec 8 Go de RAM). Les modèles calibrés `results/models/calibrated_*.joblib` (86 Mo chacun) ne sont pas versionnés : `src/calibration.py` les régénère.

## Variables d'environnement

Aucune n'est obligatoire : les valeurs par défaut marchent depuis le dépôt.

| Variable | Rôle | Valeur par défaut |
|---|---|---|
| `BREASTDIAG_REPO` | Racine du dépôt | la racine du dépôt |
| `BREASTDIAG_DATA` | CSV nettoyé `breast_cancer_cleaned.csv` (non versionné, voir `data/processed/README.md`) | `data/processed/breast_cancer_cleaned.csv` |
| `MODEL_PATH` | Modèle servi par l'API (voir `results/models/README.md`) | `results/models/best_model.joblib` |
| `THRESHOLD_PATH` | Seuil de décision de l'API | `results/threshold/recommended_threshold.json` (sinon 0,5) |
| `TOP_FEATURES_PATH` | Phrases cliniques SHAP | `results/explainability/top_features.csv` |
| `SHAP_BACKGROUND_PATH` | Fond SHAP (150 lignes du TRAIN) | `results/models/shap_background.csv` |
| `DATABASE_URL` | Base SQLite de l'historique | `sqlite:///app/backend/breastdiagai.db` |
| `VITE_API_URL` | Adresse de l'API pour le frontend | `http://127.0.0.1:8000` |

L'API n'a pas besoin du CSV : elle n'utilise que les fichiers de `results/` ci-dessus.

## API FastAPI

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | Statut, modèle chargé, version, seuil |
| GET | `/api/features` | Les 40 variables : médiane du TRAIN, rang SHAP (utilisé par le formulaire) |
| POST | `/api/predict` | Calcule une prédiction et l'enregistre dans l'historique |
| POST | `/api/explain?top_k=5` | Prédiction + variables SHAP les plus influentes |
| GET | `/api/predictions` | Historique des prédictions |
| GET | `/api/predictions/{id}` | Détail d'une prédiction |
| DELETE | `/api/predictions/{id}` | Supprime une prédiction |
| GET | `/api/analytics/stats` | Statistiques globales |
| GET | `/health` | État de l'API |

`area_worst` est obligatoire (erreur 422 sinon) : le modèle en dépend presque entièrement, et sa médiane correspond à un profil bénin. Les 39 autres variables sont facultatives : une variable absente est complétée par la médiane du TRAIN et listée dans `variables_completees` (avertissement au-delà de 10).

Le frontend (page « Diagnostic IA ») affiche les 10 variables du top SHAP, les 30 autres dans « Variables avancées », et les 5 raisons SHAP du résultat. Le bouton « Télécharger le rapport PDF » crée le rapport dans le navigateur, sans rien envoyer au serveur.

Détails et exemples `curl` : [`docs/API.md`](docs/API.md). Documentation interactive : http://127.0.0.1:8000/docs.

## Tests

```bash
python -m pytest -q
```

À lancer depuis la racine du dépôt, après `pip install -r requirements-dev.txt`. `pytest.ini` règle `testpaths=tests` et `pythonpath=app/backend`. Les tests utilisent une base SQLite temporaire et 6 patients réels du jeu de test (`tests/data/patients_test.json`).

La couverture des tests (`app/backend` et `src`) s'affiche à la fin de chaque `pytest` (réglages : `pytest.ini` et `.coveragerc`, qui exclut les tests et les notebooks). Objectif : 80 % ou plus. Mesure au 3 décembre 2026 : **80 % au total** (114 tests Python), 93 % pour l'API (`app/backend`). Les parties les moins testées sont `src/explainability.py`, `src/top_features.py` et la fonction `main()` de `src/preprocessing.py`. Les tests qui ont besoin du CSV nettoyé sont ignorés s'il est absent : définir `BREASTDIAG_DATA=<chemin du CSV>` pour les lancer.

Tests du frontend (Vitest, sans backend : l'API est simulée) :

```bash
cd app/frontend && npm install && npm test
```

## Qualité du code (ruff, black, pre-commit)

Le style du code Python est réglé dans `pyproject.toml` (ruff : règles E, F, I, B ; black ; lignes de 110 caractères).

```bash
ruff check --fix src app/backend tests && black src app/backend tests
```

Pour lancer ces vérifications automatiquement avant chaque commit, installez pre-commit une seule fois dans votre copie du dépôt :

```bash
pre-commit install
```

Ensuite, chaque `git commit` lance ruff, black, la suppression des espaces en fin de ligne, l'ajout d'une ligne vide en fin de fichier et le refus des fichiers de plus de 5 Mo (configuration : `.pre-commit-config.yaml`). Si un outil corrige un fichier, le commit s'arrête : relisez la correction, faites `git add`, puis relancez `git commit`. Pour tout vérifier à la main : `pre-commit run --all-files`.

## Documentation

- 📄 [`docs/Rapport_Projet.pdf`](docs/Rapport_Projet.pdf) : rapport scientifique complet (contexte médical, pipeline, 10 figures EDA, 4 tests, benchmark, SHAP, architecture).
- 🧹 [`results/cleaning/RAPPORT_NETTOYAGE.md`](results/cleaning/RAPPORT_NETTOYAGE.md) : rapport de nettoyage.
- 📊 [`results/eda/RAPPORT_EDA.md`](results/eda/RAPPORT_EDA.md) : rapport EDA (figures dans [`results/eda/`](results/eda/)).
- 🔍 [`docs/explicabilite.md`](docs/explicabilite.md) : explicabilité du modèle (SHAP), résumé.
- 📝 [`docs/rapport_explicabilite.md`](docs/rapport_explicabilite.md) : rapport complet d'explicabilité.
- 🖥️ [`docs/DOCUMENTATION_INTERFACE.md`](docs/DOCUMENTATION_INTERFACE.md) : guide de l'interface.
- ⚙️ [`docs/rapport_optimisation.md`](docs/rapport_optimisation.md) : optimisation, calibration, seuil, ablation et mise en service du modèle.
- 🔌 [`docs/API.md`](docs/API.md) : référence de l'API.
- 📚 [`docs/README.md`](docs/README.md) : index de toute la documentation.

## Contributions

Ce tableau est établi à partir de l'historique Git du dépôt et de la section « Équipe » du README précédent.

| Membre | Contributions | Fichiers principaux |
|---|---|---|
| **IASD29** | Création et structure du dépôt, nettoyage des données, rapport de nettoyage, intégration du backend et du frontend, `.gitignore`, README | `src/clean_data.py`, `results/cleaning/`, `app/backend/`, `app/frontend/` |
| **IASD08** | Analyse exploratoire des 40 variables, rapport EDA, module de tests statistiques, notebook 02, 12 figures EDA | `src/exploratory_analysis.py`, `src/statistical_tests.py`, `notebooks/02_*.ipynb`, `results/eda/` |
| **IASD19** | Prétraitement des données et pipeline scikit-learn (split, RobustScaler, ColumnTransformer) | `src/preprocessing.py`, `requirements.txt` |
| **IASD24** | Backend et documentation de l'application, mises à jour du README | `app/backend/`, `docs/DOCUMENTATION_INTERFACE.md` |
| **RSD19** | Optimisation du modèle (réglage, courbes d'apprentissage, calibration, seuil, ablation), branchement du vrai modèle dans l'API, formulaire 40 variables + raisons SHAP, rapport PDF, tests de l'API | `src/hyperparameter_tuning.py`, `src/calibration.py`, `src/threshold_analysis.py`, `tests/`, `notebooks/05_*.ipynb` |

---

<sub>Projet académique — Groupe IASD29 · Dataset : [Kaggle — Breast Cancer Dataset](https://www.kaggle.com/datasets/sharmajicoder/breast-cancer-dataset)</sub>
