# RSD19 — Optimisation, calibration, seuil, ablation et API du modèle BreastDiagAI

Fonctionne à l'identique **dans le dépôt BreastDiagAI** (fichiers aux mêmes emplacements) ou comme
**livrable autonome** `RSD19/` à côté du dépôt cloné. Toutes les commandes se lancent depuis la racine
(du dépôt, ou du dossier `RSD19/`).

## 1. Arborescence

```
RSD19/
├── src/                         scripts des tâches 4 à 8 (+ common.py, export_api_assets.py)
├── app/backend/                 API FastAPI (copie du backend du dépôt, service de prédiction réel)
├── app/frontend/                frontend React (copie modifiée : formulaire 40 variables + raisons SHAP)
├── tests/                       test_api.py, conftest.py, data/patients_test.json
├── notebooks/05_model_optimisation.ipynb
├── results/                     tuning/, learning_curves/, calibration/, threshold/, ablation/, models/
├── docs/                        RSD19_rapport.md, API.md
├── pytest.ini
├── requirements_RSD19.txt
└── README_RSD19.md
```

## 2. Installation

```bash
python -m venv venv_iasd19 && source venv_iasd19/bin/activate
pip install -r requirements_RSD19.txt
```

## 3. Chemins (variables d'environnement, aucune valeur personnelle codée en dur)

| Variable | Rôle | Valeur par défaut |
|---|---|---|
| `BREASTDIAG_REPO` | dépôt BreastDiagAI | la racine elle-même dans le dépôt ; `../../../BreastDiagAI` pour le livrable autonome |
| `BREASTDIAG_DATA` | CSV nettoyé `breast_cancer_cleaned.csv` (non versionné, voir `data/processed/README.md`) | `data/processed/breast_cancer_cleaned.csv`, sinon `../../fdd/breast_cancer_cleaned.csv` |
| `MODEL_PATH` | modèle servi par l'API / modèle de référence | `$BREASTDIAG_REPO/results/models/best_model.joblib` |
| `THRESHOLD_PATH` | seuil de l'API | `results/threshold/recommended_threshold.json` (sinon 0,5) |
| `TOP_FEATURES_PATH` | phrases cliniques SHAP | `$BREASTDIAG_REPO/results/explainability/top_features.csv` |
| `SHAP_BACKGROUND_PATH` | fond SHAP (150 lignes du TRAIN) | `results/models/shap_background.csv` |
| `DATABASE_URL` | base SQLite de l'historique | `sqlite:///app/backend/breastdiagai.db` |

Chaque script accepte aussi `--data <csv>`.

## 4. Scripts (dans l'ordre)

Tous reproduisent exactement le split de `src/train_model.py` (float32, `test_size=0.20`,
`stratify=y`, `random_state=42`) ; imputer, RobustScaler et SMOTE sont dans le pipeline imblearn,
donc ajustés uniquement sur les données d'entraînement de chaque fit.

| Tâche | Commande | Sorties |
|---|---|---|
| 4 | `python src/hyperparameter_tuning.py [--n-sub 80000] [--n-jobs 4]` | `results/tuning/`, `results/models/tuned_model.joblib` |
| 5 | `python src/learning_curves.py [--n-sub-vc 80000]` | `results/learning_curves/` |
| 6 | `python src/calibration.py` | `results/calibration/`, `results/models/calibrated_*.joblib` (86 Mo chacun, non versionnés : à régénérer) |
| 7 | `python src/threshold_analysis.py` | `results/threshold/` (dont `recommended_threshold.json` lu par l'API) |
| 8 | `python src/ablation_study.py` | `results/ablation/` |
| API | `python src/export_api_assets.py` | `results/models/shap_background.csv`, `tests/data/patients_test.json` |

`--n-jobs` règle le parallélisme (3-4 conseillé avec 8 Go de RAM). Le journal de chaque exécution
est dans `results/<dossier>/run.log`.

## 5. Notebook

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/05_model_optimisation.ipynb
```
Le notebook importe les scripts des tâches 4 à 8 ; avec `RELANCER = True` (première cellule de
code) il ré-exécute chaque script, sinon il relit leurs sorties dans `results/`.

## 6. API

```bash
cd app/backend
uvicorn main:app --host 127.0.0.1 --port 8000
# autre modèle : MODEL_PATH=<chemin>/best_model.joblib uvicorn main:app ...
```
(L'API n'a pas besoin du CSV : elle utilise `results/models/best_model.joblib`,
`results/threshold/recommended_threshold.json`, `results/explainability/top_features.csv` et
`results/models/shap_background.csv`.)

* `GET  /api/health` — statut, modèle chargé, version, seuil.
* `GET  /api/features` — les 40 variables : médiane du TRAIN, rang SHAP (utilisé par le formulaire).
* `POST /api/predict` — `area_worst` obligatoire (422 sinon) + jusqu'à 39 autres variables (les absentes
  sont complétées par la médiane du TRAIN et listées dans `variables_completees`) → prédiction
  enregistrée dans l'historique.
* `POST /api/explain?top_k=5` — prédiction + variables SHAP les plus influentes.
* Documentation interactive : <http://127.0.0.1:8000/docs>. Détails et exemples curl : `docs/API.md`.

## 7. Frontend

```bash
cd app/frontend
npm install            # première fois
npm run dev            # http://127.0.0.1:5173 (l'API doit tourner sur http://127.0.0.1:8000)
# autre adresse d'API : VITE_API_URL=http://hote:port npm run dev
```
Page « Diagnostic IA » : 10 variables du top SHAP, section repliable « Variables avancées » (30 variables
pré-remplies par la médiane du TRAIN), `area_worst` obligatoire (message d'erreur si vide), boutons « Exemple bénin » / « Exemple malin » (patients réels du
jeu de test, `src/data/exemples_patients.json`). Résultat : classe, probabilité réelle, seuil, variables
complétées, avertissement éventuel, 5 raisons SHAP en barres rouges (augmentent le risque) / vertes
(le diminuent). Un champ vidé n'est pas envoyé : l'API le complète par la médiane.

**Rapport PDF** : après une analyse, le bouton « Télécharger le rapport PDF » génère dans le navigateur
(jsPDF, chargé à la demande) un fichier `rapport_breastdiagai_<n°>_<date>.pdf` : adresse de
l'application (http://localhost:5173/), date, n° d'analyse, champs **Nom** et **Prénom laissés vides**
(à compléter à la main), notes, diagnostic, classe, probabilité, seuil, niveau de risque, variables
complétées / avertissement, 5 raisons SHAP (barres rouges / vertes), valeurs des 40 variables utilisées,
mention d'aide à la décision et version du modèle. Rien n'est envoyé au serveur pour le produire.

## 8. Tests

```bash
python -m pytest            # depuis RSD19/ (pytest.ini : testpaths=tests, pythonpath=app/backend)
```
Les tests utilisent une base SQLite temporaire et 6 patients réels du jeu de test
(`tests/data/patients_test.json`).

## 9. Remarques

- L'ancien script `app/backend/test_api.py` du dépôt (heuristique, 3 variables) n'a pas été repris :
  il est remplacé par `tests/test_api.py`.
- `area_worst` est obligatoire (formulaire et API) : sa médiane correspond à un profil bénin et le
  modèle en dépend presque entièrement, la compléter fausserait le diagnostic. Les 39 autres variables
  absentes sont complétées par la médiane du TRAIN (avertissement au-delà de 10).
