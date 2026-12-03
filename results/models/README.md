# Modèles entraînés (`results/models/`)

**L'API sert `best_model.joblib`.** C'est le chemin par défaut de `MODEL_PATH` dans
`app/backend/services/prediction_service.py`.

## Les deux modèles

| Fichier | Contenu | Produit par | Utilisé par |
|---|---|---|---|
| `best_model.joblib` | Pipeline imblearn : SimpleImputer (médiane) + RobustScaler → SMOTE → LogisticRegression (C = 1, L2, lbfgs, `class_weight='balanced'`) | `src/train_model.py` (benchmark de 5 modèles, meilleur Recall en CV) | **API FastAPI**, explicabilité SHAP (`src/explainability.py`, `src/top_features.py`), validation externe, calibration, choix du seuil, tests (`tests/test_api.py`) |
| `tuned_model.joblib` | Même pipeline, réglé par recherche d'hyperparamètres : LogisticRegression (C = 0,01, L1, saga, `class_weight=None`), ré-entraînée sur tout le TRAIN | `src/hyperparameter_tuning.py` (tâche 4 de RSD19) | Aucun code. Il sert seulement de point de comparaison « avant / après réglage » |

## Pourquoi l'API garde `best_model.joblib`

Résultats de `results/tuning/comparaison_avant_apres.md` (seuil 0,5) :

| Modèle | Jeu | Recall | Précision | FN | FP |
|---|---|---|---|---|---|
| `best_model` | test interne | 0,9998 | 0,9978 | 7 | 77 |
| `tuned_model` | test interne | 1,0000 | 0,9955 | 0 | 159 |
| `best_model` | Wisconsin | 0,7594 | 0,9817 | 51 | 3 |
| `tuned_model` | Wisconsin | 0,7689 | 0,9702 | 49 | 5 |

- Le réglage supprime les 7 faux négatifs du test interne, mais il double les faux positifs (77 → 159).
- Sur Wisconsin, le gain est très faible (2 cancers ratés en moins), et le décalage de distribution reste
  le vrai problème (voir `docs/rapport_optimisation.md`, section 8).
- Tous les autres résultats (SHAP, validation externe, calibration, seuil recommandé, tests de l'API) ont été
  calculés avec `best_model.joblib`. Changer de modèle demanderait de les refaire.

## Autres fichiers

| Fichier | Contenu |
|---|---|
| `cv_results.csv` | Scores de validation croisée des 5 modèles du benchmark |
| `test_metrics.json` | Métriques de `best_model.joblib` sur le jeu de test (100 000 lignes) |
| `shap_background.csv` | 150 lignes du TRAIN utilisées comme fond par l'explainer SHAP de l'API (`src/export_api_assets.py`) |

## Tester l'autre modèle

```bash
cd app/backend
MODEL_PATH=../../results/models/tuned_model.joblib uvicorn main:app --reload
```

Le seuil et le fond SHAP restent ceux de `best_model.joblib`.
