# IASD08 — Explicabilité SHAP et validation externe

Explication du meilleur modèle (`results/models/best_model.joblib`, Régression Logistique + RobustScaler + SMOTE)
avec SHAP, top 10 des variables, et validation externe sans ré-entraînement sur Wisconsin (569 patients, `sklearn`).
Rapport complet : [`docs/rapport_explicabilite.md`](rapport_explicabilite.md).

## Fichiers

| Fichier | Rôle |
|---|---|
| `src/explainability.py` | SHAP : summary, bar, force et waterfall (patients malin / bénin les plus sûrs), dependence top 3, `shap_values.csv` |
| `src/top_features.py` | Top 10 par moyenne de \|SHAP\| : `top_features.csv / .md / .png` |
| `src/external_validation.py` | Validation externe Wisconsin : métriques, IC 95 % bootstrap, KS, courbes |
| `notebooks/04_shap_external_validation.ipynb` | Notebook exécuté et commenté en français |
| `results/explainability/`, `results/external_validation/` | Sorties |
| `docs/requirements_IASD08.txt` | Dépendances |

## Installation

```bash
pip install -r docs/requirements_IASD08.txt
```

Le dataset nettoyé `breast_cancer_cleaned.csv` n'est pas versionné (voir `data/processed/README.md`).
Placez-le dans `data/processed/`, ou indiquez son chemin avec `--data` ou la variable `BREASTDIAG_DATA`.

## Lancement (depuis la racine du dépôt, dans cet ordre)

```bash
# 1. SHAP (fond de 150 lignes du TRAIN, 10 000 patients du test expliqués)
python src/explainability.py --data data/processed/breast_cancer_cleaned.csv --n-background 150 --seed 42

# 2. Top 10 des variables (lit results/explainability/shap_values.csv)
python src/top_features.py --data data/processed/breast_cancer_cleaned.csv

# 3a. Validation externe, mode strict : s'arrête (code 2) car 10 des 40 variables n'existent pas dans Wisconsin
python src/external_validation.py

# 3b. Validation externe avec imputation des colonnes absentes par la médiane du TRAIN (imputer du pipeline)
python src/external_validation.py --imputer-manquantes --data data/processed/breast_cancer_cleaned.csv

# 4. Notebook
BREASTDIAG_DATA=$PWD/data/processed/breast_cancer_cleaned.csv \
  jupyter nbconvert --to notebook --execute --inplace notebooks/04_shap_external_validation.ipynb
```

Options communes : `--repo` (racine du dépôt, détectée automatiquement), `--out` (dossier de sortie), `--seed`.
Si un fichier manque, le script affiche `ERREUR : ...` avec la marche à suivre et se termine avec le code 1.

## Résultats clés

* `area_worst` porte **96,6 %** de l'importance SHAP : le modèle se comporte en pratique comme une règle à seuil sur cette variable.
* Validation externe Wisconsin : Recall **0,7594** (IC 95 % 0,698–0,811) contre 0,9998 en interne, avec **51 cancers ratés sur 212** ;
  ROC-AUC 0,9689. Causes : seuil sur `area_worst` non transférable, 24 variables à une échelle différente (z-scores contre unités physiques),
  10 variables absentes.
