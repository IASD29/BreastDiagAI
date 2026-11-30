# RSD19 — Optimisation, calibration, seuil, ablation et mise en service du modèle BreastDiagAI

Tous les chiffres ci-dessous proviennent de l'exécution des scripts de `src/` (journaux dans
`results/*/run.log`) et des tests de `tests/`. Convention : 0 = bénin, 1 = malin.

## 1. Point de départ (lu dans le dépôt, non modifié)

- Données : `breast_cancer_cleaned.csv`, 500 000 patients × 40 variables, 35 % de malins.
- Split de `src/train_model.py` : float32, `test_size=0.20`, `stratify=y`, `random_state=42`
  → TRAIN 400 000, TEST 100 000. **Reproduit à l'identique** : `best_model.joblib` redonne la matrice
  de confusion de `test_metrics.json`, [[64923, 77], [7, 34993]].
- Modèle retenu par le dépôt : pipeline imblearn [SimpleImputer(médiane) + RobustScaler] → SMOTE →
  LogisticRegression(C=1, L2, lbfgs, class_weight='balanced'). Test : Recall 0,9998, ROC-AUC 0,999999,
  précision 0,9978, 7 FN, 77 FP.
- Validation externe (IASD08) sur Wisconsin (569 patients, 212 malins, 10 variables absentes imputées par
  la médiane du TRAIN) : Recall 0,7594, ROC-AUC 0,9689, **51 cancers ratés**, 3 FP.

Dans tous les scripts, imputer, scaler et SMOTE restent dans le pipeline : ils sont ajustés sur la seule
partie d'entraînement de chaque fit (fold de CV ou TRAIN complet). Le TEST n'est jamais utilisé pour un
choix (hyperparamètre, seuil, calibration).

## 2. Tâche 4 — Réglage des hyperparamètres

GridSearchCV, 60 configurations × StratifiedKFold(5), refit sur le Recall (départage ROC-AUC puis F1),
sur un **sous-échantillon stratifié de 80 000 lignes du TRAIN (20 %)** pour limiter le temps (464 s) ; le
modèle retenu est ré-entraîné sur les 400 000 lignes du TRAIN.
Avec scikit-learn 1.9, la pénalité se passe par `l1_ratio` (0 = L2, 1 = L1), `penalty` étant déprécié.

**Meilleurs paramètres** : pénalité **L1**, **C = 0,01**, solver saga, class_weight = None
(CV : Recall 1,0 ± 0, ROC-AUC 0,9999968, F1 0,99485, précision 0,98975 ; 4 configurations ex aequo au
Recall maximal).

`class_weight=None` et `balanced` donnent des résultats identiques : après SMOTE les classes sont
équilibrées, la pondération est alors neutre.

| Modèle | Jeu | Recall | Précision | F1 | Spécificité | ROC-AUC | Brier | FN | FP |
|---|---|---|---|---|---|---|---|---|---|
| Avant (C=1, L2, balanced) | test | 0,9998 | 0,9978 | 0,9988 | 0,9988 | 0,999999 | 0,0025 | 7 | 77 |
| Après (C=0,01, L1) | test | **1,0000** | 0,9955 | 0,9977 | 0,9976 | 0,999999 | 0,0039 | **0** | 159 |
| Avant | Wisconsin | 0,7594 | 0,9817 | 0,8564 | 0,9916 | 0,9689 | 0,0945 | 51 | 3 |
| Après | Wisconsin | 0,7689 | 0,9702 | 0,8579 | 0,9860 | 0,9690 | 0,0878 | 49 | 5 |

## 3. Tâche 5 — Courbes d'apprentissage

`learning_curve` sur le TRAIN complet (16 000 → 320 000 exemples), CV 5 folds. À 100 % : Recall train
0,999996 / validation 0,999993 ; ROC-AUC 0,999999 / 0,999999. Gain de Recall en validation entre 16 000
et 320 000 exemples : −0,000007.
**Diagnostic : bonne généralisation**, plateau atteint dès 16 000 exemples. `validation_curve` sur C
(80 000 lignes) : Recall de validation 1,0 pour C ≤ 0,0316, 0,99982 à C = 1, 0,99971 pour C ≥ 3,16 ;
ROC-AUC maximal vers C = 0,1.

## 4. Tâche 6 — Calibration

`CalibratedClassifierCV` (cv=5, sur le TRAIN) vs modèle brut ; courbes de fiabilité 10 classes.

| Jeu | Modèle | Brier | Log-loss | ECE | ROC-AUC | FN (0,5) | FP (0,5) |
|---|---|---|---|---|---|---|---|
| test | Brut | 0,00246 | 0,0104 | 0,0079 | 0,999999 | 7 | 77 |
| test | Sigmoid | 0,00088 | 0,0036 | 0,0023 | 0,999999 | 35 | 27 |
| test | Isotonique | 0,00044 | 0,0014 | 0,0001 | 0,999999 | 36 | 28 |
| Wisconsin | Brut | 0,0945 | 1,23 | 0,0957 | 0,9689 | 51 | 3 |
| Wisconsin | Sigmoid | 0,0955 | 2,80 | 0,0961 | 0,9690 | 52 | 3 |
| Wisconsin | Isotonique | 0,0955 | 3,28 | 0,0959 | 0,8744 | 52 | 3 |

La calibration améliore le Brier interne mais augmente les FN au seuil 0,5 (7 → 35-36) et n'apporte rien
sur Wisconsin, où les probabilités restent quasi binaires. **Le modèle brut est conservé pour l'API.**

## 5. Tâche 7 — Seuil de décision

Seuils choisis sur les probabilités *out-of-fold* du TRAIN (CV 5 folds), jamais sur le test ni Wisconsin.

| Seuil | Valeur | Recall test | FN test | FP test | Recall Wisconsin | FN Wisconsin | Cancers récupérés (vs 0,5) |
|---|---|---|---|---|---|---|---|
| Défaut | 0,50 | 0,9998 | 7 | 77 | 0,7594 | 51 | 0 |
| Max F1 (validation) | 0,53 | 0,9991 | 33 | 28 | 0,7594 | 51 | 0 |
| Plus haut avec Recall ≥ 0,99 (validation) | 0,65 | 0,9914 | 300 | 0 | 0,7547 | 52 | −1 |

**Seuil recommandé : 0,5** (le plus bas des trois, priorité au Recall), écrit dans
`results/threshold/recommended_threshold.json` et lu par l'API.
Sur Wisconsin, **aucun des 51 cancers ratés n'est récupéré** par les seuils proposés. A posteriori
(information non utilisable pour choisir), même le seuil 0,01 n'en récupère que 5 (46 FN, 7 FP) et
aucun seuil de 0,01 à 0,99 n'atteint Recall ≥ 0,99 : 46 des 51 cancers ratés ont une probabilité
< 0,01 (médiane 7,6·10⁻¹⁰, maximum 0,144). Le problème est le décalage de distribution, pas le seuil.

## 6. Tâche 8 — Ablation

Même pipeline que le dépôt, ré-entraîné par scénario (CV 5 folds + test + Wisconsin).

| Scénario | Var. | Recall CV | Recall test | ROC-AUC test | FN test | Recall Wisc. | ROC-AUC Wisc. | FN Wisc. | Imputées Wisc. |
|---|---|---|---|---|---|---|---|---|---|
| Toutes les variables | 40 | 0,9998 | 0,9998 | 0,999999 | 7 | 0,7594 | 0,9689 | 51 | 10 |
| Sans area_worst | 39 | 0,8997 | 0,9033 | 0,9615 | 3 385 | 0,7736 | 0,9330 | 48 | 10 |
| Sans top 3 SHAP | 37 | 0,8888 | 0,8913 | 0,9615 | 3 803 | 0,7453 | 0,9369 | 54 | 10 |
| Sans top 5 SHAP | 35 | 0,8878 | 0,8902 | 0,9615 | 3 843 | 0,7311 | 0,9365 | 57 | 10 |
| Seulement top 10 SHAP | 10 | 1,0000 | 1,0000 | 1,0000 | 0 | 0,7594 | 0,9690 | 51 | 2 |
| Seulement top 3 SHAP | 3 | 1,0000 | 1,0000 | 1,0000 | 0 | 0,7689 | 0,9691 | 49 | 0 |
| Seulement 9 variables physiques | 9 | 0,9999 | 0,9999 | 1,0000 | 3 | 0,7689 | 0,9691 | 49 | 3 |
| Seulement communes Wisconsin | 30 | 0,9997 | 0,9997 | 1,0000 | 12 | 0,7594 | 0,9690 | 51 | 0 |

(Les « 1,0000 » arrondis sont détaillés dans `results/ablation/ablation_results.csv`.)
Les 9 variables physiques retenues : radius_mean, texture_mean, perimeter_mean, area_mean, radius_worst,
area_worst, cell_density, nucleus_size, mitosis_rate (tumor_border_irregularity, indice sans dimension,
est exclue).

**Conclusion sur area_worst** : seule, elle a une AUC univariée de 0,999991 sur le TRAIN. La retirer fait
passer les faux négatifs du test de 7 à 3 385 (Recall 0,9998 → 0,9033, ROC-AUC 0,999999 → 0,9615).
Le modèle repose donc presque entièrement sur cette variable ; 3 variables (area_worst, radius_worst,
area_mean) suffisent à obtenir 0 FN en interne. Sur Wisconsin, même le modèle restreint aux 30
variables communes (aucune imputation) rate 51 cancers : l'imputation n'explique pas l'échec externe.

## 7. Tâches 9 à 11 — API et tests

- `app/backend/services/prediction_service.py` : `best_model.joblib` chargé une seule fois au démarrage
  (chemin `MODEL_PATH`), seuil lu dans `recommended_threshold.json` (0,5), explainer SHAP
  `LinearExplainer` créé une seule fois (fond : 150 lignes du TRAIN tirées comme dans
  `src/explainability.py`, valeur de base −11,130 log-odds, identique à `shap_meta.json` du dépôt).
- `/api/predict` : même route et même format de réponse + `classe`, `probabilite_malin`,
  `seuil_utilise`, `version_modele`. Validation Pydantic stricte des 40 variables (422 avec message
  explicite). `/api/explain?top_k=5` et `/api/health` ajoutés.
- Mesures curl : `/api/predict` 0,054 s, `/api/explain` 0,023 s.
- Mise à jour : **`area_worst` est obligatoire** (422 avec message explicite si absente ou null) ; les 39
  autres variables sont **facultatives** : une variable absente est complétée par le SimpleImputer
  (médiane du TRAIN) du pipeline et listée dans `variables_completees`, avec un `avertissement` au-delà de
  10 variables manquantes. Le 422 concerne aussi les valeurs invalides.
  Nouvelle route `GET /api/features` (médianes + top SHAP) pour le frontend.
- Frontend (copie modifiée dans `app/frontend/`) : formulaire top 10 SHAP + 30 variables avancées
  pré-remplies par la médiane, exemples bénin/malin réels, probabilité, classe, seuil et 5 raisons SHAP
  colorées. Vérifié dans Chrome (headless) : exemple malin → Malin, exemple bénin → Bénin, aucune
  erreur JavaScript.
- Rapport PDF téléchargeable depuis le résultat (jsPDF) : adresse de l'application, Nom / Prénom laissés
  vides, résultat complet, 5 raisons SHAP, 40 valeurs utilisées, mention d'aide à la décision (2 pages,
  vérifié pour un patient bénin et un patient malin réels).
- `tests/test_api.py` : **33 tests, 33 réussis** (health, /api/features, 3 bénins réels → benin, 3 malins
  réels → malin, probabilité ∈ [0, 1] et identique au modèle hors API, top_k, variable facultative
  manquante / null → 201 avec `variables_completees`, omettre une variable = envoyer sa médiane,
  avertissement au-delà de 10 manquantes, `area_worst` absente / null / corps vide → 422 avec message
  explicite (predict et explain), `area_worst` seule → 201 avec 39 variables complétées, texte / booléen /
  liste / objet → 422, cohérence predict/explain, temps < 1 s).

## 8. Limites et recommandations

1. Les performances internes quasi parfaites viennent d'un dataset où une variable sépare presque
   parfaitement les classes ; elles ne se transfèrent pas à Wisconsin (Recall 0,76).
2. Ni le réglage, ni la calibration, ni le seuil ne corrigent ce décalage : il faut des données réelles de
   la population cible pour ré-entraîner ou recalibrer.
3. Une variable absente est remplacée par la médiane du TRAIN, qui correspond à un profil bénin. Pour
   cette raison `area_worst` est rendue obligatoire ; pour les autres variables, l'avertissement au-delà
   de 10 variables complétées rappelle la prudence.
