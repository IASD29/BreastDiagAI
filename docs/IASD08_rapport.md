# IASD08 — Explicabilité SHAP et validation externe du modèle BreastDiagAI

*Projet BreastDiagAI (groupe IASD29), classification bénin (0) / malin (1). Tous les chiffres ci-dessous
proviennent de l'exécution des scripts de `src/` et du notebook `notebooks/04_shap_external_validation.ipynb`.*

## 1. Objectifs

1. **Expliquer** le meilleur modèle du benchmark (`results/models/best_model.joblib` du dépôt) avec SHAP :
   importance globale, explications individuelles, dépendances.
2. **Identifier les 10 variables** les plus influentes, avec le sens de leur effet et une interprétation clinique prudente.
3. **Valider le modèle sur des données externes** (Wisconsin Diagnostic Breast Cancer, 569 patients) sans ré-entraînement,
   et expliquer l'écart de performance.

## 2. Point de départ (dépôt BreastDiagAI, lu sans modification)

| Élément | Valeur |
|---|---|
| Données | `breast_cancer_cleaned.csv` : 500 000 lignes, 40 variables, cible `diagnosis` (0 = bénin, 1 = malin ; 65 % / 35 %) |
| Split | `train_test_split(test_size=0.20, stratify=y, random_state=42)` → TRAIN 400 000 / TEST 100 000 |
| Pipeline | `ColumnTransformer(SimpleImputer médiane + RobustScaler)` → `SMOTE(k=5)` → `LogisticRegression(class_weight="balanced")` |
| Test interne | Recall 0,9998 · ROC-AUC 0,999999 · Précision 0,9978 · F1 0,9988 · Accuracy 0,9992 · CM [[64 923, 77], [7, 34 993]] |

Le split a été reproduit à l'identique : le modèle rechargé redonne exactement la matrice de confusion de `test_metrics.json`.

## 3. Méthode

* **SHAP** (`src/explainability.py`) : SMOTE n'intervenant qu'à l'entraînement, on extrait le préprocesseur et le
  classifieur. Le test est transformé par le préprocesseur (ajusté sur le TRAIN), puis le classifieur est expliqué par
  `shap.LinearExplainer` avec un fond de 150 lignes du TRAIN (bascule automatique vers `TreeExplainer` ou
  `KernelExplainer` pour un modèle non linéaire). 10 000 patients du test (échantillon stratifié) sont expliqués.
  Les valeurs sont en log-odds de malignité ; l'additivité est vérifiée (écart max ≈ 9·10⁻⁵).
  Valeur de base E[f(X)] = −11,13 log-odds.
* **Top 10** (`src/top_features.py`) : classement par moyenne de |SHAP| ; sens de l'effet = signe de la corrélation
  SHAP / valeur de la variable.
* **Validation externe** (`src/external_validation.py`) : Wisconsin via `sklearn` ; ré-encodage de la cible
  (`sklearn` : 0 = malin) ; correspondance explicite des 30 noms de colonnes ; application du modèle tel quel au seuil 0,5 ;
  IC 95 % bootstrap stratifié (1 000 tirages) ; test de Kolmogorov-Smirnov par variable.

## 4. Résultats — explicabilité

### Top 10 des variables (moyenne de |SHAP|)

| Rang | Variable | Importance SHAP moyenne | % importance | Sens de l'effet |
|---:|---|---:|---:|---|
| 1 | `area_worst` | 42,7128 | 96,60 % | augmente le risque de malignité |
| 2 | `radius_worst` | 0,6194 | 1,40 % | augmente le risque de malignité |
| 3 | `area_mean` | 0,2067 | 0,47 % | le diminue |
| 4 | `perimeter_mean` | 0,1450 | 0,33 % | augmente le risque de malignité |
| 5 | `concavity_worst` | 0,0910 | 0,21 % | augmente le risque de malignité |
| 6 | `mitosis_rate` | 0,0822 | 0,19 % | augmente le risque de malignité |
| 7 | `radius_mean` | 0,0678 | 0,15 % | augmente le risque de malignité |
| 8 | `nuclear_variation` | 0,0232 | 0,05 % | augmente le risque de malignité |
| 9 | `concavity_mean` | 0,0202 | 0,05 % | le diminue |
| 10 | `perimeter_worst` | 0,0196 | 0,04 % | le diminue |

Les 10 premières variables cumulent 99,48 % de l'importance. Les interprétations cliniques détaillées sont dans
`results/explainability/top_features.md`.

**Variable dominante.** `area_worst` porte **96,6 %** de l'importance SHAP totale, soit **69 fois** plus que la 2e variable.
Le modèle se comporte en pratique comme une règle à seuil sur `area_worst`, ce qui le rend fragile : une erreur de
mesure, un changement d'unité ou de protocole sur cette seule variable suffit à faire basculer le diagnostic.
Les signes négatifs (`area_mean`, `concavity_mean`, `perimeter_worst`) sont contre-intuitifs cliniquement et
traduisent la colinéarité entre mesures de taille ou du bruit, et non un effet biologique.

**Explications individuelles.** Pour le patient malin le plus sûr du test, le score passe de −11,13 (base) à
+36,01 log-odds, essentiellement par `area_worst` (1 185). Pour le patient bénin le plus sûr, `area_worst` (238)
contribue à elle seule −88,26 log-odds sur un score final de −101,19.

## 5. Résultats — validation externe (Wisconsin, 569 patients dont 212 malins)

**Colonnes.** Le modèle attend 40 variables ; Wisconsin en fournit 30 (toutes mises en correspondance).
**10 variables manquent** (`cell_density`, `nucleus_size`, `nucleus_texture`, `mitosis_rate`,
`tumor_border_irregularity`, `chromatin_density`, `cell_variation`, `nuclear_variation`, `cytoplasm_ratio`,
`cell_clump_thickness`) : en mode strict le script s'arrête (code 2). Les résultats ci-dessous utilisent l'option
`--imputer-manquantes` : ces colonnes sont remplacées par la médiane du TRAIN via le `SimpleImputer` du pipeline.

| Métrique | Interne (test, 100 000) | Externe (Wisconsin, 569) | Écart |
|---|---:|---:|---:|
| Accuracy | 0,9992 | 0,9051 | −0,0941 |
| **Recall (sensibilité)** | 0,9998 | **0,7594** | −0,2404 |
| Précision | 0,9978 | 0,9817 | −0,0161 |
| F1 | 0,9988 | 0,8564 | −0,1424 |
| Spécificité | 0,9988 | 0,9916 | −0,0072 |
| ROC-AUC | 1,0000 | 0,9689 | −0,0311 |
| PR-AUC | 1,0000 | 0,9564 | −0,0436 |
| Brier score | 0,0025 | 0,0945 | +0,0920 |
| Faux négatifs (cancers ratés) | 7 / 35 000 | **51 / 212** | — |
| Faux positifs | 77 | 3 | — |

*PR-AUC et Brier internes : recalculés par prédiction du test (sans ré-entraînement), absents de `test_metrics.json`.*

**IC 95 % bootstrap (1 000 tirages)** : Recall [0,698 ; 0,811] · ROC-AUC [0,954 ; 0,980].

**Décalage de distribution.** Le test KS est significatif (p < 0,05) pour **30 variables communes sur 30**.
Dans notre dataset, 24 de ces 30 variables sont fournies **centrées-réduites** (moyenne ≈ 0, écart-type ≈ 1), alors
qu'elles sont en unités physiques dans Wisconsin (ex. `perimeter_worst` : 0,001 contre 107,3). Seules 6 variables
(`radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `radius_worst`, `area_worst`) sont à la même échelle.

**Pourquoi le Recall chute.** Les 51 cancers ratés ont tous une `area_worst` comprise entre 508 et 943, alors que les
161 cancers détectés ont tous une `area_worst` ≥ 959,5. Le seuil implicite sur `area_worst` appris sur le dataset Kaggle
ne convient pas aux vrais patients : les tumeurs malignes de taille intermédiaire passent sous la barre. Les variables
mal mises à l'échelle (`perimeter_worst`, `area_se`) ajoutent un biais secondaire vers « bénin ». Le ROC-AUC reste élevé
(0,969) : le *classement* des patients se transfère en partie, mais pas le *seuil* ni la *calibration* (probabilités
presque toutes à 0 ou 1, Brier ×38).

## 6. Limites

* Le dataset d'entraînement (500 000 lignes) est vraisemblablement **synthétique** : 30 des 40 variables sont des
  z-scores, et `area_worst` y est quasi séparatrice. Les scores internes quasi parfaits en découlent.
* La validation externe impose d'**imputer 10 variables sur 40** et d'utiliser 24 variables à une échelle différente :
  le résultat est donc une borne pessimiste mais réaliste de ce qui se passerait avec de vraies données.
* SHAP explique le **modèle**, pas la biologie : ces importances ne sont pas des relations causales.
* Wisconsin est petit (569 patients) : d'où des IC 95 % assez larges sur le Recall.
* Le fond SHAP (150 lignes) et l'échantillon expliqué (10 000 patients) sont des sous-échantillons ; pour un modèle
  linéaire, l'impact sur le classement des variables est négligeable.

## 7. Conclusion

Le modèle BreastDiagAI repose presque entièrement sur une seule variable, `area_worst`. Ce choix est
cohérent avec la clinique (taille des noyaux atypiques), mais il rend le modèle fragile. Sur des patients réels
(Wisconsin) et sans ré-entraînement, le Recall passe de 0,9998 à 0,76 (IC 95 % 0,70–0,81) : **environ un cancer sur
quatre est raté**. Les performances internes ne se généralisent donc pas. Avant tout usage clinique, il faudrait :
(1) ré-entraîner sur des données réelles harmonisées (mêmes variables, mêmes unités) ; (2) recalibrer le seuil de
décision en privilégiant la sensibilité ; (3) régulariser ou contraindre le modèle pour limiter la dépendance à
`area_worst` ; (4) refaire une validation externe multicentrique.
