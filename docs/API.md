# API BreastDiagAI — référence (RSD19)

API FastAPI (`app/backend/main.py`). Les routes existantes sont conservées (`/`, `/health`,
`/api/predict`, `/api/predictions`, `/api/predictions/{id}`, `/api/analytics/stats`) ; RSD19 remplace
l'heuristique de démonstration par le vrai modèle et ajoute `/api/health` et `/api/explain`.

Lancement (depuis `app/backend`) :

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
# variables facultatives : MODEL_PATH, THRESHOLD_PATH, TOP_FEATURES_PATH, SHAP_BACKGROUND_PATH, DATABASE_URL
```

Au démarrage (lifespan), le service charge **une seule fois** : le pipeline `best_model.joblib`
(`MODEL_PATH`), le seuil (`results/threshold/recommended_threshold.json`, sinon 0,5), les phrases
cliniques (`top_features.csv`) et l'explainer SHAP (`shap.LinearExplainer`, fond = 150 lignes du TRAIN,
`results/models/shap_background.csv`). Documentation interactive : `/docs`.

Les exemples ci-dessous sont les **réponses réelles** obtenues avec uvicorn sur deux patients du jeu de
test (`tests/data/patients_test.json` : patient 258705, bénin ; patient 212162, malin).

---

## GET `/api/health`

```bash
curl -s http://127.0.0.1:8000/api/health
```

```json
{
  "status": "ok",
  "modele_charge": true,
  "version_modele": "best_model-LogisticRegression-sha256:52395a6c7802",
  "seuil_utilise": 0.5,
  "source_seuil": "recommended_threshold.json",
  "explainer_shap": true,
  "n_variables": 40,
  "erreur": null
}
```
`status` vaut `"degraded"` et `modele_charge` `false` si le modèle n'a pas pu être chargé (le champ
`erreur` donne la raison) ; `/api/predict` et `/api/explain` répondent alors 503.

---

## POST `/api/predict`

**Entrée** : JSON avec les **40 variables** du modèle (nombres finis) + `notes` (facultatif, ≤ 500
caractères).

- **`area_worst` est OBLIGATOIRE** : absente ou `null` → 422 avec un message explicite. Le modèle en dépend
  presque entièrement (ablation : sans elle, 3 385 cancers ratés au lieu de 7 sur le test) et sa médiane
  correspond à un profil bénin : la compléter fausserait le diagnostic.
- Les **39 autres sont facultatives** : une variable absente ou `null` est passée à NaN puis complétée par
  le `SimpleImputer` (médiane du TRAIN) du pipeline ; elle est listée dans `result.variables_completees`.
Au-delà de 10 variables complétées, `result.avertissement` contient un message de prudence. Liste et ordre : `app/backend/schemas/prediction.py` (`FEATURES`) :

```
radius_mean texture_mean perimeter_mean area_mean smoothness_mean compactness_mean concavity_mean
concave_points_mean symmetry_mean fractal_dimension_mean radius_se texture_se perimeter_se area_se
smoothness_se compactness_se concavity_se concave_points_se symmetry_se fractal_dimension_se
radius_worst texture_worst perimeter_worst area_worst smoothness_worst compactness_worst concavity_worst
concave_points_worst symmetry_worst fractal_dimension_worst cell_density nucleus_size nucleus_texture
mitosis_rate tumor_border_irregularity chromatin_density cell_variation nuclear_variation
cytoplasm_ratio cell_clump_thickness
```
Les variables doivent être dans les **mêmes unités que le dataset d'entraînement** (24 d'entre elles y
sont centrées-réduites).

```bash
curl -s -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d @tests/data/patient_benin.json      # 40 variables (depuis la racine du dépôt)
```

**Réponse 201** (même format qu'avant : `id`, `created_at`, `input`, `result`, enregistrée dans
l'historique SQLite ; `input` abrégé ici) :

```json
{
  "id": 4,
  "created_at": "2026-11-30T14:14:24.181123",
  "input": {"notes": null, "radius_mean": 10.583357810974121, "texture_mean": 17.211742401123047, "...": "(40 variables)"},
  "result": {
    "diagnosis": "Bénin",
    "confidence": 100.0,
    "risk_level": "Faible",
    "probability_malignant": 0.0,
    "explanation": "Probabilité de malignité estimée à 0.0 %, sous le seuil de décision 0.5 : profil compatible avec une lésion bénigne. Variables les plus influentes pour ce patient : area_worst = 393.8 (↓ risque), radius_worst = 11.04 (↓ risque), area_mean = 351.9 (↑ risque). Un suivi de contrôle régulier reste conseillé.",
    "disclaimer": "Cet outil est une aide à la décision et ne remplace en aucun cas un avis ou un diagnostic médical officiel établi par un professionnel de santé.",
    "classe": "benin",
    "probabilite_malin": 8.564601904540151e-35,
    "seuil_utilise": 0.5,
    "version_modele": "best_model-LogisticRegression-sha256:52395a6c7802"
  }
}
```

| Champ | Description |
|---|---|
| `diagnosis`, `confidence`, `risk_level`, `probability_malignant`, `explanation`, `disclaimer` | champs historiques (lus par le frontend) |
| `classe` | `"benin"` ou `"malin"` (probabilité ≥ seuil → malin) |
| `probabilite_malin` | probabilité de malignité non arrondie (0 à 1) |
| `seuil_utilise` | seuil appliqué |
| `version_modele` | nom du fichier, type du classifieur, empreinte SHA-256 (12 caractères) |
| `variables_completees` | variables absentes, remplacées par la médiane du TRAIN (`[]` si tout est saisi) |
| `avertissement` | `null`, ou message si plus de 10 variables ont été complétées |

En base (historique), `radius_mean`, `area_worst` et `radius_worst` reçoivent la valeur réellement
utilisée par le modèle (saisie, sinon médiane) ; `features_json` garde la saisie brute et la liste
`variables_completees`.

Exemples : patient bénin réel sans `radius_worst` → `"variables_completees": ["radius_worst"]`,
`"avertissement": null`. Corps `{"area_worst": 1163.97}` seul → 201, 39 variables complétées et
`"avertissement": "39 variables sur 40 manquent et ont été remplacées par la médiane du jeu
d'entraînement : la prédiction repose en grande partie sur des valeurs moyennes et doit être
interprétée avec prudence."`

---

## GET `/api/features`

Description des 40 variables pour le formulaire du frontend : médiane du TRAIN (`statistics_` du
`SimpleImputer` du modèle), rang SHAP (top 10 de `top_features.csv`), phrase clinique.

```bash
curl -s http://127.0.0.1:8000/api/features
```
```json
{"seuil_utilise": 0.5, "version_modele": "best_model-LogisticRegression-sha256:52395a6c7802",
 "top_shap": ["area_worst", "radius_worst", "area_mean", "perimeter_mean", "concavity_worst",
              "mitosis_rate", "radius_mean", "nuclear_variation", "concavity_mean", "perimeter_worst"],
 "variables": [{"nom": "radius_mean", "mediane_train": 13.998..., "rang_shap": 7, "phrase_clinique": "..."}, "..."]}
```

`risk_level` : Élevé si p ≥ 0,75, Modéré si seuil ≤ p < 0,75 ; Faible si p < seuil/2, Modéré sinon.

---

## POST `/api/explain?top_k=5`

Même entrée que `/api/predict` ; rien n'est enregistré. `top_k` (1 à 40, défaut 5) = nombre de
variables renvoyées, triées par |contribution SHAP| décroissante. Contributions en **log-odds de
malignité** ; `valeur_de_base_logodds` + somme des 40 contributions = logit du modèle.

```bash
curl -s -X POST "http://127.0.0.1:8000/api/explain?top_k=5" \
  -H "Content-Type: application/json" -d @tests/data/patient_malin.json
```

**Réponse 200** (patient 212162, malin réel) :

```json
{
  "prediction": {
    "diagnosis": "Malin", "confidence": 100.0, "risk_level": "Élevé", "probability_malignant": 1.0,
    "explanation": "Probabilité de malignité estimée à 100.0 % (seuil de décision 0.5). Variables les plus influentes pour ce patient : area_worst = 1164 (↑ risque), radius_worst = 17.11 (↑ risque), mitosis_rate = 5.315 (↑ risque). Une confirmation histologique est recommandée.",
    "disclaimer": "Cet outil est une aide à la décision et ne remplace en aucun cas un avis ou un diagnostic médical officiel établi par un professionnel de santé.",
    "classe": "malin", "probabilite_malin": 1.0, "seuil_utilise": 0.5,
    "version_modele": "best_model-LogisticRegression-sha256:52395a6c7802"
  },
  "top_k": 5,
  "valeur_de_base_logodds": -11.13034439086914,
  "unite_contribution": "log-odds de malignité (SHAP, LinearExplainer)",
  "variables": [
    {"rang": 1, "variable": "area_worst", "valeur": 1163.9691162109375, "contribution": 43.786277770996094,
     "sens": "augmente le risque",
     "phrase_clinique": "Une surface tumorale élevée dans les cellules les plus atypiques est associée à un risque accru de malignité."},
    {"rang": 2, "variable": "radius_worst", "valeur": 17.105566024780273, "contribution": 0.21143804490566254,
     "sens": "augmente le risque",
     "phrase_clinique": "Le rayon des noyaux les plus atypiques (3 plus grandes valeurs) ; des valeurs élevées sont associées à un risque accru de malignité."},
    {"rang": 3, "variable": "mitosis_rate", "valeur": 5.315204620361328, "contribution": 0.05407289043068886,
     "sens": "augmente le risque",
     "phrase_clinique": "Le taux de mitoses reflète la prolifération cellulaire ; un index mitotique élevé est un critère reconnu de grade et de malignité."},
    {"rang": 4, "variable": "smoothness_mean", "valeur": -1.761017918586731, "contribution": -0.04221952706575394,
     "sens": "diminue le risque",
     "phrase_clinique": "smoothness_mean ne fait pas partie des 10 variables les plus importantes du modèle en moyenne ; pour ce patient, sa valeur diminue la probabilité de malignité estimée."},
    {"rang": 5, "variable": "concavity_worst", "valeur": 0.3889642655849457, "contribution": 0.038400519639253616,
     "sens": "augmente le risque",
     "phrase_clinique": "La concavité des noyaux les plus atypiques ; des contours très creusés sont associés à un risque accru de malignité. Variable fournie déjà centrée-réduite dans le dataset : prudence sur son sens physique."}
  ]
}
```
La phrase clinique vient de `results/explainability/top_features.csv` (top 10 global) ; pour une
variable hors top 10, une phrase générique est construite. Chaque variable porte aussi `completee`
(`true` si sa valeur est la médiane du TRAIN parce qu'elle était absente).

---

## Erreurs 422 (validation Pydantic, mode strict)

Renvoient 422 : **`area_worst` absente ou `null`**, et toute **valeur invalide** (chaîne de caractères,
même `"12.3"`, booléen, liste, objet, NaN / infini), ainsi que `top_k` hors de [1, 40]. Une variable
facultative absente n'est pas une erreur (elle est complétée). La réponse garde la liste standard
`detail` et ajoute un `message` en français.

```bash
curl -s -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d '{}'
```
```json
{"message": "Entrée invalide — La variable area_worst (aire des noyaux les plus atypiques, en mm²) est obligatoire : le modèle repose presque entièrement sur elle, et la remplacer par la médiane (profil bénin) fausserait le diagnostic. Merci de la renseigner.",
 "detail": [{"type": "missing", "loc": ["body", "area_worst"], "msg": "Field required"}]}
```

```bash
# area_worst absente ET radius_mean = "grand"
curl -s -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d @tests/data/patient_invalide.json
```
```json
{"message": "Entrée invalide — La variable area_worst (aire des noyaux les plus atypiques, en mm²) est obligatoire : le modèle repose presque entièrement sur elle, et la remplacer par la médiane (profil bénin) fausserait le diagnostic. Merci de la renseigner. | 1 valeur(s) invalide(s) (nombre fini attendu) : radius_mean ('grand')",
 "detail": [{"type": "float_type", "loc": ["body", "radius_mean"], "msg": "Input should be a valid number", "input": "grand"},
            {"type": "missing", "loc": ["body", "area_worst"], "msg": "Field required"}]}
```

## Temps de réponse mesurés (curl, machine de développement)

`/api/predict` : 0,054 s (écriture SQLite comprise) ; `/api/explain?top_k=5` : 0,023 s.

## Frontend

Le frontend de ce livrable (`app/frontend/`, copie modifiée de celui du dépôt) utilise `/api/features`
pour construire le formulaire (10 variables du top SHAP, dont `area_worst` marquée obligatoire et vérifiée
avant l'envoi avec le même message, + 30 « variables avancées » pré-remplies par la médiane), envoie `/api/predict` et `/api/explain?top_k=5` en parallèle et affiche la probabilité, la
classe, le seuil, les variables complétées, l'avertissement et les 5 raisons SHAP.
