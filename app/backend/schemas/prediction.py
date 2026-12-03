"""
Schémas Pydantic de l'API BreastDiagAI.

PredictionInput : les 40 variables attendues par le modèle (best_model.joblib). ``area_worst`` est
OBLIGATOIRE (absente ou null -> 422) ; les 39 autres sont FACULTATIVES. Une variable facultative
absente (ou null) est passée à NaN puis complétée par le SimpleImputer (médiane du TRAIN)
du pipeline ; la réponse liste ces variables dans ``variables_completees``. Une valeur fournie doit être
un nombre fini (mode strict : chaîne de caractères, booléen, NaN ou infini -> erreur 422).
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

# Ordre exact des colonnes du modèle (identique au CSV nettoyé / à train_model.py)
FEATURES: List[str] = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave_points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",
    "radius_se",
    "texture_se",
    "perimeter_se",
    "area_se",
    "smoothness_se",
    "compactness_se",
    "concavity_se",
    "concave_points_se",
    "symmetry_se",
    "fractal_dimension_se",
    "radius_worst",
    "texture_worst",
    "perimeter_worst",
    "area_worst",
    "smoothness_worst",
    "compactness_worst",
    "concavity_worst",
    "concave_points_worst",
    "symmetry_worst",
    "fractal_dimension_worst",
    "cell_density",
    "nucleus_size",
    "nucleus_texture",
    "mitosis_rate",
    "tumor_border_irregularity",
    "chromatin_density",
    "cell_variation",
    "nuclear_variation",
    "cytoplasm_ratio",
    "cell_clump_thickness",
]


# Variables obligatoires et message d'erreur 422 associé (utilisé par main.py).
# area_worst : le modèle en dépend presque entièrement (étude d'ablation RSD19 : sans elle, 3 385 cancers
# ratés au lieu de 7 sur le test) et sa médiane correspond à un profil bénin.
VARIABLES_OBLIGATOIRES = {
    "area_worst": (
        "La variable area_worst (aire des noyaux les plus atypiques, en mm²) est obligatoire : "
        "le modèle repose presque entièrement sur elle, et la remplacer par la médiane "
        "(profil bénin) fausserait le diagnostic. Merci de la renseigner."
    ),
}


class _BaseInput(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="ignore")
    notes: Optional[str] = Field(
        default=None, max_length=500, description="Notes cliniques ou identifiant anonymisé de référence"
    )


# 40 champs float obligatoires générés à partir de FEATURES
PredictionInput = create_model(
    "PredictionInput",
    __base__=_BaseInput,
    __doc__="Les 40 caractéristiques de la tumeur (mêmes unités que le dataset d'entraînement).",
    **{
        f: (
            (float, Field(..., description=f"Variable {f} (OBLIGATOIRE, nombre)"))
            if f in VARIABLES_OBLIGATOIRES
            else (
                Optional[float],
                Field(default=None, description=f"Variable {f} (facultative ; absente -> médiane du TRAIN)"),
            )
        )
        for f in FEATURES
    },
)


class PredictionResult(BaseModel):
    """Résultat renvoyé par le service de prédiction (format historique + champs RSD19)."""

    diagnosis: str = Field(..., description="'Bénin' ou 'Malin'")
    confidence: float = Field(..., description="Certitude de la classe prédite en % (ex : 94.2)")
    risk_level: str = Field(..., description="'Faible', 'Modéré' ou 'Élevé'")
    probability_malignant: float = Field(..., description="Probabilité de malignité (0.0 à 1.0)")
    explanation: str = Field(..., description="Synthèse des variables les plus influentes")
    disclaimer: str
    classe: str = Field(..., description="'benin' ou 'malin'")
    probabilite_malin: float = Field(..., description="Probabilité de malignité (0.0 à 1.0)")
    seuil_utilise: float = Field(..., description="Seuil de décision appliqué")
    version_modele: str
    variables_completees: List[str] = Field(
        default_factory=list, description="Variables absentes complétées par la médiane du TRAIN"
    )
    avertissement: Optional[str] = Field(default=None, description="Présent si plus de 10 variables manquent")


class ContributionSHAP(BaseModel):
    rang: int
    variable: str
    valeur: float
    contribution: float = Field(..., description="Valeur SHAP en log-odds de malignité")
    sens: str = Field(..., description="'augmente le risque' ou 'diminue le risque'")
    phrase_clinique: str
    completee: bool = Field(False, description="True si la valeur est la médiane du TRAIN (variable absente)")


class ExplainResponse(BaseModel):
    prediction: PredictionResult
    top_k: int
    valeur_de_base_logodds: float
    unite_contribution: str
    variables: List[ContributionSHAP]


class VariableInfo(BaseModel):
    nom: str
    mediane_train: float
    rang_shap: Optional[int] = None
    phrase_clinique: Optional[str] = None


class FeaturesResponse(BaseModel):
    seuil_utilise: float
    version_modele: str
    top_shap: List[str]
    variables: List[VariableInfo]


class PredictionRecord(BaseModel):
    """Modèle d'une prédiction persistée en base de données."""

    id: int
    created_at: datetime
    radius_mean: float
    area_worst: float
    radius_worst: float
    texture_mean: Optional[float] = None
    perimeter_mean: Optional[float] = None
    concavity_mean: Optional[float] = None
    diagnosis: str
    confidence: float
    risk_level: str
    notes: Optional[str] = None

    class Config:
        from_attributes = True


class HistoryResponse(BaseModel):
    """Format de réponse paginé ou listé pour l'historique."""

    items: List[PredictionRecord]
    total: int


class AnalyticsStats(BaseModel):
    """Statistiques globales sur l'ensemble des analyses enregistrées."""

    total_predictions: int
    benign_count: int
    malignant_count: int
    benign_percentage: float
    malignant_percentage: float
    average_confidence: float
    latest_prediction_date: Optional[datetime] = None
