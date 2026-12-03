"""
common.py
=========
Fonctions partagées par les scripts RSD19 (tâches 4 à 8) — Projet BreastDiagAI.

* Reproduction EXACTE du chargement et du split de ``src/train_model.py`` du dépôt :
  X en float32, y en int, ``train_test_split(test_size=0.20, stratify=y, random_state=42)``.
* Même pipeline imblearn que le dépôt :
  ColumnTransformer[SimpleImputer(médiane) + RobustScaler] -> SMOTE -> LogisticRegression.
  Le scaler, l'imputer et SMOTE sont DANS le pipeline : ils ne sont ajustés que sur les données
  d'entraînement de chaque fit (fold de CV ou TRAIN complet). SMOTE n'est jamais appliqué aux
  données de validation / test (imblearn ne l'utilise qu'au fit).
* Chargement de Wisconsin (sklearn) avec la même correspondance de colonnes que
  ``src/external_validation.py`` du dépôt (dictionnaire ``CORRESPONDANCE`` recopié à l'identique).

Chemins (aucun chemin personnel codé en dur) :
    BREASTDIAG_REPO  : dépôt BreastDiagAI (défaut : la racine elle-même si le script est dans le dépôt,
                       sinon ../../../BreastDiagAI relatif au livrable autonome)
    BREASTDIAG_DATA  : CSV nettoyé (défaut : <repo>/data/processed/breast_cancer_cleaned.csv, sinon
                       ../../fdd/breast_cancer_cleaned.csv relatif au livrable)
    MODEL_PATH       : modèle de référence (défaut : <repo>/results/models/best_model.joblib)
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.pipeline import Pipeline as ImbPipeline  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402

# ----------------------------------------------------------------------
# PARAMÈTRES IDENTIQUES À src/train_model.py
# ----------------------------------------------------------------------
TARGET_COL = "diagnosis"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5
DPI = 150

ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt, ou du livrable autonome RSD19
# Dans le dépôt, ROOT contient results/models/best_model.joblib ; le livrable autonome cherche le
# dépôt cloné à côté (../../../BreastDiagAI).
_DANS_DEPOT = (ROOT / "results" / "models" / "best_model.joblib").is_file()
REPO = Path(os.environ.get("BREASTDIAG_REPO", ROOT if _DANS_DEPOT else ROOT.parents[2] / "BreastDiagAI"))


def _donnees_par_defaut() -> Path:
    """BREASTDIAG_DATA, sinon <repo>/data/processed/..., sinon ../../fdd/... (livrable autonome)."""
    if os.environ.get("BREASTDIAG_DATA"):
        return Path(os.environ["BREASTDIAG_DATA"])
    candidats = [
        REPO / "data" / "processed" / "breast_cancer_cleaned.csv",
        ROOT.parents[1] / "fdd" / "breast_cancer_cleaned.csv",
    ]
    return next((c for c in candidats if c.is_file()), candidats[0])


DEFAULT_DATA = _donnees_par_defaut()
MODEL_PATH = Path(os.environ.get("MODEL_PATH", REPO / "results" / "models" / "best_model.joblib"))
TOP_FEATURES_PATH = REPO / "results" / "explainability" / "top_features.csv"
RESULTS = ROOT / "results"

# Variables en unités physiques (non centrées-réduites) dans le dataset interne.
# Les 6 premières existent aussi dans Wisconsin ; cell_density, nucleus_size et mitosis_rate sont
# propres au dataset Kaggle. tumor_border_irregularity (indice sans dimension dans [0 ; 1,4]) est
# exclue : ce n'est pas une mesure physique.
VARIABLES_PHYSIQUES = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "radius_worst",
    "area_worst",
    "cell_density",
    "nucleus_size",
    "mitosis_rate",
]

# Correspondance explicite nom sklearn -> nom du modèle (copie de src/external_validation.py)
_MESURES = {
    "radius": "radius",
    "texture": "texture",
    "perimeter": "perimeter",
    "area": "area",
    "smoothness": "smoothness",
    "compactness": "compactness",
    "concavity": "concavity",
    "concave points": "concave_points",
    "symmetry": "symmetry",
    "fractal dimension": "fractal_dimension",
}
CORRESPONDANCE: dict[str, str] = {}
for _sk, _nous in _MESURES.items():
    CORRESPONDANCE[f"mean {_sk}"] = f"{_nous}_mean"
    CORRESPONDANCE[f"{_sk} error"] = f"{_nous}_se"
    CORRESPONDANCE[f"worst {_sk}"] = f"{_nous}_worst"

# Les avertissements de convergence (saga sur petites valeurs de C) ne sont pas bloquants
warnings.filterwarnings("ignore", category=FutureWarning)


def chemin_affiche(p: str | Path) -> str:
    """Chemin relatif au livrable (jamais de chemin personnel dans les sorties)."""
    try:
        return os.path.relpath(Path(p).resolve(), ROOT)
    except ValueError:
        return Path(p).name


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------
# DONNÉES
# ----------------------------------------------------------------------
def load_data(path: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Charge le CSV nettoyé exactement comme load_data() de train_model.py."""
    path = Path(path) if path else DEFAULT_DATA
    if not path.is_file():
        sys.exit(
            f"Dataset introuvable : {chemin_affiche(path)} "
            "(option --data ou variable d'environnement BREASTDIAG_DATA)"
        )
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET_COL])
    num_cols = X.select_dtypes(include=[np.number]).columns
    X[num_cols] = X[num_cols].astype(np.float32)
    y = df[TARGET_COL].astype(int)
    log(f"Données : {X.shape[0]:,} lignes x {X.shape[1]} variables | malins = {y.mean():.2%}")
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    """Split identique à split_data() de train_model.py (avant tout prétraitement)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    log(f"TRAIN : {X_train.shape} | TEST : {X_test.shape}")
    return X_train, X_test, y_train, y_test


def load_split(path: str | Path | None = None):
    X, y = load_data(path)
    return split_data(X, y)


def sous_echantillon(X: pd.DataFrame, y: pd.Series, n: int | None, seed: int = RANDOM_STATE):
    """Sous-échantillon stratifié du TRAIN (n lignes) ; renvoie tout si n est None ou >= len(X)."""
    if not n or n >= len(X):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys


# ----------------------------------------------------------------------
# PIPELINE (identique au dépôt, hyperparamètres de la régression logistique réglables)
# ----------------------------------------------------------------------
def build_preprocessor(colonnes: list[str]) -> ColumnTransformer:
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])
    return ColumnTransformer(
        [("num", num, list(colonnes))], remainder="drop", verbose_feature_names_out=False
    )


def build_pipeline(
    colonnes: list[str],
    C: float = 1.0,
    l1_ratio: float = 0.0,
    solver: str = "lbfgs",
    class_weight="balanced",
    max_iter: int = 1000,
) -> ImbPipeline:
    """Prétraitement -> SMOTE -> LogisticRegression.

    Valeurs par défaut = modèle du dépôt (C=1, pénalité L2, lbfgs, class_weight='balanced').
    Dans scikit-learn >= 1.8 le paramètre ``penalty`` est déprécié : la pénalité est codée par
    ``l1_ratio`` (0 = L2, 1 = L1, entre les deux = elastic-net).
    """
    return ImbPipeline(
        [
            ("preprocess", build_preprocessor(colonnes)),
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            (
                "model",
                LogisticRegression(
                    C=C,
                    l1_ratio=l1_ratio,
                    solver=solver,
                    class_weight=class_weight,
                    max_iter=max_iter,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def penalite(l1_ratio: float) -> str:
    return "l2" if l1_ratio == 0 else ("l1" if l1_ratio == 1 else "elasticnet")


def load_best_model(path: str | Path | None = None):
    path = Path(path) if path else MODEL_PATH
    if not path.is_file():
        sys.exit(f"Modèle introuvable : {chemin_affiche(path)} (variable MODEL_PATH)")
    pipe = joblib.load(path)
    log(f"Modèle de référence chargé : best_model.joblib ({type(pipe.named_steps['model']).__name__})")
    return pipe


def colonnes_modele(pipe) -> list[str]:
    return list(pipe.named_steps["preprocess"].get_feature_names_out())


def load_top_features() -> pd.DataFrame:
    return pd.read_csv(TOP_FEATURES_PATH)


def load_test_metrics() -> dict:
    with open(REPO / "results" / "models" / "test_metrics.json", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------
# WISCONSIN
# ----------------------------------------------------------------------
def load_wisconsin(colonnes: list[str] | None = None):
    """Wisconsin (sklearn) avec cible ré-encodée (1 = malin) et colonnes renommées.

    Si ``colonnes`` est donné, les colonnes absentes de Wisconsin sont ajoutées à NaN : elles
    seront remplacées par la médiane du TRAIN par le SimpleImputer du pipeline (même stratégie
    que ``external_validation.py --imputer-manquantes``). Retourne (X, y, colonnes_imputées).
    """
    ds = load_breast_cancer(as_frame=True)
    assert list(ds.target_names) == ["malignant", "benign"]
    X = ds.data.rename(columns=CORRESPONDANCE)
    y = (1 - ds.target).astype(int).rename(TARGET_COL)
    manquantes: list[str] = []
    if colonnes is not None:
        manquantes = [c for c in colonnes if c not in X.columns]
        for c in manquantes:
            X[c] = np.nan
        X = X[list(colonnes)]
    return X.astype(np.float32), y, manquantes


# ----------------------------------------------------------------------
# MÉTRIQUES
# ----------------------------------------------------------------------
def metriques(y, proba, seuil: float = 0.5) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(proba) >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "specificite": tn / (tn + fp) if tn + fp else float("nan"),
        "accuracy": accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "brier": brier_score_loss(y, proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_fig(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  -> {chemin_affiche(path)}")
