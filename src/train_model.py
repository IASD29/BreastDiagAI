"""
train_model.py
==============
Benchmark de modèles de classification — Projet BreastDiagAI (Groupe IASD29)

Démarche (sans fuite de données / data leakage) :
    1. Chargement du dataset nettoyé (breast_cancer_cleaned.csv)
    2. Séparation X / y puis split train/test STRATIFIÉ (80/20) AVANT tout
       prétraitement : le jeu de test n'est jamais vu pendant l'apprentissage.
    3. Pipeline imblearn par modèle :
           ColumnTransformer (SimpleImputer médiane + RobustScaler)
           -> SMOTE (sur-échantillonnage de la classe minoritaire)
           -> classifieur
       Tout est ajusté (fit) uniquement sur la partie d'entraînement de chaque
       fold : le scaler et SMOTE ne voient jamais le fold de validation, et
       SMOTE n'est jamais appliqué aux données de validation/test.
    4. class_weight='balanced' lorsque le modèle le permet (LogReg, Arbre,
       Random Forest, arbres de base d'AdaBoost).
    5. Validation croisée StratifiedKFold (5 folds) sur le TRAIN, métrique
       principale = Recall (classe 1 = malin), avec ROC-AUC, précision et F1.
    6. Sélection du meilleur modèle : Recall moyen le plus élevé, ROC-AUC
       moyen en départage.
    7. Ré-entraînement du meilleur pipeline sur tout le TRAIN, évaluation
       finale unique sur le TEST.
    8. Export : results/models/best_model.joblib (+ résultats CV et métriques test).

Usage (depuis la racine du dépôt) :
    python src/train_model.py --input data/processed/breast_cancer_cleaned.csv

Auteur : Groupe IASD29 — Projet BreastDiagAI (tâche IASD19)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

TARGET_COL = "diagnosis"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLDS = 5
PRIMARY_METRIC = "recall"
SCORING = {
    "recall": "recall",
    "roc_auc": "roc_auc",
    "precision": "precision",
    "f1": "f1",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train_model")


# ----------------------------------------------------------------------
# 1. DONNÉES
# ----------------------------------------------------------------------
def load_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Charge le dataset nettoyé et sépare X (features) / y (diagnosis)."""
    path = Path(path)
    if not path.exists():
        logger.error(f"Fichier introuvable : {path.resolve()}")
        logger.error("Voir data/processed/README.md pour régénérer breast_cancer_cleaned.csv")
        sys.exit(1)
    logger.info(f"Chargement de {path} ...")
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        logger.error(f"Colonne cible '{TARGET_COL}' absente du fichier.")
        sys.exit(1)
    X = df.drop(columns=[TARGET_COL])
    # float32 : divise la mémoire par deux (500 000 x 40), sans impact sur les modèles.
    num_cols = X.select_dtypes(include=[np.number]).columns
    X[num_cols] = X[num_cols].astype(np.float32)
    y = df[TARGET_COL].astype(int)
    logger.info(f"X : {X.shape[0]:,} lignes x {X.shape[1]} features | y : {y.shape[0]:,}")
    dist = y.value_counts().sort_index()
    for cls, n in dist.items():
        logger.info(f"  classe {cls} : {n:,} ({n / len(y):.2%})")
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    """Split train/test stratifié AVANT tout prétraitement (anti data leakage)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    logger.info(f"TRAIN : {X_train.shape} | TEST : {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------
# 2. PIPELINES
# ----------------------------------------------------------------------
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Imputation médiane + RobustScaler sur toutes les colonnes numériques."""
    numerical_cols = list(X.select_dtypes(include=[np.number]).columns)
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", num_pipeline, numerical_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_models() -> dict:
    """Les 5 modèles du benchmark (class_weight='balanced' quand disponible)."""
    return {
        "Régression Logistique": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Arbre de Décision": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=12,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            max_depth=20,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        # XGBoost n'a pas de class_weight : l'équivalent est scale_pos_weight.
        # Après SMOTE les classes sont à 50/50, donc scale_pos_weight = 1 (défaut).
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        # AdaBoost n'a pas de class_weight : il est porté par l'arbre de base.
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, class_weight="balanced"),
            n_estimators=200,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        ),
    }


def build_pipeline(X: pd.DataFrame, model) -> ImbPipeline:
    """Prétraitement -> SMOTE -> modèle. SMOTE n'agit qu'au moment du fit."""
    return ImbPipeline(
        steps=[
            ("preprocess", build_preprocessor(X)),
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
            ("model", model),
        ]
    )


# ----------------------------------------------------------------------
# 3. VALIDATION CROISÉE
# ----------------------------------------------------------------------
def run_cross_validation(X_train, y_train, models: dict | None = None) -> pd.DataFrame:
    """StratifiedKFold(5) sur le TRAIN pour chaque modèle. Retourne un tableau récapitulatif."""
    models = models or get_models()
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models.items():
        logger.info(f"=== CV {N_FOLDS} folds : {name} ===")
        t0 = time.time()
        scores = cross_validate(
            build_pipeline(X_train, model),
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
        )
        elapsed = time.time() - t0
        row = {"modele": name}
        for m in SCORING:
            row[f"{m}_moyen"] = scores[f"test_{m}"].mean()
            row[f"{m}_std"] = scores[f"test_{m}"].std()
        row["temps_s"] = elapsed
        rows.append(row)
        logger.info(
            f"  Recall={row['recall_moyen']:.4f} (±{row['recall_std']:.4f}) | "
            f"ROC-AUC={row['roc_auc_moyen']:.4f} | Précision={row['precision_moyen']:.4f} | "
            f"F1={row['f1_moyen']:.4f} | {elapsed:.0f}s"
        )
    results = pd.DataFrame(rows)
    # Classement : Recall décroissant, ROC-AUC en départage
    results = results.sort_values(by=["recall_moyen", "roc_auc_moyen"], ascending=False).reset_index(
        drop=True
    )
    return results


def select_best_model(results: pd.DataFrame) -> str:
    best = results.iloc[0]["modele"]
    logger.info(f">>> Meilleur modèle (Recall, puis ROC-AUC) : {best}")
    return best


# ----------------------------------------------------------------------
# 4. ÉVALUATION FINALE SUR LE TEST
# ----------------------------------------------------------------------
def fit_and_evaluate(name, X_train, y_train, X_test, y_test):
    """Ré-entraîne le meilleur pipeline sur tout le TRAIN puis l'évalue une seule fois sur le TEST."""
    pipeline = build_pipeline(X_train, get_models()[name])
    logger.info(f"Entraînement final de '{name}' sur tout le TRAIN ...")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "modele": name,
        "recall": recall_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    logger.info("=== ÉVALUATION FINALE SUR LE TEST ===")
    for k in ["recall", "roc_auc", "precision", "f1", "accuracy"]:
        logger.info(f"  {k:9s} : {metrics[k]:.4f}")
    logger.info(f"  matrice de confusion [[TN, FP], [FN, TP]] : {metrics['confusion_matrix']}")
    logger.info(
        "\n" + classification_report(y_test, y_pred, target_names=["Bénin (0)", "Malin (1)"], digits=4)
    )
    return pipeline, metrics


def warn_if_scores_too_high(
    metrics: dict, X_train: pd.DataFrame, y_train: pd.Series, threshold: float = 0.99
) -> None:
    """Signale dans le log des scores anormalement élevés et leur cause probable.

    N'entraîne aucun modèle et ne modifie aucun résultat : calcule seulement l'AUC
    de chaque feature prise seule (sur le TRAIN) pour repérer une variable qui
    sépare presque parfaitement les classes.
    """
    if metrics["roc_auc"] < threshold and metrics["recall"] < threshold:
        return
    aucs = {}
    for c in X_train.columns:
        a = roc_auc_score(y_train, X_train[c].values)
        aucs[c] = max(a, 1 - a)
    top, top_auc = max(aucs.items(), key=lambda kv: kv[1])
    logger.warning("=== AVERTISSEMENT : SCORES TRÈS ÉLEVÉS (>= %.2f) ===", threshold)
    logger.warning("  Recall test = %.4f | ROC-AUC test = %.6f", metrics["recall"], metrics["roc_auc"])
    logger.warning(
        "  Feature la plus séparatrice seule : '%s' (AUC univariée = %.6f sur le TRAIN)", top, top_auc
    )
    logger.warning("  Des scores proches de 1 doivent faire vérifier l'absence de fuite de données :")
    logger.warning(
        "  lancer  python src/check_leakage.py --input <csv> --model results/models/best_model.joblib"
    )
    logger.warning("  Si aucune fuite n'est trouvée, la cause est le dataset lui-même (classes presque")
    logger.warning("  séparables par une seule variable, dataset vraisemblablement synthétique).")
    logger.warning("  Projet académique : résultat acceptable s'il est expliqué ; il ne garantit pas")
    logger.warning("  les mêmes performances sur de vraies données cliniques (voir notebook 03, section 11).")


def export(pipeline, results: pd.DataFrame, metrics: dict, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "best_model.joblib"
    joblib.dump(pipeline, model_path)
    results.to_csv(out / "cv_results.csv", index=False)
    with open(out / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"Modèle exporté : {model_path} ({model_path.stat().st_size / 1024:.0f} Ko)")
    logger.info(f"Résultats CV : {out / 'cv_results.csv'} | Métriques test : {out / 'test_metrics.json'}")
    return model_path


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark de 5 modèles + SMOTE (BreastDiagAI)")
    parser.add_argument(
        "--input", default="data/processed/breast_cancer_cleaned.csv", help="Chemin du dataset nettoyé"
    )
    parser.add_argument(
        "--output-dir", default="results/models", help="Dossier de sortie du modèle et des résultats"
    )
    args = parser.parse_args()

    t0 = time.time()
    X, y = load_data(args.input)
    X_train, X_test, y_train, y_test = split_data(X, y)
    del X, y

    results = run_cross_validation(X_train, y_train)
    logger.info("=== TABLEAU RÉCAPITULATIF (CV 5 folds, TRAIN) ===")
    logger.info("\n" + results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best_name = select_best_model(results)
    pipeline, metrics = fit_and_evaluate(best_name, X_train, y_train, X_test, y_test)
    warn_if_scores_too_high(metrics, X_train, y_train)
    export(pipeline, results, metrics, args.output_dir)
    logger.info(f"=== TERMINÉ en {(time.time() - t0) / 60:.1f} min ===")


if __name__ == "__main__":
    main()
