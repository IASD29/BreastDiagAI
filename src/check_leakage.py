"""
check_leakage.py
================
Contrôles de fuite de données (data leakage) — Projet BreastDiagAI (tâche IASD19)

Contrôles effectués, sans entraîner de modèle :
    1. Noms de colonnes suspects (id, index, diagnostic, label, target...).
    2. Colonnes trahissant la cible : corrélation |r| Pearson/Spearman avec y,
       AUC univariée (une seule feature utilisée comme score), colonnes constantes
       par classe ou à valeurs disjointes entre classes.
    3. Doublons : exacts dans le dataset, exacts entre train et test (même split
       que train_model.py), et lignes identiques en X avec des cibles différentes.
    4. (optionnel, --model) Le préprocesseur du modèle exporté a bien été ajusté
       sur le TRAIN : centre/échelle du RobustScaler = médiane/IQR du train,
       et SMOTE n'est pas appliqué à la prédiction.

Usage :
    python src/check_leakage.py --input data/processed/breast_cancer_cleaned.csv \
        [--model results/models/best_model.joblib]
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

TARGET_COL = "diagnosis"
RANDOM_STATE = 42
TEST_SIZE = 0.20
SUSPECT_NAME = re.compile(
    r"(^id$|_id$|^id_|index|unnamed|diag|label|target|class|malign|benign|outcome)", re.I
)


def load(path):
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET_COL]).astype(np.float32)
    y = df[TARGET_COL].astype(int)
    return X, y


def check_columns(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    print("=== 1. NOMS DE COLONNES SUSPECTS ===")
    suspects = [c for c in X.columns if SUSPECT_NAME.search(c)]
    print("  Colonnes suspectes :", suspects or "aucune")

    print("\n=== 2. LIEN DE CHAQUE FEATURE AVEC LA CIBLE ===")
    rows = []
    yv = y.values
    for c in X.columns:
        x = X[c].values.astype(np.float64)
        auc = roc_auc_score(yv, x)
        g0, g1 = x[yv == 0], x[yv == 1]
        rows.append(
            {
                "feature": c,
                "pearson_r": np.corrcoef(x, yv)[0, 1],
                "spearman_r": pd.Series(x).corr(pd.Series(yv), method="spearman"),
                "auc_univariee": max(auc, 1 - auc),
                "n_valeurs_uniques": int(pd.Series(x).nunique()),
                # chevauchement des plages de valeurs entre classes (0 = disjointes = fuite évidente)
                "classes_disjointes": bool(g0.max() < g1.min() or g1.max() < g0.min()),
            }
        )
    res = pd.DataFrame(rows).sort_values("auc_univariee", ascending=False).reset_index(drop=True)
    print(res.head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        f"  Max |Pearson r| = {res.pearson_r.abs().max():.4f} | "
        f"Max |Spearman r| = {res.spearman_r.abs().max():.4f}"
    )
    print(f"  Max AUC univariée = {res.auc_univariee.max():.4f} ({res.iloc[0].feature})")
    print(f"  Features à classes disjointes : {int(res.classes_disjointes.sum())}")
    print(f"  Features avec |r| > 0.95 : {int((res.pearson_r.abs() > 0.95).sum())}")
    return res


def check_duplicates(X: pd.DataFrame, y: pd.Series) -> dict:
    print("\n=== 3. DOUBLONS ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    h_all = pd.util.hash_pandas_object(X, index=False)
    h_tr = set(pd.util.hash_pandas_object(X_train, index=False).values)
    h_te = pd.util.hash_pandas_object(X_test, index=False).values
    dup_dataset = int(h_all.duplicated().sum())
    dup_train_test = int(sum(h in h_tr for h in h_te))
    # mêmes features, cibles différentes
    conflict = int(pd.DataFrame({"h": h_all.values, "y": y.values}).groupby("h")["y"].nunique().gt(1).sum())
    # quasi-doublons : features arrondies à 3 décimales
    Xr_tr = set(pd.util.hash_pandas_object(X_train.round(3), index=False).values)
    near = int(sum(h in Xr_tr for h in pd.util.hash_pandas_object(X_test.round(3), index=False).values))
    print(f"  Doublons exacts (X) dans le dataset complet : {dup_dataset}")
    print(f"  Lignes du TEST présentes à l'identique dans le TRAIN : {dup_train_test}")
    print(f"  Lignes du TEST identiques à une ligne du TRAIN (arrondi 3 décimales) : {near}")
    print(f"  Groupes de X identiques avec des cibles différentes : {conflict}")
    print(f"  Index communs train/test : {len(set(X_train.index) & set(X_test.index))}")
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "doublons_dataset": dup_dataset,
        "doublons_train_test": dup_train_test,
        "quasi_doublons_train_test": near,
        "conflits_cible": conflict,
    }


def check_model(model_path: str, X_train: pd.DataFrame, X_test: pd.DataFrame, X_full: pd.DataFrame) -> None:
    import joblib

    print("\n=== 4. PRÉPROCESSEUR ET SMOTE DU MODÈLE EXPORTÉ ===")
    pipe = joblib.load(model_path)
    print("  Étapes :", [n for n, _ in pipe.steps])
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["scaler"]
    med_tr = X_train.median().values
    med_full = X_full.median().values
    iqr_tr = (X_train.quantile(0.75) - X_train.quantile(0.25)).values
    print(f"  max |center_ - médiane(TRAIN)| = {np.abs(scaler.center_ - med_tr).max():.2e}")
    print(f"  max |center_ - médiane(DATASET COMPLET)| = {np.abs(scaler.center_ - med_full).max():.2e}")
    print(f"  max |scale_ - IQR(TRAIN)| = {np.abs(scaler.scale_ - iqr_tr).max():.2e}")
    # SMOTE ne doit pas intervenir en prédiction : autant de prédictions que de lignes
    n_pred = len(pipe.predict(X_test))
    print(
        f"  Prédictions sur TEST : {n_pred} pour {len(X_test)} lignes "
        f"(SMOTE non appliqué en prédiction : {n_pred == len(X_test)})"
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/processed/breast_cancer_cleaned.csv")
    p.add_argument("--model", default=None)
    a = p.parse_args(argv)
    X, y = load(a.input)
    print(f"Dataset : {X.shape[0]:,} x {X.shape[1]} | colonnes : {list(X.columns)}\n")
    check_columns(X, y)
    parts = check_duplicates(X, y)
    if a.model:
        check_model(a.model, parts["X_train"], parts["X_test"], X)


if __name__ == "__main__":
    main()
