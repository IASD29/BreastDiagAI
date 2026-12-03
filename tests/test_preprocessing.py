"""Tests du prétraitement (src/preprocessing.py).

Les tests n'utilisent pas le gros CSV (non versionné) : ils construisent un petit jeu de données
synthétique avec les 40 variables du modèle, des valeurs manquantes et la proportion réelle
65 % bénin / 35 % malin.
"""

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATIENTS = Path(__file__).resolve().parent / "data" / "patients_test.json"
N_LIGNES = 2_000
PART_MALINS = 0.35


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    """Importe preprocessing depuis un dossier temporaire : son journal (preprocessing.log, créé à
    l'import) ne doit pas écraser celui du dépôt."""
    dossier = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("preprocessing"))
    try:
        return importlib.import_module("preprocessing")
    finally:
        os.chdir(dossier)


@pytest.fixture(scope="module")
def colonnes():
    with open(PATIENTS, encoding="utf-8") as f:
        return list(json.load(f)["patients"][0]["features"])


@pytest.fixture(scope="module")
def df(colonnes):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(N_LIGNES, len(colonnes))), columns=colonnes)
    X = X.mask(rng.random(X.shape) < 0.05)  # 5 % de valeurs manquantes
    y = np.zeros(N_LIGNES, dtype=int)
    y[: int(N_LIGNES * PART_MALINS)] = 1
    X["diagnosis"] = rng.permutation(y)
    return X


@pytest.fixture(scope="module")
def decoupage(prep, df):
    X, y = prep.separate_features_target(df)
    return prep.split_train_test(X, y)


@pytest.fixture(scope="module")
def pretraite(prep, decoupage):
    X_train, X_test, _, _ = decoupage
    preprocessor, num_cols, cat_cols = prep.build_preprocessing_pipeline(X_train)
    X_train_clean, X_test_clean, _ = prep.apply_preprocessing(
        preprocessor, X_train, X_test, num_cols, cat_cols
    )
    return X_train_clean, X_test_clean


def test_sortie_contient_les_40_colonnes(pretraite, colonnes):
    assert len(colonnes) == 40
    for X in pretraite:
        assert list(X.columns) == colonnes


def test_aucune_valeur_manquante_apres_pretraitement(df, pretraite):
    assert df.drop(columns="diagnosis").isna().sum().sum() > 0  # il y en avait avant
    for X in pretraite:
        assert X.isna().sum().sum() == 0


def test_aucun_patient_dans_train_et_test(df, decoupage):
    X_train, X_test, _, _ = decoupage
    assert set(X_train.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_test) == len(df)
    assert len(X_test) == pytest.approx(0.20 * len(df), abs=1)


def test_proportion_benin_malin_conservee(df, decoupage):
    _, _, y_train, y_test = decoupage
    part = df["diagnosis"].mean()
    assert y_train.mean() == pytest.approx(part, abs=0.005)
    assert y_test.mean() == pytest.approx(part, abs=0.005)


def test_meme_graine_meme_decoupage(prep, df):
    X, y = prep.separate_features_target(df)
    premier = prep.split_train_test(X, y, random_state=42)
    second = prep.split_train_test(X, y, random_state=42)
    autre = prep.split_train_test(X, y, random_state=7)
    for a, b in zip(premier, second, strict=True):
        assert a.index.equals(b.index)
    assert not premier[1].index.equals(autre[1].index)


def test_scaler_ajuste_sur_le_train_uniquement(pretraite):
    """Après RobustScaler ajusté sur le TRAIN, la médiane du TRAIN vaut 0 (pas forcément celle du TEST)."""
    X_train_clean, _ = pretraite
    assert np.allclose(X_train_clean.median(), 0, atol=0.05)
