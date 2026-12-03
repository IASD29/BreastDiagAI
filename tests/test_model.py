"""Tests de non-régression du modèle servi par l'API (results/models/best_model.joblib).

Le test de Recall a besoin du CSV nettoyé (non versionné, voir data/processed/README.md) : il est
ignoré (skip) si le fichier est introuvable. Chemin : variable BREASTDIAG_DATA, sinon
data/processed/breast_cancer_cleaned.csv.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score

import common

RACINE = Path(__file__).resolve().parents[1]
MODELE = RACINE / "results" / "models" / "best_model.joblib"
METRIQUES = RACINE / "results" / "models" / "test_metrics.json"
SEUIL = RACINE / "results" / "threshold" / "recommended_threshold.json"
PATIENTS = Path(__file__).resolve().parent / "data" / "patients_test.json"
TOLERANCE_RECALL = 0.02


@pytest.fixture(scope="module")
def modele():
    return joblib.load(MODELE)


@pytest.fixture(scope="module")
def patients():
    with open(PATIENTS, encoding="utf-8") as f:
        return pd.DataFrame([p["features"] for p in json.load(f)["patients"]])


def test_modele_se_charge(modele):
    assert hasattr(modele, "predict_proba")
    assert len(common.colonnes_modele(modele)) == 40


def test_predict_proba_entre_0_et_1_et_somme_a_1(modele, patients):
    proba = modele.predict_proba(patients)
    assert proba.shape == (len(patients), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_recall_sur_le_test_sans_regression(modele):
    if not common.DEFAULT_DATA.is_file():
        pytest.skip("CSV nettoyé introuvable : définir BREASTDIAG_DATA pour lancer ce test")
    _, X_test, _, y_test = common.load_split(common.DEFAULT_DATA)
    with open(METRIQUES, encoding="utf-8") as f:
        recall_attendu = json.load(f)["recall"]
    recall = recall_score(y_test, modele.predict(X_test))
    assert recall >= recall_attendu - TOLERANCE_RECALL


def test_seuil_recommande_entre_0_et_1():
    with open(SEUIL, encoding="utf-8") as f:
        seuil = json.load(f)["seuil_recommande"]
    assert 0 < seuil < 1
