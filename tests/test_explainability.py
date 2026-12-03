"""Cohérence des valeurs SHAP du modèle servi par l'API (best_model.joblib).

* Additivité : valeur de base + somme des valeurs SHAP = logit (log-odds) du modèle, à 1e-6 près.
  L'explainer est construit comme dans l'API (LinearExplainer, fond results/models/shap_background.csv).
* Le top 10 recalculé à partir des valeurs SHAP enregistrées (shap_values.csv) contient les mêmes
  variables que results/explainability/top_features.csv.
* Si le CSV nettoyé est disponible (BREASTDIAG_DATA), les valeurs SHAP des 10 000 patients sont
  recalculées et doivent redonner le même top 10.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import shap

import common

RACINE = Path(__file__).resolve().parents[1]
MODELE = RACINE / "results" / "models" / "best_model.joblib"
FOND = RACINE / "results" / "models" / "shap_background.csv"
SHAP_VALUES = RACINE / "results" / "explainability" / "shap_values.csv"
TOP_FEATURES = RACINE / "results" / "explainability" / "top_features.csv"
PATIENTS = Path(__file__).resolve().parent / "data" / "patients_test.json"
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def modele():
    pipe = joblib.load(MODELE)
    return pipe.named_steps["preprocess"], pipe.named_steps["model"], common.colonnes_modele(pipe)


@pytest.fixture(scope="module")
def explainer(modele):
    pre, clf, colonnes = modele
    fond = pre.transform(pd.read_csv(FOND)[colonnes].astype(np.float32)).astype(np.float64)
    return shap.LinearExplainer(clf, shap.maskers.Independent(fond, max_samples=len(fond)))


@pytest.fixture(scope="module")
def patients(modele):
    _, _, colonnes = modele
    with open(PATIENTS, encoding="utf-8") as f:
        lignes = [p["features"] for p in json.load(f)["patients"]]
    return pd.DataFrame(lignes)[colonnes].astype(np.float32)


@pytest.fixture(scope="module")
def top10_attendu():
    return list(pd.read_csv(TOP_FEATURES).sort_values("rang")["variable"])


def top10(valeurs_shap: pd.DataFrame) -> list[str]:
    return list(valeurs_shap.abs().mean().sort_values(ascending=False).index[:10])


def test_somme_shap_plus_base_egale_logit(modele, explainer, patients):
    """Calcul en float64 : en float32, l'arrondi sur des logits de l'ordre de 100 dépasse 1e-6."""
    pre, clf, _ = modele
    X_t = pre.transform(patients).astype(np.float64)
    valeurs = np.asarray(explainer.shap_values(X_t))
    base = float(np.ravel(explainer.expected_value)[-1])
    logit = clf.decision_function(X_t)
    assert np.abs(base + valeurs.sum(axis=1) - logit).max() < TOLERANCE


def test_logit_correspond_a_la_probabilite(modele, patients):
    pre, clf, _ = modele
    X_t = pre.transform(patients)
    proba = clf.predict_proba(X_t)[:, 1]
    assert np.allclose(1 / (1 + np.exp(-clf.decision_function(X_t))), proba, atol=1e-9)


def test_top10_coherent_avec_top_features(modele, top10_attendu):
    _, _, colonnes = modele
    valeurs = pd.read_csv(SHAP_VALUES, index_col="index_dataset")[colonnes]
    assert len(top10_attendu) == 10
    assert top10(valeurs) == top10_attendu


def test_top10_recalcule_sur_les_donnees(modele, explainer, top10_attendu):
    if not common.DEFAULT_DATA.is_file():
        pytest.skip("CSV nettoyé introuvable : définir BREASTDIAG_DATA pour lancer ce test")
    pre, _, colonnes = modele
    index = pd.read_csv(SHAP_VALUES, usecols=["index_dataset"])["index_dataset"]
    X = pd.read_csv(common.DEFAULT_DATA, usecols=colonnes).loc[index, colonnes].astype(np.float32)
    valeurs = pd.DataFrame(np.asarray(explainer.shap_values(pre.transform(X))), columns=colonnes)
    assert set(top10(valeurs)) == set(top10_attendu)
