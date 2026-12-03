"""Tests de l'export des fichiers de l'API (src/export_api_assets.py).

Les deux fichiers sont écrits dans un dossier temporaire : le vrai fond SHAP et le vrai
tests/data/patients_test.json ne sont pas modifiés.
"""

import json

import numpy as np
import pandas as pd
import pytest

import export_api_assets as ex
from common import load_best_model


def distance_min(a, b):
    """Pour chaque ligne de a, distance à la ligne la plus proche de b."""
    a, b = a.to_numpy(np.float64), b.to_numpy(np.float64)
    return np.abs(a[:, None, :] - b[None, :, :]).max(axis=2).min(axis=1)


@pytest.fixture
def export(monkeypatch, resultats, tmp_path, csv_donnees):
    monkeypatch.setattr(ex, "RESULTS", resultats)
    monkeypatch.setattr(ex, "ROOT", tmp_path)
    assert ex.main(["--data", str(csv_donnees)]) == 0
    with open(tmp_path / "tests" / "data" / "patients_test.json", encoding="utf-8") as f:
        patients = json.load(f)["patients"]
    return pd.read_csv(resultats / "models" / "shap_background.csv"), patients


def test_fond_shap_150_lignes_du_train(export, csv_donnees):
    import common

    fond, _ = export
    X_train, X_test, _, _ = common.load_split(csv_donnees)
    assert fond.shape == (150, 40)
    assert list(fond.columns) == list(X_train.columns)
    # chaque ligne du fond vient du TRAIN, jamais du TEST
    assert distance_min(fond, X_train).max() < 1e-3
    assert distance_min(fond, X_test).min() > 1e-3


def test_patients_de_test_3_benins_3_malins(export):
    _, patients = export
    assert [p["classe_reelle"] for p in patients] == ["benin"] * 3 + ["malin"] * 3
    assert len({p["index_dataset"] for p in patients}) == 6
    assert all(len(p["features"]) == 40 for p in patients)


def test_probabilites_calculees_par_le_modele(export):
    _, patients = export
    modele = load_best_model()
    X = pd.DataFrame([p["features"] for p in patients]).astype(np.float32)
    attendu = modele.predict_proba(X)[:, 1]
    assert np.allclose([p["proba_malin_best_model"] for p in patients], attendu, atol=1e-6)
    assert all(0 <= p["proba_malin_best_model"] <= 1 for p in patients)
