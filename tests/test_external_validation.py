"""Tests de la validation externe (src/external_validation.py) sur un mini faux Wisconsin.

Le vrai modèle du dépôt est utilisé ; Wisconsin est remplacé par 60 patients synthétiques
(noms de colonnes sklearn), et les données internes par le petit CSV synthétique.
"""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import faire_donnees

import external_validation as ev

N_WISCONSIN = 60


@pytest.fixture
def faux_wisconsin(monkeypatch):
    df = faire_donnees(N_WISCONSIN, seed=1)
    vers_sklearn = {nous: sk for sk, nous in ev.CORRESPONDANCE.items()}
    X = df[list(vers_sklearn)].rename(columns=vers_sklearn)
    X["colonne inconnue"] = 0.0
    y = df["diagnosis"]
    monkeypatch.setattr(ev, "charger_wisconsin", lambda: (X, y))
    return X, y


def test_validation_externe_calcule_le_recall(faux_wisconsin, csv_donnees, tmp_path):
    out = tmp_path / "externe"
    code = ev.main(
        ["--data", str(csv_donnees), "--out", str(out), "--imputer-manquantes", "--n-bootstrap", "20"]
    )
    assert code == 0
    with open(out / "metrics_external.json", encoding="utf-8") as f:
        res = json.load(f)
    ext = res["externe_wisconsin"]
    assert 0 <= ext["recall"] <= 1
    assert ext["colonnes_imputees"] == [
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
    assert res["interne_recalcule"] is not None
    for fichier in ["comparison_internal_external.csv", "distribution_shift.csv", "colonnes_alignement.json"]:
        assert (out / fichier).is_file()
    assert len(list(out.glob("*.png"))) == 4


def test_arret_si_colonnes_manquantes_sans_option(faux_wisconsin, tmp_path):
    assert ev.main(["--out", str(tmp_path), "--n-bootstrap", "5"]) == 2
    with open(tmp_path / "colonnes_alignement.json", encoding="utf-8") as f:
        assert "colonne inconnue" in json.load(f)["en_trop"]


def test_modele_introuvable(tmp_path):
    assert ev.main(["--repo", str(tmp_path), "--out", str(tmp_path / "o")]) == 1


def test_metriques_et_bootstrap():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    proba = np.array([0.1, 0.2, 0.7, 0.8, 0.9, 0.4, 0.3, 0.6])
    m = ev.calculer_metriques(y, proba)
    assert m["recall"] == pytest.approx(0.75)
    ic = ev.bootstrap_ic(y, proba, n_boot=50)
    assert ic["recall_ic95"][0] <= m["recall"] <= ic["recall_ic95"][1]


def test_decalage_de_distribution():
    rng = np.random.default_rng(0)
    interne = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200)})
    externe = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(5, 1, 200)})
    ks = ev.decalage_distribution(interne, externe, ["a", "b"]).set_index("variable")
    assert ks.loc["b", "decalage_significatif_5pct"] and ks["p_value"].between(0, 1).all()
