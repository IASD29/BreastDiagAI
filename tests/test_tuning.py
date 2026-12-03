"""Tests du réglage des hyperparamètres (src/hyperparameter_tuning.py) en mode rapide.

La grille est réduite à 2 essais et les données sont synthétiques ; toutes les sorties vont dans
un dossier temporaire.
"""

import json

import joblib
import pandas as pd
import pytest

import hyperparameter_tuning as ht


@pytest.fixture
def mode_rapide(monkeypatch, resultats):
    grille = [
        {
            "model__solver": ["lbfgs"],
            "model__l1_ratio": [0.0],
            "model__C": [1.0],
            "model__class_weight": [None],
        },
        {
            "model__solver": ["saga"],
            "model__l1_ratio": [1.0],
            "model__C": [0.1],
            "model__class_weight": ["balanced"],
        },
    ]
    monkeypatch.setattr(ht, "param_grid", lambda: grille)
    monkeypatch.setattr(ht, "RESULTS", resultats)
    return resultats


def test_reglage_rapide_renvoie_un_modele(mode_rapide, csv_donnees, donnees):
    assert ht.main(["--data", str(csv_donnees), "--n-sub", "0", "--n-jobs", "1"]) == 0

    modele = joblib.load(mode_rapide / "models" / "tuned_model.joblib")
    proba = modele.predict_proba(donnees.drop(columns="diagnosis"))[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()

    out = mode_rapide / "tuning"
    with open(out / "best_params.json", encoding="utf-8") as f:
        best = json.load(f)
    assert best["n_configurations"] == 2
    assert best["meilleurs_parametres"]["penalite"] in {"l1", "l2"}
    assert len(pd.read_csv(out / "cv_results_tuning.csv")) == 2
    comp = pd.read_csv(out / "comparaison_avant_apres.csv")
    assert len(comp) == 4 and comp["recall"].between(0, 1).all()
    assert (out / "heatmap_C_penalty.png").is_file()


def test_grille_complete():
    """La vraie grille : 6 valeurs de C x 2 class_weight x (L2 + L1 + 3 elastic-net) = 60 essais."""
    n = sum(
        len(g["model__C"]) * len(g["model__class_weight"]) * len(g["model__l1_ratio"])
        for g in ht.param_grid()
    )
    assert n == 60


def test_refit_recall_departage():
    cv = {
        "mean_test_recall": [0.9, 1.0, 1.0],
        "mean_test_roc_auc": [0.99, 0.95, 0.97],
        "mean_test_f1": [0.9, 0.9, 0.9],
    }
    assert ht.refit_recall(cv) == 2  # recall max, puis meilleure ROC-AUC
