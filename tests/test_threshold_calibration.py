"""Tests du choix du seuil (src/threshold_analysis.py) et de la calibration (src/calibration.py).

Données synthétiques, vrai modèle du dépôt, sorties dans un dossier temporaire.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

import calibration
import threshold_analysis as ta


def test_seuil_recommande_entre_0_et_1(monkeypatch, resultats, csv_donnees):
    monkeypatch.setattr(ta, "RESULTS", resultats)
    assert ta.main(["--data", str(csv_donnees), "--n-jobs", "1"]) == 0

    out = resultats / "threshold"
    with open(out / "recommended_threshold.json", encoding="utf-8") as f:
        reco = json.load(f)
    assert 0 < reco["seuil_recommande"] < 1
    assert all(0 < s < 1 for s in reco["seuils_proposes"].values())
    assert reco["seuil_recommande"] == min(reco["seuils_proposes"].values())
    table = pd.read_csv(out / "threshold_table.csv")
    assert table["seuil"].between(0, 1).all() and table["recall"].between(0, 1).all()
    assert (out / "precision_recall_vs_threshold.png").is_file() and (out / "pr_curve_seuils.png").is_file()


def test_table_seuils_recall_decroissant():
    y = np.array([0, 0, 1, 1, 1, 0])
    proba = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.7])
    t = ta.table_seuils(y, proba, "essai")
    assert len(t) == 99
    assert (np.diff(t["recall"]) <= 0).all()  # monter le seuil ne peut que rater plus de cancers
    assert t.loc[np.isclose(t.seuil, 0.5), "faux_negatifs"].iloc[0] == 1


def test_calibration_probabilites_entre_0_et_1(monkeypatch, resultats, csv_donnees, donnees):
    monkeypatch.setattr(calibration, "RESULTS", resultats)
    assert calibration.main(["--data", str(csv_donnees), "--n-jobs", "1"]) == 0

    X = donnees.drop(columns="diagnosis")
    for methode in ["sigmoid", "isotonic"]:
        modele = joblib.load(resultats / "models" / f"calibrated_{methode}.joblib")
        proba = modele.predict_proba(X)[:, 1]
        assert ((proba >= 0) & (proba <= 1)).all()

    out = resultats / "calibration"
    met = pd.read_csv(out / "calibration_metrics.csv")
    assert len(met) == 6  # 3 modèles x 2 jeux (test interne, Wisconsin)
    assert met["brier"].between(0, 1).all() and met["ece_10_classes"].between(0, 1).all()
    assert len(list(out.glob("*.png"))) == 3


def test_ece():
    y = np.array([0, 0, 1, 1])
    assert calibration.ece(y, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert calibration.ece(y, np.array([1.0, 1.0, 0.0, 0.0])) == pytest.approx(1.0)
