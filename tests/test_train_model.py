"""Tests de l'entraînement (src/train_model.py) sur un petit jeu synthétique.

Mode rapide : 2 modèles légers au lieu des 5 du benchmark ; sorties dans un dossier temporaire.
"""

import json
import sys

import joblib
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import train_model as tm


@pytest.fixture
def modeles_rapides(monkeypatch):
    modeles = {
        "Régression Logistique": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Arbre de Décision": DecisionTreeClassifier(max_depth=3, random_state=0),
    }
    monkeypatch.setattr(tm, "get_models", lambda: dict(modeles))
    return modeles


def test_entrainement_ecrit_un_joblib_rechargeable(
    modeles_rapides, csv_donnees, donnees, tmp_path, monkeypatch
):
    out = tmp_path / "models"
    monkeypatch.setattr(
        sys, "argv", ["train_model.py", "--input", str(csv_donnees), "--output-dir", str(out)]
    )
    tm.main()

    modele = joblib.load(out / "best_model.joblib")
    X = donnees.drop(columns="diagnosis")
    pred = modele.predict(X)
    assert len(pred) == len(X) and set(pred) <= {0, 1}
    assert (pred == donnees["diagnosis"]).mean() > 0.9

    with open(out / "test_metrics.json", encoding="utf-8") as f:
        metriques = json.load(f)
    assert metriques["modele"] in modeles_rapides
    assert 0 <= metriques["recall"] <= 1
    assert (out / "cv_results.csv").is_file()


def test_les_5_modeles_du_benchmark():
    assert set(tm.get_models()) == {
        "Régression Logistique",
        "Arbre de Décision",
        "Random Forest",
        "XGBoost",
        "AdaBoost",
    }


def test_classement_par_recall(modeles_rapides, donnees):
    X, y = donnees.drop(columns="diagnosis"), donnees["diagnosis"]
    res = tm.run_cross_validation(X, y)
    assert list(res.columns[:3]) == ["modele", "recall_moyen", "recall_std"]
    assert res["recall_moyen"].is_monotonic_decreasing
    assert tm.select_best_model(res) == res.iloc[0]["modele"]


def test_avertissement_si_scores_trop_eleves(donnees, caplog):
    X, y = donnees.drop(columns="diagnosis"), donnees["diagnosis"]
    with caplog.at_level("WARNING"):
        tm.warn_if_scores_too_high({"recall": 1.0, "roc_auc": 1.0}, X, y)
    assert "area_worst" in caplog.text
    caplog.clear()
    tm.warn_if_scores_too_high({"recall": 0.8, "roc_auc": 0.9}, X, y)
    assert caplog.text == ""


def test_fichier_introuvable_ou_sans_cible(tmp_path, donnees):
    with pytest.raises(SystemExit):
        tm.load_data(tmp_path / "absent.csv")
    chemin = tmp_path / "sans_cible.csv"
    donnees.drop(columns="diagnosis").to_csv(chemin, index=False)
    with pytest.raises(SystemExit):
        tm.load_data(chemin)
