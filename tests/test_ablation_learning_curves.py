"""Tests de l'étude d'ablation (src/ablation_study.py) et des courbes d'apprentissage
(src/learning_curves.py) en mode rapide : petites données synthétiques, sorties dans un
dossier temporaire."""

import json

import numpy as np
import pandas as pd

import ablation_study as ab
import learning_curves as lc


def test_ablation_ecrit_ses_resultats(monkeypatch, resultats, csv_donnees):
    monkeypatch.setattr(ab, "RESULTS", resultats)
    assert ab.main(["--data", str(csv_donnees), "--n-jobs", "1"]) == 0

    out = resultats / "ablation"
    res = pd.read_csv(out / "ablation_results.csv").set_index("scenario")
    assert len(res) == 8
    assert res.loc["Toutes les variables", "n_variables"] == 40
    assert res.loc["Sans area_worst", "n_variables"] == 39
    assert res.loc["Seulement top 3 SHAP", "n_variables"] == 3
    for col in ["cv_recall_moyen", "test_recall", "wisconsin_recall", "test_roc_auc"]:
        assert res[col].between(0, 1).all()
    assert (out / "ablation_barplot.png").is_file()
    assert "area_worst" in (out / "conclusion.txt").read_text(encoding="utf-8")


def test_scenarios():
    toutes = [f"v{i}" for i in range(5)] + ["area_worst", "radius_mean"]
    top = ["area_worst", "v1", "v2", "v3", "v4"]
    sc = ab.scenarios(toutes, top)
    assert "area_worst" not in sc["Sans area_worst"]
    assert sc["Seulement top 3 SHAP"] == ["area_worst", "v1", "v2"]
    assert sc["Seulement variables communes Wisconsin"] == ["area_worst", "radius_mean"]


def test_courbes_d_apprentissage_rapides(monkeypatch, resultats, csv_donnees):
    monkeypatch.setattr(lc, "RESULTS", resultats)
    monkeypatch.setattr(lc, "TAILLES", np.array([0.5, 1.0]))
    monkeypatch.setattr(lc, "C_RANGE", np.array([0.1, 1.0, 10.0]))
    assert lc.main(["--data", str(csv_donnees), "--n-jobs", "1"]) == 0

    out = resultats / "learning_curves"
    courbes = pd.read_csv(out / "learning_curves.csv")
    assert len(courbes) == 2 * 2  # 2 tailles x 2 métriques (recall, ROC-AUC)
    assert courbes[["train_moyenne", "validation_moyenne"]].stack().between(0, 1).all()
    assert len(pd.read_csv(out / "validation_curve_C.csv")) == 3 * 2
    assert (out / "diagnostic.txt").read_text(encoding="utf-8").startswith("Diagnostic :")
    for fig in ["learning_curve_recall.png", "learning_curve_auc.png", "validation_curve_C.png"]:
        assert (out / fig).is_file()


def test_parametres_du_reglage_reutilises(monkeypatch, resultats):
    monkeypatch.setattr(lc, "RESULTS", resultats)
    assert lc.params_retenus()["C"] == 1.0  # pas de best_params.json : valeurs du dépôt
    (resultats / "tuning").mkdir()
    best = {"C": 0.01, "l1_ratio": 1.0, "solver": "saga", "class_weight": None, "penalite": "l1"}
    with open(resultats / "tuning" / "best_params.json", "w", encoding="utf-8") as f:
        json.dump({"meilleurs_parametres": best}, f)
    assert lc.params_retenus() == {"C": 0.01, "l1_ratio": 1.0, "solver": "saga", "class_weight": None}


def courbe(train, validation, debut=None):
    lignes = []
    for m in lc.METRIQUES:
        lignes.append(
            {
                "metrique": m,
                "n_exemples": 100,
                "train_moyenne": train,
                "validation_moyenne": debut if debut is not None else validation,
            }
        )
        lignes.append(
            {"metrique": m, "n_exemples": 1000, "train_moyenne": train, "validation_moyenne": validation}
        )
    return pd.DataFrame(lignes)


def test_diagnostic():
    assert "BONNE GÉNÉRALISATION" in lc.diagnostic(courbe(0.99, 0.985))
    assert "SUR-APPRENTISSAGE" in lc.diagnostic(courbe(1.0, 0.95))
    assert "SOUS-APPRENTISSAGE" in lc.diagnostic(courbe(0.7, 0.68))
    assert "profite encore" in lc.diagnostic(courbe(0.99, 0.985, debut=0.9))
