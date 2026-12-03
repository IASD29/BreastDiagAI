"""Tests des fonctions partagées (src/common.py) : chargement, découpage, pipeline, métriques."""

import numpy as np
import pytest

import common


def test_chargement_types_et_cible(csv_donnees, donnees):
    X, y = common.load_data(csv_donnees)
    assert X.shape == (len(donnees), 40)
    assert "diagnosis" not in X.columns
    assert (X.dtypes == np.float32).all()
    assert set(y.unique()) == {0, 1}


def test_chargement_fichier_absent(tmp_path):
    with pytest.raises(SystemExit):
        common.load_data(tmp_path / "absent.csv")


def test_decoupage_identique_a_train_model(csv_donnees):
    X_train, X_test, y_train, y_test = common.load_split(csv_donnees)
    assert len(X_test) == pytest.approx(0.2 * (len(X_train) + len(X_test)), abs=1)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)
    # même graine = même découpage
    assert common.load_split(csv_donnees)[1].index.equals(X_test.index)


def test_sous_echantillon(donnees):
    X, y = donnees.drop(columns="diagnosis"), donnees["diagnosis"]
    Xs, ys = common.sous_echantillon(X, y, 100)
    assert len(Xs) == 100 and ys.mean() == pytest.approx(y.mean(), abs=0.02)
    assert common.sous_echantillon(X, y, None)[0] is X
    assert common.sous_echantillon(X, y, 10_000)[0] is X


def test_pipeline_entraine_et_colonnes(donnees):
    X, y = donnees.drop(columns="diagnosis"), donnees["diagnosis"]
    pipe = common.build_pipeline(list(X.columns), C=0.5, l1_ratio=1.0, solver="saga").fit(X, y)
    assert common.colonnes_modele(pipe) == list(X.columns)
    proba = pipe.predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    assert common.metriques(y, proba)["recall"] > 0.9


@pytest.mark.parametrize("l1_ratio, attendu", [(0, "l2"), (1, "l1"), (0.5, "elasticnet")])
def test_penalite(l1_ratio, attendu):
    assert common.penalite(l1_ratio) == attendu


def test_metriques_cas_connu():
    y = [0, 0, 1, 1]
    m = common.metriques(y, [0.1, 0.6, 0.4, 0.9])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["recall"] == m["precision"] == m["specificite"] == 0.5
    assert common.metriques(y, [0.1, 0.6, 0.4, 0.9], seuil=0.3)["recall"] == 1.0


def test_wisconsin_colonnes_alignees():
    X, y, manquantes = common.load_wisconsin(["area_worst", "radius_mean", "cell_density"])
    assert list(X.columns) == ["area_worst", "radius_mean", "cell_density"]
    assert manquantes == ["cell_density"] and X["cell_density"].isna().all()
    assert len(X) == 569 and y.sum() == 212  # 212 tumeurs malignes dans Wisconsin


def test_modele_et_fichiers_du_depot():
    pipe = common.load_best_model()
    assert len(common.colonnes_modele(pipe)) == 40
    assert list(common.load_top_features()["variable"][:1]) == ["area_worst"]
    assert 0 <= common.load_test_metrics()["recall"] <= 1
    with pytest.raises(SystemExit):
        common.load_best_model("absent.joblib")


def test_chemin_affiche_sans_chemin_personnel(tmp_path):
    assert common.chemin_affiche(common.ROOT / "results" / "x.csv") == "results/x.csv"
    assert not common.chemin_affiche(common.ROOT / "a.txt").startswith("/")


def test_save_fig(tmp_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    chemin = tmp_path / "sous" / "fig.png"
    common.save_fig(fig, chemin)
    assert chemin.is_file() and chemin.stat().st_size > 0
