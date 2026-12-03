"""Tests de l'analyse exploratoire (src/exploratory_analysis.py et src/statistical_tests.py)."""

import numpy as np
import pandas as pd
import pytest

import statistical_tests as st


@pytest.fixture
def eda(importer_isole, tmp_path, monkeypatch):
    module = importer_isole("exploratory_analysis")
    monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path / "eda")
    return module


def test_stats_by_group_produit(eda, csv_donnees, tmp_path):
    eda.main(str(csv_donnees))
    stats = pd.read_csv(tmp_path / "eda" / "stats_by_group.csv", index_col=[0, 1])
    assert list(stats.columns) == ["Bénin (0)", "Malin (1)"]
    assert len(stats) == 40 * 4  # moyenne, écart-type, min, max pour chaque variable
    assert stats.loc[("area_worst", "mean"), "Malin (1)"] > stats.loc[("area_worst", "mean"), "Bénin (0)"]


def test_eda_fichier_introuvable(eda, tmp_path):
    with pytest.raises(SystemExit):
        eda.load_data(str(tmp_path / "absent.csv"))


def p_values_valides(res):
    return res["p_value"].between(0, 1).all() and not res["p_value"].isna().any()


def test_shapiro_p_values_entre_0_et_1(donnees):
    res = st.shapiro_wilk(donnees, sample_size=100)
    assert len(res) == 40 and p_values_valides(res)
    assert not res.set_index("feature").loc["area_worst", "is_normal"]  # deux groupes mélangés


def test_mann_whitney_detecte_la_variable_discriminante(donnees):
    res = st.mann_whitney_u(donnees)
    assert len(res) == 40 and p_values_valides(res)
    assert res.iloc[0]["feature"] in {"area_worst", "radius_worst"}
    assert res["rank_biserial_r"].between(-1, 1).all()


def test_anova_kruskal(donnees):
    res = st.anova_kruskal(donnees, cols=["area_worst", "radius_mean"])
    assert p_values_valides(res)
    assert set(res["test_used"]) <= {"ANOVA (F)", "Kruskal-Wallis (H)"}
    assert res.set_index("feature").loc["area_worst", "significant"]


def test_chi2_independance(donnees):
    df = donnees.assign(taille=np.where(donnees["area_worst"] > 1000, "grande", "petite"))
    res = st.chi2_independence(df)
    assert list(res["feature"]) == ["taille"] and p_values_valides(res)
    assert 0 <= res.loc[0, "cramers_v"] <= 1
    assert st.chi2_independence(donnees).empty  # aucune variable catégorielle


def test_colonnes_inconnues_refusees(donnees):
    with pytest.raises(ValueError):
        st.mann_whitney_u(donnees, cols=["inconnue"])
    with pytest.raises(ValueError):
        st.mann_whitney_u(donnees.drop(columns="diagnosis"))
