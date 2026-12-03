"""Tests du nettoyage (src/clean_data.py) sur un petit jeu synthétique."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def cd(importer_isole):
    return importer_isole("clean_data")


@pytest.fixture
def brut(donnees):
    df = donnees.head(100).copy()
    df.loc[3, "radius_mean"] = np.nan
    df.loc[7, "texture_mean"] = np.nan
    return pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)  # 2 doublons


def test_doublons_supprimes(cd, brut):
    sortie = cd.handle_duplicates(brut.copy())
    assert len(sortie) == len(brut) - 2
    assert not sortie.duplicated().any()


def test_sans_doublon_rien_ne_change(cd, donnees):
    assert len(cd.handle_duplicates(donnees.copy())) == len(donnees)


def test_valeurs_manquantes_detectees_et_imputees(cd, brut, caplog):
    attendu = brut["radius_mean"].median()
    with caplog.at_level("INFO"):
        sortie = cd.handle_missing_values(brut.copy())
    assert "radius_mean" in caplog.text and "texture_mean" in caplog.text
    assert sortie.isna().sum().sum() == 0
    assert sortie.loc[3, "radius_mean"] == pytest.approx(attendu)


def test_imputation_par_la_moyenne(cd, brut):
    sortie = cd.handle_missing_values(brut.copy(), strategy="mean")
    assert sortie.loc[3, "radius_mean"] == pytest.approx(brut["radius_mean"].mean())


def test_colonne_non_numerique_lignes_supprimees(cd, donnees):
    df = donnees.head(20).copy()
    df["site"] = "A"
    df.loc[5, "site"] = None
    assert len(cd.handle_missing_values(df)) == 19


def test_pipeline_complet_ecrit_le_fichier(cd, brut, tmp_path):
    entree, sortie = tmp_path / "brut.csv", tmp_path / "nettoye.csv"
    brut.to_csv(entree, index=False)
    df = cd.run_pipeline(str(entree), str(sortie))
    assert sortie.is_file()
    relu = pd.read_csv(sortie)
    assert relu.shape == df.shape == (len(brut) - 2, 41)
    assert relu.isna().sum().sum() == 0
    assert df["radius_mean"].dtype == np.float32  # mémoire optimisée


def test_fichier_introuvable(cd, tmp_path):
    with pytest.raises(SystemExit):
        cd.load_data(str(tmp_path / "absent.csv"))
