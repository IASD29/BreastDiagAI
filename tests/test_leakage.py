"""Tests de la détection de fuite de données (src/check_leakage.py).

On crée exprès des fuites dans un petit jeu synthétique et on vérifie qu'elles sont trouvées.
"""

import pandas as pd
import pytest
from conftest import faire_donnees

import check_leakage as cl


def separer(df):
    return df.drop(columns="diagnosis").astype("float32"), df["diagnosis"]


def test_lignes_identiques_dans_train_et_test_detectees():
    df = faire_donnees(200)
    fuite = pd.concat([df, df], ignore_index=True)  # chaque patient apparaît 2 fois
    res = cl.check_duplicates(*separer(fuite))
    assert res["doublons_dataset"] == 200
    assert res["doublons_train_test"] > 0
    assert res["quasi_doublons_train_test"] >= res["doublons_train_test"]


def test_aucune_fuite_sur_des_donnees_propres():
    res = cl.check_duplicates(*separer(faire_donnees(200)))
    assert res["doublons_dataset"] == res["doublons_train_test"] == res["conflits_cible"] == 0
    assert set(res["X_train"].index).isdisjoint(res["X_test"].index)


def test_memes_mesures_cibles_differentes():
    df = faire_donnees(100)
    conflit = pd.concat([df, df.head(5).assign(diagnosis=1 - df.head(5)["diagnosis"])], ignore_index=True)
    assert cl.check_duplicates(*separer(conflit))["conflits_cible"] == 5


def test_colonne_copie_de_la_cible_detectee(capsys):
    df = faire_donnees(200)
    df.insert(0, "target_copy", df["diagnosis"] * 10.0)
    res = cl.check_columns(*separer(df)).set_index("feature")
    assert res.loc["target_copy", "auc_univariee"] == pytest.approx(1.0)
    assert res.loc["target_copy", "classes_disjointes"]
    assert res.index[0] == "target_copy"  # la plus séparatrice
    assert "target_copy" in capsys.readouterr().out.split("Colonnes suspectes :")[1].splitlines()[0]


def test_script_complet_avec_le_modele(csv_donnees, capsys):
    from common import MODEL_PATH

    cl.main(["--input", str(csv_donnees), "--model", str(MODEL_PATH)])
    sortie = capsys.readouterr().out
    assert "Lignes du TEST présentes à l'identique dans le TRAIN : 0" in sortie
    assert "SMOTE non appliqué en prédiction : True" in sortie
