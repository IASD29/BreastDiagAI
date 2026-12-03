"""Fixtures pytest de l'API BreastDiagAI (RSD19).

* Base SQLite TEMPORAIRE (variable DATABASE_URL) : les tests n'écrivent pas dans breastdiagai.db.
* Client FastAPI ouvert une fois par session dans un bloc `with` : le lifespan de l'application
  s'exécute, donc le modèle et l'explainer SHAP sont chargés une seule fois.
* Patients réels du jeu de TEST : tests/data/patients_test.json (généré par src/export_api_assets.py).
"""

import json
import os
import tempfile
from pathlib import Path

import pytest

_TMP = tempfile.mkdtemp(prefix="breastdiag_tests_")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{Path(_TMP) / 'test.db'}")

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402  (pythonpath = app/backend, voir pytest.ini)

DATA = Path(__file__).resolve().parent / "data" / "patients_test.json"


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def patients():
    with open(DATA, encoding="utf-8") as f:
        return json.load(f)["patients"]


@pytest.fixture(scope="session")
def patients_benins(patients):
    return [p for p in patients if p["classe_reelle"] == "benin"]


@pytest.fixture(scope="session")
def patients_malins(patients):
    return [p for p in patients if p["classe_reelle"] == "malin"]


@pytest.fixture
def payload_benin(patients_benins):
    return dict(patients_benins[0]["features"])


@pytest.fixture
def payload_malin(patients_malins):
    return dict(patients_malins[0]["features"])


# ----------------------------------------------------------------------
# Outils partagés par les tests des scripts de src/ (petites données synthétiques)
# ----------------------------------------------------------------------
COLONNES = list(json.load(open(DATA, encoding="utf-8"))["patients"][0]["features"])


def faire_donnees(n: int = 300, seed: int = 0):
    """Jeu synthétique : les 40 variables du modèle + diagnosis (35 % de malins).
    area_worst et radius_worst dépendent de la classe, pour que les modèles apprennent quelque chose."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[: int(n * 0.35)] = 1
    y = rng.permutation(y)
    X = pd.DataFrame(rng.normal(size=(n, len(COLONNES))), columns=COLONNES)
    X["area_worst"] = 600 + 900 * y + rng.normal(0, 150, n)
    X["radius_worst"] = 14 + 6 * y + rng.normal(0, 2, n)
    X["diagnosis"] = y
    return X


@pytest.fixture
def donnees():
    return faire_donnees()


@pytest.fixture
def csv_donnees(tmp_path, donnees):
    chemin = tmp_path / "donnees.csv"
    donnees.to_csv(chemin, index=False)
    return chemin


@pytest.fixture
def importer_isole(tmp_path, monkeypatch):
    """Importe un script de src/ depuis un dossier temporaire : certains créent un fichier .log
    dans le dossier courant au moment de l'import."""
    import importlib

    def _importer(nom):
        monkeypatch.chdir(tmp_path)
        return importlib.import_module(nom)

    return _importer


@pytest.fixture
def resultats(tmp_path):
    """Dossier results/ temporaire : les scripts testés n'écrivent jamais dans le vrai results/."""
    dossier = tmp_path / "results"
    (dossier / "models").mkdir(parents=True)
    return dossier
