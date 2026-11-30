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
