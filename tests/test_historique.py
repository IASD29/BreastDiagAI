"""Tests de l'historique des analyses et des statistiques de l'API
(routes /api/predictions et /api/analytics/stats)."""

import pytest


@pytest.fixture(scope="module")
def deux_analyses(client, patients_benins, patients_malins):
    ids = []
    for p in (patients_benins[0], patients_malins[0]):
        rep = client.post("/api/predict", json=p["features"])
        assert rep.status_code == 201
        ids.append(rep.json()["id"])
    return ids


def test_historique_contient_les_analyses(client, deux_analyses):
    rep = client.get("/api/predictions")
    assert rep.status_code == 200
    data = rep.json()
    assert data["total"] >= 2
    assert set(deux_analyses) <= {item["id"] for item in data["items"]}


@pytest.mark.parametrize("tri", ["date_desc", "date_asc", "conf_desc", "conf_asc"])
def test_historique_trie(client, deux_analyses, tri):
    items = client.get("/api/predictions", params={"sort_by": tri}).json()["items"]
    cle = "confidence" if tri.startswith("conf") else "id"
    valeurs = [item[cle] for item in items]
    assert valeurs == sorted(valeurs, reverse=tri.endswith("desc"))


@pytest.mark.parametrize("diagnostic", ["Bénin", "Malin"])
def test_historique_filtre_par_diagnostic(client, deux_analyses, diagnostic):
    items = client.get("/api/predictions", params={"diagnosis": diagnostic}).json()["items"]
    assert items and all(item["diagnosis"] == diagnostic for item in items)


def test_historique_limite(client, deux_analyses):
    assert len(client.get("/api/predictions", params={"limit": 1}).json()["items"]) == 1
    assert client.get("/api/predictions", params={"limit": 0}).status_code == 422


def test_detail_puis_suppression(client, patients_benins):
    id_ = client.post("/api/predict", json=patients_benins[1]["features"]).json()["id"]
    detail = client.get(f"/api/predictions/{id_}")
    assert detail.status_code == 200 and detail.json()["id"] == id_

    assert client.delete(f"/api/predictions/{id_}").status_code == 200
    assert client.get(f"/api/predictions/{id_}").status_code == 404
    assert client.delete(f"/api/predictions/{id_}").status_code == 404


def test_statistiques(client, deux_analyses):
    stats = client.get("/api/analytics/stats").json()
    assert stats["total_predictions"] >= 2
    assert stats["benign_count"] >= 1 and stats["malignant_count"] >= 1
    assert stats["benign_percentage"] + stats["malignant_percentage"] == pytest.approx(100, abs=0.2)
    assert 0 <= stats["average_confidence"] <= 100
    assert stats["latest_prediction_date"] is not None
