"""Tests de l'API BreastDiagAI : /api/health, /api/predict, /api/explain (RSD19, tâche 11)."""

import time

import pytest
from schemas.prediction import FEATURES

CLES_HISTORIQUES = {
    "diagnosis",
    "confidence",
    "risk_level",
    "probability_malignant",
    "explanation",
    "disclaimer",
}
CLES_NOUVELLES = {
    "classe",
    "probabilite_malin",
    "seuil_utilise",
    "version_modele",
    "variables_completees",
    "avertissement",
}


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok"
    assert h["modele_charge"] is True
    assert h["explainer_shap"] is True
    assert h["n_variables"] == 40
    assert client.get("/health").status_code == 200  # route historique conservée


def test_predict_format_compatible_frontend(client, payload_benin):
    r = client.post("/api/predict", json=payload_benin)
    assert r.status_code == 201
    body = r.json()
    assert {"id", "created_at", "input", "result"} <= set(body)
    assert CLES_HISTORIQUES | CLES_NOUVELLES <= set(body["result"])
    assert body["result"]["diagnosis"] in ("Bénin", "Malin")


@pytest.mark.parametrize("i", range(3))
def test_patient_benin_reel(client, patients_benins, i):
    r = client.post("/api/predict", json=patients_benins[i]["features"])
    assert r.status_code == 201
    res = r.json()["result"]
    assert res["classe"] == "benin"
    assert res["diagnosis"] == "Bénin"


@pytest.mark.parametrize("i", range(3))
def test_patient_malin_reel(client, patients_malins, i):
    r = client.post("/api/predict", json=patients_malins[i]["features"])
    assert r.status_code == 201
    res = r.json()["result"]
    assert res["classe"] == "malin"
    assert res["diagnosis"] == "Malin"


def test_probabilite_entre_0_et_1(client, patients):
    for p in patients:
        res = client.post("/api/predict", json=p["features"]).json()["result"]
        assert 0.0 <= res["probabilite_malin"] <= 1.0
        assert 0.0 <= res["probability_malignant"] <= 1.0
        assert 0.0 < res["seuil_utilise"] < 1.0
        # même probabilité que le modèle appliqué hors API
        assert res["probabilite_malin"] == pytest.approx(p["proba_malin_best_model"], abs=1e-6)


@pytest.mark.parametrize("k", [1, 3, 5, 10])
def test_explain_renvoie_top_k(client, payload_malin, k):
    r = client.post(f"/api/explain?top_k={k}", json=payload_malin)
    assert r.status_code == 200
    body = r.json()
    assert body["top_k"] == k
    assert len(body["variables"]) == k
    for v in body["variables"]:
        assert v["variable"] in FEATURES
        assert v["sens"] in ("augmente le risque", "diminue le risque")
        assert (v["contribution"] > 0) == (v["sens"] == "augmente le risque")
        assert v["phrase_clinique"]
    contribs = [abs(v["contribution"]) for v in body["variables"]]
    assert contribs == sorted(contribs, reverse=True)


def test_explain_top_k_par_defaut(client, payload_benin):
    body = client.post("/api/explain", json=payload_benin).json()
    assert len(body["variables"]) == 5


def test_variable_manquante_completee(client, payload_benin):
    payload_benin.pop("radius_worst")
    r = client.post("/api/predict", json=payload_benin)
    assert r.status_code == 201
    res = r.json()["result"]
    assert res["variables_completees"] == ["radius_worst"]
    assert res["avertissement"] is None  # <= 10 variables manquantes : pas d'avertissement
    assert res["classe"] in ("benin", "malin")


def test_variable_absente_equivaut_a_la_mediane(client, payload_malin):
    """Omettre une variable = envoyer la médiane du TRAIN (SimpleImputer du pipeline)."""
    med = {v["nom"]: v["mediane_train"] for v in client.get("/api/features").json()["variables"]}
    sans = {k: v for k, v in payload_malin.items() if k not in ("radius_worst", "mitosis_rate")}
    avec = {**sans, "radius_worst": med["radius_worst"], "mitosis_rate": med["mitosis_rate"]}
    p_sans = client.post("/api/predict", json=sans).json()["result"]
    p_avec = client.post("/api/predict", json=avec).json()["result"]
    assert p_sans["variables_completees"] == ["radius_worst", "mitosis_rate"]
    assert p_avec["variables_completees"] == []
    assert p_sans["probabilite_malin"] == pytest.approx(p_avec["probabilite_malin"], rel=1e-5, abs=1e-12)


def test_valeur_nulle_completee(client, payload_benin):
    payload_benin["texture_mean"] = None
    r = client.post("/api/predict", json=payload_benin)
    assert r.status_code == 201
    assert r.json()["result"]["variables_completees"] == ["texture_mean"]


def test_plus_de_10_manquantes_avertissement(client, payload_benin):
    for f in FEATURES[:11]:
        payload_benin.pop(f)
    res = client.post("/api/predict", json=payload_benin).json()["result"]
    assert len(res["variables_completees"]) == 11
    assert res["avertissement"] and "11 variables" in res["avertissement"]


MESSAGE_AREA = "area_worst (aire des noyaux les plus atypiques, en mm²) est obligatoire"


@pytest.mark.parametrize("route", ["/api/predict", "/api/explain"])
def test_area_worst_manquante_422(client, payload_benin, route):
    payload_benin.pop("area_worst")
    r = client.post(route, json=payload_benin)
    assert r.status_code == 422
    assert MESSAGE_AREA in r.json()["message"]
    assert r.json()["detail"][0]["loc"] == ["body", "area_worst"]


def test_area_worst_null_422(client, payload_benin):
    payload_benin["area_worst"] = None
    r = client.post("/api/predict", json=payload_benin)
    assert r.status_code == 422
    assert MESSAGE_AREA in r.json()["message"]


def test_payload_vide_422_area_worst(client):
    r = client.post("/api/predict", json={})
    assert r.status_code == 422
    msg = r.json()["message"]
    assert MESSAGE_AREA in msg
    assert "manquante" not in msg  # les 39 autres sont facultatives : seule area_worst est signalée
    assert client.post("/api/explain", json={}).status_code == 422


def test_area_worst_seule_suffit(client, payload_malin):
    r = client.post("/api/predict", json={"area_worst": payload_malin["area_worst"]})
    assert r.status_code == 201
    res = r.json()["result"]
    assert len(res["variables_completees"]) == 39 and "area_worst" not in res["variables_completees"]
    assert "39 variables" in res["avertissement"]


def test_explain_signale_variable_completee(client, payload_malin):
    payload_malin.pop("radius_worst")
    body = client.post("/api/explain?top_k=40", json=payload_malin).json()
    v = {x["variable"]: x for x in body["variables"]}
    assert v["radius_worst"]["completee"] is True
    assert sum(x["completee"] for x in body["variables"]) == 1
    assert body["prediction"]["variables_completees"] == ["radius_worst"]


def test_valeur_texte_422(client, payload_benin):
    payload_benin["radius_mean"] = "grand"
    r = client.post("/api/predict", json=payload_benin)
    assert r.status_code == 422
    assert "radius_mean" in r.json()["message"]


@pytest.mark.parametrize("valeur", ["12.5", True, [1.0], {"v": 1}])
def test_valeurs_invalides_422(client, payload_benin, valeur):
    payload_benin["area_worst"] = valeur
    assert client.post("/api/predict", json=payload_benin).status_code == 422
    assert client.post("/api/explain", json=payload_benin).status_code == 422


def test_features_endpoint(client):
    r = client.get("/api/features")
    assert r.status_code == 200
    body = r.json()
    assert [v["nom"] for v in body["variables"]] == FEATURES
    assert len(body["top_shap"]) == 10 and body["top_shap"][0] == "area_worst"
    assert all(isinstance(v["mediane_train"], float) for v in body["variables"])


def test_top_k_invalide_422(client, payload_benin):
    assert client.post("/api/explain?top_k=0", json=payload_benin).status_code == 422


def test_coherence_predict_explain(client, patients):
    for p in patients:
        pred = client.post("/api/predict", json=p["features"]).json()["result"]
        expl = client.post("/api/explain", json=p["features"]).json()["prediction"]
        assert pred["classe"] == expl["classe"]
        assert pred["probabilite_malin"] == pytest.approx(expl["probabilite_malin"], abs=1e-12)
        assert pred["seuil_utilise"] == expl["seuil_utilise"]
        assert pred["version_modele"] == expl["version_modele"]


def test_temps_de_reponse_inferieur_1s(client, payload_malin):
    for route in ("/api/predict", "/api/explain"):
        t0 = time.perf_counter()
        r = client.post(route, json=payload_malin)
        dt = time.perf_counter() - t0
        assert r.status_code in (200, 201)
        assert dt < 1.0, f"{route} : {dt:.3f} s"
