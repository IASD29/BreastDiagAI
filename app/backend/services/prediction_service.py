"""
Service d'inférence BreastDiagAI (tâches RSD19 9 et 10).

* Le pipeline entraîné (best_model.joblib : imputer + RobustScaler -> SMOTE -> LogisticRegression)
  est chargé UNE SEULE FOIS au démarrage de l'API (lifespan de main.py) ; SMOTE n'agit qu'à
  l'entraînement, il est ignoré à la prédiction.
* L'explainer SHAP (LinearExplainer, fond = 150 lignes du TRAIN) est lui aussi créé une seule fois.
* Le seuil de décision est lu dans recommended_threshold.json (tâche 7), sinon 0,5.

Chemins configurables par variables d'environnement (aucun chemin personnel codé en dur) :
    MODEL_PATH            modèle .joblib            (défaut : <repo>/results/models/best_model.joblib)
    THRESHOLD_PATH        recommended_threshold.json (défaut : <livrable>/results/threshold/...)
    TOP_FEATURES_PATH     top_features.csv           (défaut : <repo>/results/explainability/...)
    SHAP_BACKGROUND_PATH  shap_background.csv        (défaut : <livrable>/results/models/...)
    BREASTDIAG_REPO       racine du dépôt BreastDiagAI (défaut : ../../../BreastDiagAI du livrable,
                          ou le dossier racine lui-même si le backend est dans le dépôt)
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger("breastdiagai.prediction")

ROOT = Path(__file__).resolve().parents[3]  # racine du livrable (ou du dépôt)
_DANS_DEPOT = (ROOT / "results" / "models" / "best_model.joblib").is_file()
REPO = Path(os.environ.get("BREASTDIAG_REPO", ROOT if _DANS_DEPOT else ROOT.parents[2] / "BreastDiagAI"))

DISCLAIMER = (
    "Cet outil est une aide à la décision et ne remplace en aucun cas un avis ou un diagnostic "
    "médical officiel établi par un professionnel de santé."
)
SEUIL_DEFAUT = 0.5
SEUIL_AVERTISSEMENT = 10  # au-delà de 10 variables complétées, la réponse contient un avertissement


def _chemin(env: str, *candidats: Path) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env])
    for c in candidats:
        if c.is_file():
            return c
    return candidats[0]


def model_path() -> Path:
    return _chemin("MODEL_PATH", REPO / "results" / "models" / "best_model.joblib")


def threshold_path() -> Path:
    return _chemin("THRESHOLD_PATH", ROOT / "results" / "threshold" / "recommended_threshold.json")


def top_features_path() -> Path:
    return _chemin(
        "TOP_FEATURES_PATH",
        REPO / "results" / "explainability" / "top_features.csv",
        ROOT / "results" / "explainability" / "top_features.csv",
    )


def background_path() -> Path:
    return _chemin(
        "SHAP_BACKGROUND_PATH",
        ROOT / "results" / "models" / "shap_background.csv",
        REPO / "results" / "models" / "shap_background.csv",
    )


class ModelNotLoadedError(RuntimeError):
    """Le modèle n'a pas pu être chargé (fichier absent ou illisible)."""


class ModelService:
    """Modèle, seuil et explainer SHAP chargés une seule fois (singleton du module)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.loaded = False
        self.error: Optional[str] = None
        self.pipe = None
        self.pre = None
        self.clf = None
        self.features: List[str] = []
        self.threshold = SEUIL_DEFAUT
        self.threshold_source = "défaut 0.5"
        self.version = "non chargé"
        self.explainer = None
        self.base_value = 0.0
        self.phrases: Dict[str, Dict[str, str]] = {}
        self.medianes: Dict[str, float] = {}

    # ------------------------------------------------------------------ chargement
    def load(self, force: bool = False) -> None:
        with self._lock:
            if self.loaded and not force:
                return
            path = model_path()
            try:
                if not path.is_file():
                    raise FileNotFoundError(f"modèle introuvable ({path.name}) : définir MODEL_PATH")
                pipe = joblib.load(path)
                steps = dict(pipe.steps)
                self.pipe, self.pre, self.clf = pipe, steps["preprocess"], steps["model"]
                self.features = list(self.pre.get_feature_names_out())
                imputer = self.pre.named_transformers_["num"].named_steps["imputer"]
                self.medianes = {
                    f: float(v) for f, v in zip(self.features, imputer.statistics_, strict=False)
                }
                digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
                self.version = f"{path.stem}-{type(self.clf).__name__}-sha256:{digest}"
                self._load_threshold()
                self._load_phrases()
                self._load_explainer()
                self.loaded, self.error = True, None
                logger.info(
                    "Modèle chargé : %s | seuil = %s (%s)",
                    self.version,
                    self.threshold,
                    self.threshold_source,
                )
            except Exception as exc:  # noqa: BLE001
                self.loaded, self.error = False, str(exc)
                logger.error("Échec du chargement du modèle : %s", exc)

    def _load_threshold(self) -> None:
        p = threshold_path()
        self.threshold, self.threshold_source = SEUIL_DEFAUT, "défaut 0.5 (recommended_threshold.json absent)"
        if p.is_file():
            try:
                with open(p, encoding="utf-8") as f:
                    s = float(json.load(f)["seuil_recommande"])
                if 0.0 < s < 1.0:
                    self.threshold, self.threshold_source = s, "recommended_threshold.json"
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                logger.warning("recommended_threshold.json illisible (%s) : seuil 0.5", exc)

    def _load_phrases(self) -> None:
        p = top_features_path()
        self.phrases = {}
        if p.is_file():
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.phrases[r["variable"]] = {"rang": r["rang"], "phrase": r["interpretation_clinique"]}

    def _load_explainer(self) -> None:
        p = background_path()
        self.explainer = None
        if not p.is_file():
            logger.warning("Fond SHAP absent (%s) : /api/explain indisponible", p.name)
            return
        import shap  # import coûteux : une seule fois, au démarrage

        bg = pd.read_csv(p)[self.features].astype(np.float32)
        bg_t = self.pre.transform(bg)
        self.explainer = shap.LinearExplainer(self.clf, shap.maskers.Independent(bg_t, max_samples=len(bg_t)))
        self.base_value = float(np.ravel(self.explainer.expected_value)[-1])

    def require(self) -> None:
        if not self.loaded:
            self.load()
        if not self.loaded:
            raise ModelNotLoadedError(self.error or "modèle non chargé")

    # ------------------------------------------------------------------ inférence
    def manquantes(self, features: Dict[str, Any]) -> List[str]:
        """Variables absentes ou nulles (complétées par la médiane du TRAIN dans le pipeline)."""
        return [f for f in self.features if features.get(f) is None]

    def _frame(self, features: Dict[str, Any]) -> pd.DataFrame:
        """Une ligne dans l'ordre du modèle ; variable absente -> NaN (imputée par le pipeline)."""
        vals = [np.nan if features.get(f) is None else float(features[f]) for f in self.features]
        return pd.DataFrame([vals], columns=self.features, dtype=np.float32)

    def valeurs_effectives(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Valeurs réellement utilisées par le modèle (saisie, sinon médiane du TRAIN)."""
        self.require()
        return {
            f: (self.medianes[f] if features.get(f) is None else float(features[f])) for f in self.features
        }

    def _avertissement(self, manquantes: List[str]) -> Optional[str]:
        if len(manquantes) > SEUIL_AVERTISSEMENT:
            return (
                f"{len(manquantes)} variables sur {len(self.features)} manquent et ont été remplacées par la "
                f"médiane du jeu d'entraînement : la prédiction repose en grande partie sur des valeurs "
                f"moyennes et doit être interprétée avec prudence."
            )
        return None

    def _shap(self, X: pd.DataFrame) -> np.ndarray:
        vals = np.asarray(self.explainer.shap_values(self.pre.transform(X)))
        return vals.reshape(-1)

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        self.require()
        X = self._frame(features)
        manquantes = self.manquantes(features)
        p = float(self.pipe.predict_proba(X)[0, 1])
        malin = p >= self.threshold
        contrib = self._shap(X) if self.explainer is not None else None

        if malin:
            diagnosis, classe, confidence = "Malin", "malin", p * 100.0
            risk_level = "Élevé" if p >= 0.75 else "Modéré"
        else:
            diagnosis, classe, confidence = "Bénin", "benin", (1.0 - p) * 100.0
            risk_level = "Faible" if p < self.threshold / 2 else "Modéré"

        if contrib is not None:
            ordre = np.argsort(-np.abs(contrib))[:3]
            details = ", ".join(
                f"{self.features[i]} = {self._valeur(X, i):.4g}"
                f"{' (complétée)' if self.features[i] in manquantes else ''} "
                f"({'↑' if contrib[i] > 0 else '↓'} risque)"
                for i in ordre
            )
            facteurs = f" Variables les plus influentes pour ce patient : {details}."
        else:
            facteurs = ""
        if malin:
            explanation = (
                f"Probabilité de malignité estimée à {p * 100:.1f} % (seuil de décision "
                f"{self.threshold:g}).{facteurs} Une confirmation histologique est recommandée."
            )
        else:
            explanation = (
                f"Probabilité de malignité estimée à {p * 100:.1f} %, sous le seuil de décision "
                f"{self.threshold:g} : profil compatible avec une lésion bénigne.{facteurs} "
                f"Un suivi de contrôle régulier reste conseillé."
            )

        return {
            "diagnosis": diagnosis,
            "confidence": round(confidence, 1),
            "risk_level": risk_level,
            "probability_malignant": round(p, 4),
            "explanation": explanation,
            "disclaimer": DISCLAIMER,
            "classe": classe,
            "probabilite_malin": p,
            "seuil_utilise": self.threshold,
            "version_modele": self.version,
            "variables_completees": manquantes,
            "avertissement": self._avertissement(manquantes),
        }

    def _valeur(self, X: pd.DataFrame, i: int) -> float:
        v = float(X.iloc[0, i])
        return self.medianes[self.features[i]] if np.isnan(v) else v

    def explain(self, features: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        self.require()
        if self.explainer is None:
            raise ModelNotLoadedError("explainer SHAP non disponible (fond shap_background.csv absent)")
        pred = self.predict(features)
        X = self._frame(features)
        manquantes = set(self.manquantes(features))
        contrib = self._shap(X)
        ordre = np.argsort(-np.abs(contrib))[:top_k]
        variables = []
        for r, i in enumerate(ordre, start=1):
            nom, c = self.features[i], float(contrib[i])
            sens = "augmente le risque" if c > 0 else "diminue le risque"
            if nom in self.phrases:
                phrase = self.phrases[nom]["phrase"]
            else:
                phrase = (
                    f"{nom} ne fait pas partie des 10 variables les plus importantes du modèle en "
                    f"moyenne ; pour ce patient, sa valeur {'augmente' if c > 0 else 'diminue'} "
                    f"la probabilité de malignité estimée."
                )
            variables.append(
                {
                    "rang": r,
                    "variable": nom,
                    "valeur": self._valeur(X, i),
                    "contribution": c,
                    "sens": sens,
                    "phrase_clinique": phrase,
                    "completee": nom in manquantes,
                }
            )
        return {
            "prediction": pred,
            "top_k": len(variables),
            "valeur_de_base_logodds": self.base_value,
            "unite_contribution": "log-odds de malignité (SHAP, LinearExplainer)",
            "variables": variables,
        }

    def features_info(self) -> Dict[str, Any]:
        """Description des 40 variables pour le frontend : médiane du TRAIN et rang SHAP."""
        self.require()
        top = sorted(((int(v["rang"]), k) for k, v in self.phrases.items()))
        variables = [
            {
                "nom": f,
                "mediane_train": self.medianes[f],
                "rang_shap": int(self.phrases[f]["rang"]) if f in self.phrases else None,
                "phrase_clinique": self.phrases.get(f, {}).get("phrase"),
            }
            for f in self.features
        ]
        return {
            "seuil_utilise": self.threshold,
            "version_modele": self.version,
            "top_shap": [k for _, k in top],
            "variables": variables,
        }

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok" if self.loaded else "degraded",
            "modele_charge": self.loaded,
            "version_modele": self.version,
            "seuil_utilise": self.threshold,
            "source_seuil": self.threshold_source,
            "explainer_shap": self.explainer is not None,
            "n_variables": len(self.features),
            "erreur": self.error,
        }


_service = ModelService()


def get_service() -> ModelService:
    return _service


def predict_diagnosis(features: Dict[str, Any]) -> Dict[str, Any]:
    """Point d'entrée historique (même nom que l'ancienne heuristique) : vraie prédiction du modèle."""
    return _service.predict(features)


def explain_diagnosis(features: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
    return _service.explain(features, top_k)


def effective_values(features: Dict[str, Any]) -> Dict[str, float]:
    return _service.valeurs_effectives(features)


def features_info() -> Dict[str, Any]:
    return _service.features_info()
