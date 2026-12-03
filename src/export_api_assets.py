"""
export_api_assets.py (RSD19)
============================
Prépare les deux petits fichiers dont l'API et les tests ont besoin, sans recharger le CSV de
500 000 lignes au démarrage de l'API :

* results/models/shap_background.csv : 150 lignes BRUTES du TRAIN, tirées exactement comme le fond
  SHAP de src/explainability.py (RandomState(42).choice(len(X_train), 150, replace=False)).
  L'API les transforme avec le préprocesseur du modèle pour construire le LinearExplainer.
* tests/data/patients_test.json : patients RÉELS du jeu de TEST (split identique à train_model.py),
  3 bénins et 3 malins tirés au hasard (random_state=42), avec leur vraie classe et la probabilité
  calculée par best_model.joblib (contrôle).

Usage : python src/export_api_assets.py [--data CSV]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RANDOM_STATE, RESULTS, ROOT, chemin_affiche, load_best_model, load_split, log  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    a = p.parse_args(argv)
    X_train, X_test, y_train, y_test = load_split(a.data)

    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(X_train), size=150, replace=False)
    bg = X_train.iloc[idx]
    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    bg.to_csv(RESULTS / "models" / "shap_background.csv", index=False)
    log(f"  -> {chemin_affiche(RESULTS / 'models' / 'shap_background.csv')} ({len(bg)} lignes du TRAIN)")

    model = load_best_model()
    patients = []
    for classe in (0, 1):
        sel = y_test[y_test == classe].sample(3, random_state=RANDOM_STATE).index
        for i in sel:
            x = X_test.loc[[i]]
            patients.append(
                {
                    "index_dataset": int(i),
                    "classe_reelle": "malin" if classe else "benin",
                    "proba_malin_best_model": float(model.predict_proba(x)[0, 1]),
                    "features": {k: float(v) for k, v in x.iloc[0].items()},
                }
            )
    out = ROOT / "tests" / "data" / "patients_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": "jeu de TEST (train_test_split test_size=0.2, stratify, random_state=42)",
                "patients": patients,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    log(f"  -> {chemin_affiche(out)}")
    for pt in patients:
        log(
            f"  patient {pt['index_dataset']} : réel = {pt['classe_reelle']}, "
            f"proba malin = {pt['proba_malin_best_model']:.6f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
