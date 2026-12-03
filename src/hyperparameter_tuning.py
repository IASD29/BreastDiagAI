"""
hyperparameter_tuning.py — Tâche 4 (RSD19)
==========================================
Réglage des hyperparamètres de la régression logistique du pipeline BreastDiagAI.

Méthode :
    * Split train/test identique à src/train_model.py (le TEST n'est jamais utilisé pour régler).
    * GridSearchCV sur le pipeline imblearn  [imputer + RobustScaler] -> SMOTE -> LogisticRegression,
      StratifiedKFold(5, shuffle, random_state=42). Scaler et SMOTE sont réajustés dans chaque fold
      sur la seule partie d'entraînement (pas de fuite).
    * Scores : recall (principal), roc_auc, f1, precision. Refit sur le recall : configuration au
      recall moyen le plus élevé ; en cas d'égalité, ROC-AUC moyen puis F1 moyen départagent.
    * Grille : C de 0,001 à 100 (échelle log, 6 valeurs) x pénalité {l2, l1, elasticnet}
      x class_weight {None, balanced} ; l1_ratio {0,25 ; 0,5 ; 0,75} pour elastic-net.
      Solveurs compatibles : lbfgs pour L2, saga pour L1 et elastic-net.
      (scikit-learn >= 1.8 : la pénalité est passée via l1_ratio, 0 = L2, 1 = L1.)
    * Sous-échantillonnage : la recherche est faite sur un sous-échantillon STRATIFIÉ du TRAIN
      (défaut 80 000 lignes = 20 % du TRAIN) car saga sur 400 000 lignes x 60 configurations x 5 folds
      serait trop long. Le modèle final (tuned_model.joblib) est ensuite ré-entraîné avec les
      meilleurs paramètres sur TOUT le TRAIN, puis évalué une seule fois sur le TEST.

Sorties : results/tuning/{best_params.json, cv_results_tuning.csv, heatmap_C_penalty.png,
          comparaison_avant_apres.csv, comparaison_avant_apres.md}, results/models/tuned_model.joblib

Usage (depuis la racine du livrable) :
    python src/hyperparameter_tuning.py [--data CSV] [--n-sub 80000] [--n-jobs 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    N_FOLDS,
    RANDOM_STATE,
    RESULTS,
    build_pipeline,
    chemin_affiche,
    load_best_model,
    load_split,
    load_wisconsin,
    log,
    metriques,
    penalite,
    save_fig,
    sous_echantillon,
)

SCORING = {"recall": "recall", "roc_auc": "roc_auc", "f1": "f1", "precision": "precision"}
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
CW_GRID = [None, "balanced"]


def param_grid() -> list[dict]:
    return [
        {
            "model__solver": ["lbfgs"],
            "model__l1_ratio": [0.0],
            "model__C": C_GRID,
            "model__class_weight": CW_GRID,
        },  # L2
        {
            "model__solver": ["saga"],
            "model__l1_ratio": [1.0],
            "model__C": C_GRID,
            "model__class_weight": CW_GRID,
        },  # L1
        {
            "model__solver": ["saga"],
            "model__l1_ratio": [0.25, 0.5, 0.75],
            "model__C": C_GRID,
            "model__class_weight": CW_GRID,
        },  # elastic-net
    ]


def refit_recall(cv_results: dict) -> int:
    """Index de la meilleure configuration : recall moyen max, puis ROC-AUC, puis F1."""
    df = pd.DataFrame({k: cv_results[f"mean_test_{k}"] for k in ("recall", "roc_auc", "f1")})
    return int(df.sort_values(["recall", "roc_auc", "f1"], ascending=False, kind="stable").index[0])


def tracer_heatmap(res: pd.DataFrame, out: Path) -> None:
    """Recall moyen (CV) en fonction de C et de la pénalité, pour chaque class_weight.
    Pour elastic-net, on retient la meilleure valeur de l1_ratio à C fixé."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    vmin, vmax = res["mean_test_recall"].min(), res["mean_test_recall"].max()
    for ax, cw in zip(axes, ["None", "balanced"], strict=False):
        sub = res[res["class_weight"] == cw]
        tab = sub.pivot_table(index="penalite", columns="C", values="mean_test_recall", aggfunc="max")
        tab = tab.reindex(["l2", "l1", "elasticnet"])
        im = ax.imshow(tab.values, cmap="RdPu", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(tab.shape[1]), [f"{c:g}" for c in tab.columns])
        ax.set_yticks(range(tab.shape[0]), tab.index)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.values[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.5f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > vmin + 0.6 * (vmax - vmin) else "black",
                )
        ax.set_xlabel("C (inverse de la régularisation, échelle log)")
        ax.set_title(f"class_weight = {cw}")
    axes[0].set_ylabel("Pénalité")
    fig.colorbar(im, ax=axes, label="Recall moyen (CV 5 folds)", shrink=0.9)
    fig.suptitle("Réglage de la régression logistique — Recall moyen en validation croisée", y=1.04)
    save_fig(fig, out / "heatmap_C_penalty.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--data", default=None)
    p.add_argument("--n-sub", type=int, default=80_000, help="taille du sous-échantillon de TRAIN (0 = tout)")
    p.add_argument("--n-jobs", type=int, default=4)
    a = p.parse_args(argv)
    out = RESULTS / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X_train, X_test, y_train, y_test = load_split(a.data)
    cols = list(X_train.columns)
    X_sub, y_sub = sous_echantillon(X_train, y_train, a.n_sub)
    log(
        f"Recherche sur {len(X_sub):,} lignes du TRAIN (sous-échantillon stratifié, "
        f"{len(X_sub) / len(X_train):.0%}) | malins = {y_sub.mean():.2%}"
    )

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        build_pipeline(cols),
        param_grid(),
        scoring=SCORING,
        refit=refit_recall,
        cv=cv,
        n_jobs=a.n_jobs,
        return_train_score=True,
        verbose=1,
    )
    gs.fit(X_sub, y_sub)
    log(
        f"GridSearchCV : {len(gs.cv_results_['params'])} configurations x {N_FOLDS} folds "
        f"en {time.time() - t0:.0f} s"
    )

    # --- Résultats CV
    res = pd.DataFrame(gs.cv_results_)
    res["C"] = res["param_model__C"].astype(float)
    res["l1_ratio"] = res["param_model__l1_ratio"].astype(float)
    res["penalite"] = res["l1_ratio"].map(penalite)
    res["solver"] = res["param_model__solver"]
    res["class_weight"] = [str(prm["model__class_weight"]) for prm in res["params"]]
    keep = ["penalite", "C", "l1_ratio", "solver", "class_weight"]
    for m in SCORING:
        keep += [f"mean_test_{m}", f"std_test_{m}", f"mean_train_{m}"]
    keep += ["mean_fit_time"]
    res = (
        res[keep]
        .sort_values(
            ["mean_test_recall", "mean_test_roc_auc", "mean_test_f1"], ascending=False, kind="stable"
        )
        .reset_index(drop=True)
    )
    res.insert(0, "rang", np.arange(1, len(res) + 1))
    res.to_csv(out / "cv_results_tuning.csv", index=False, float_format="%.6f")
    log(f"  -> {chemin_affiche(out / 'cv_results_tuning.csv')}")
    tracer_heatmap(res, out)

    bp = gs.best_params_
    best = {
        "C": float(bp["model__C"]),
        "penalite": penalite(float(bp["model__l1_ratio"])),
        "l1_ratio": float(bp["model__l1_ratio"]),
        "solver": bp["model__solver"],
        "class_weight": bp["model__class_weight"],
    }
    row = res.iloc[0]
    cv_scores = {
        m: {"moyenne": float(row[f"mean_test_{m}"]), "ecart_type": float(row[f"std_test_{m}"])}
        for m in SCORING
    }
    log(f"Meilleurs paramètres : {best}")

    # --- Modèle final : meilleurs paramètres, ré-entraîné sur TOUT le TRAIN
    log("Ré-entraînement du modèle réglé sur tout le TRAIN ...")
    tuned = build_pipeline(
        cols, C=best["C"], l1_ratio=best["l1_ratio"], solver=best["solver"], class_weight=best["class_weight"]
    )
    tuned.fit(X_train, y_train)
    joblib.dump(tuned, RESULTS / "models" / "tuned_model.joblib")
    log(f"  -> {chemin_affiche(RESULTS / 'models' / 'tuned_model.joblib')}")

    # --- Comparaison avant / après sur le TEST (et Wisconsin, à titre indicatif)
    base = load_best_model()
    X_w, y_w, _ = load_wisconsin(cols)
    rows = []
    for nom, mod in [
        ("Avant réglage (best_model.joblib : C=1, L2, balanced)", base),
        (
            f"Après réglage (tuned_model.joblib : C={best['C']:g}, {best['penalite']}, "
            f"class_weight={best['class_weight']})",
            tuned,
        ),
    ]:
        for jeu, Xe, ye in [("test interne", X_test, y_test), ("Wisconsin", X_w, y_w)]:
            m = metriques(ye, mod.predict_proba(Xe)[:, 1])
            rows.append({"modele": nom, "jeu": jeu, **m})
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparaison_avant_apres.csv", index=False, float_format="%.6f")
    cols_md = ["modele", "jeu", "recall", "precision", "f1", "specificite", "roc_auc", "brier", "fn", "fp"]
    with open(out / "comparaison_avant_apres.md", "w", encoding="utf-8") as f:
        f.write(comp[cols_md].to_markdown(index=False, floatfmt=".4f"))
    log(f"  -> {chemin_affiche(out / 'comparaison_avant_apres.csv')}")

    with open(out / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "meilleurs_parametres": best,
                "scores_cv_meilleure_config": cv_scores,
                "critere_refit": "recall moyen (CV), départage ROC-AUC puis F1",
                "n_configurations": int(len(res)),
                "n_folds": N_FOLDS,
                "n_lignes_recherche": int(len(X_sub)),
                "n_lignes_train_total": int(len(X_train)),
                "sous_echantillonnage": (
                    f"{len(X_sub) / len(X_train):.0%} du TRAIN (stratifié, random_state=42)"
                ),
                "modele_final": "ré-entraîné sur 100 % du TRAIN -> results/models/tuned_model.joblib",
                "nb_configs_ex_aequo_recall_max": int(
                    (res["mean_test_recall"] == res["mean_test_recall"].max()).sum()
                ),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    log(f"  -> {chemin_affiche(out / 'best_params.json')}")

    pd.set_option("display.width", 220)
    log("\nTop 10 des configurations (CV) :")
    log(
        res.head(10)[
            [
                "rang",
                "penalite",
                "C",
                "l1_ratio",
                "class_weight",
                "mean_test_recall",
                "mean_test_roc_auc",
                "mean_test_f1",
                "mean_test_precision",
            ]
        ].to_string(index=False)
    )
    log("\nAvant / après réglage :")
    log(comp[cols_md].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log(f"Terminé en {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
