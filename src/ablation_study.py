"""
ablation_study.py — Tâche 8 (RSD19)
===================================
Étude d'ablation : dépendance du modèle BreastDiagAI à area_worst et aux variables SHAP majeures.

Scénarios (ordre d'importance lu dans results/explainability/top_features.csv du dépôt) :
    1. toutes les variables (40)            5. seulement le top 10 SHAP
    2. sans area_worst                       6. seulement le top 3 SHAP
    3. sans les 3 variables SHAP majeures    7. seulement les 9 variables en unités physiques
    4. sans les 5 variables SHAP majeures    8. seulement les 30 variables communes avec Wisconsin

Pour chaque scénario : même pipeline que le dépôt (imputer + RobustScaler -> SMOTE ->
LogisticRegression C=1, L2, balanced), CV StratifiedKFold(5) sur le TRAIN, ré-entraînement sur tout le
TRAIN, évaluation unique sur le TEST, puis sur Wisconsin. Sur Wisconsin, les variables du scénario
absentes du jeu externe sont imputées par la médiane du TRAIN (comme external_validation.py) ; le
nombre de variables imputées est indiqué (0 = validation externe « propre »).

Sorties : results/ablation/{ablation_results.csv, ablation_barplot.png, conclusion.txt}

Usage : python src/ablation_study.py [--data CSV] [--n-jobs 3]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CORRESPONDANCE,
    N_FOLDS,
    RANDOM_STATE,
    RESULTS,
    VARIABLES_PHYSIQUES,
    build_pipeline,
    chemin_affiche,
    load_split,
    load_top_features,
    load_wisconsin,
    log,
    metriques,
    save_fig,
)

SCORING = {"recall": "recall", "roc_auc": "roc_auc", "precision": "precision", "f1": "f1"}


def scenarios(toutes: list[str], top: list[str]) -> dict[str, list[str]]:
    communes = [c for c in toutes if c in set(CORRESPONDANCE.values())]
    return {
        "Toutes les variables": toutes,
        "Sans area_worst": [c for c in toutes if c != "area_worst"],
        "Sans top 3 SHAP": [c for c in toutes if c not in top[:3]],
        "Sans top 5 SHAP": [c for c in toutes if c not in top[:5]],
        "Seulement top 10 SHAP": top[:10],
        "Seulement top 3 SHAP": top[:3],
        "Seulement 9 variables physiques": VARIABLES_PHYSIQUES,
        "Seulement variables communes Wisconsin": communes,
    }


def tracer_barplot(res: pd.DataFrame, out: Path) -> None:
    """Barplot Recall / ROC-AUC / F1 par scénario (CV, test, Wisconsin)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    ypos = np.arange(len(res))[::-1]
    for ax, (cols_m, titre) in zip(
        axes,
        [
            (["cv_recall_moyen", "test_recall", "wisconsin_recall"], "Recall"),
            (["cv_roc_auc_moyen", "test_roc_auc", "wisconsin_roc_auc"], "ROC-AUC"),
            (["cv_f1_moyen", "test_f1", "wisconsin_f1"], "F1"),
        ],
        strict=False,
    ):
        for k, (c, lib, col) in enumerate(
            zip(
                cols_m,
                ["CV 5 folds (TRAIN)", "Test interne", "Wisconsin"],
                ["#1e88e5", "#c2185b", "#fb8c00"],
                strict=False,
            )
        ):
            ax.barh(ypos + (1 - k) * 0.27, res[c], height=0.27, color=col, label=lib)
            for yv, v in zip(ypos + (1 - k) * 0.27, res[c], strict=False):
                ax.text(v + 0.005, yv, f"{v:.3f}", va="center", fontsize=6.5)
        ax.set_xlim(0, 1.12)
        ax.set_title(titre)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(
        ypos, [f"{s} ({n})" for s, n in zip(res.scenario, res.n_variables, strict=False)], fontsize=9
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Étude d'ablation — même pipeline réentraîné pour chaque sous-ensemble de variables "
        "(entre parenthèses : nombre de variables)"
    )
    fig.tight_layout()
    save_fig(fig, out / "ablation_barplot.png")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--n-jobs", type=int, default=3)
    a = p.parse_args(argv)
    out = RESULTS / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X_train, X_test, y_train, y_test = load_split(a.data)
    toutes = list(X_train.columns)
    top = load_top_features().sort_values("rang")["variable"].tolist()
    log(f"Top SHAP (dépôt) : {top}")
    scen = scenarios(toutes, top)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    for nom, cols in scen.items():
        t1 = time.time()
        log(f"=== {nom} ({len(cols)} variables) ===")
        pipe = build_pipeline(cols)
        sc = cross_validate(pipe, X_train[cols], y_train, cv=cv, scoring=SCORING, n_jobs=a.n_jobs)
        pipe.fit(X_train[cols], y_train)
        mt = metriques(y_test, pipe.predict_proba(X_test[cols])[:, 1])
        X_w, y_w, imp = load_wisconsin(cols)
        mw = metriques(y_w, pipe.predict_proba(X_w)[:, 1])
        r = {"scenario": nom, "n_variables": len(cols), "variables": ";".join(cols)}
        for m in SCORING:
            r[f"cv_{m}_moyen"] = sc[f"test_{m}"].mean()
            r[f"cv_{m}_std"] = sc[f"test_{m}"].std()
        for k in ("recall", "precision", "f1", "specificite", "roc_auc", "fn", "fp"):
            r[f"test_{k}"] = mt[k]
        r["wisconsin_colonnes_imputees"] = len(imp)
        for k in ("recall", "precision", "f1", "specificite", "roc_auc", "fn", "fp"):
            r[f"wisconsin_{k}"] = mw[k]
        r["temps_s"] = time.time() - t1
        rows.append(r)
        log(
            f"  CV Recall={r['cv_recall_moyen']:.4f} AUC={r['cv_roc_auc_moyen']:.4f} | TEST Recall="
            f"{mt['recall']:.4f} AUC={mt['roc_auc']:.4f} FN={mt['fn']} | Wisconsin Recall={mw['recall']:.4f} "
            f"AUC={mw['roc_auc']:.4f} FN={mw['fn']} (imputées : {len(imp)}) | {r['temps_s']:.0f}s"
        )
    res = pd.DataFrame(rows)
    res.to_csv(out / "ablation_results.csv", index=False, float_format="%.6f")
    log(f"  -> {chemin_affiche(out / 'ablation_results.csv')}")

    tracer_barplot(res, out)

    # ---- Conclusion chiffrée sur area_worst
    base = res.set_index("scenario")
    a_ = base.loc["Toutes les variables"]
    s_ = base.loc["Sans area_worst"]
    auc_uni = roc_auc_score(y_train, X_train["area_worst"])
    conclusion = (
        f"Dépendance à area_worst. Seule, area_worst a une AUC univariée de {auc_uni:.6f} sur le TRAIN. "
        f"Avec les 40 variables : Recall test {a_.test_recall:.4f}, ROC-AUC test {a_.test_roc_auc:.6f}, "
        f"FN test {int(a_.test_fn)}. Sans area_worst : Recall test {s_.test_recall:.4f} "
        f"({s_.test_recall - a_.test_recall:+.4f}), ROC-AUC test {s_.test_roc_auc:.6f} "
        f"({s_.test_roc_auc - a_.test_roc_auc:+.6f}), FN test {int(s_.test_fn)} "
        f"({int(s_.test_fn - a_.test_fn):+d}). "
        f"Top 3 seul : Recall test {base.loc['Seulement top 3 SHAP'].test_recall:.4f}. "
        f"Sans le top 3 : Recall test {base.loc['Sans top 3 SHAP'].test_recall:.4f}, "
        f"sans le top 5 : {base.loc['Sans top 5 SHAP'].test_recall:.4f}. "
        f"Sur Wisconsin (variables communes uniquement, 0 imputation) : Recall "
        f"{base.loc['Seulement variables communes Wisconsin'].wisconsin_recall:.4f}, ROC-AUC "
        f"{base.loc['Seulement variables communes Wisconsin'].wisconsin_roc_auc:.4f}, FN "
        f"{int(base.loc['Seulement variables communes Wisconsin'].wisconsin_fn)} ; modèle complet : Recall "
        f"{a_.wisconsin_recall:.4f}, FN {int(a_.wisconsin_fn)}."
    )
    (out / "conclusion.txt").write_text(conclusion + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    show = [
        "scenario",
        "n_variables",
        "cv_recall_moyen",
        "cv_roc_auc_moyen",
        "test_recall",
        "test_roc_auc",
        "test_f1",
        "test_fn",
        "wisconsin_recall",
        "wisconsin_roc_auc",
        "wisconsin_fn",
        "wisconsin_colonnes_imputees",
    ]
    log("\n" + res[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log("\n" + conclusion)
    log(f"Terminé en {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
