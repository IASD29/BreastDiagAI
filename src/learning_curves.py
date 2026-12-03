"""
learning_curves.py — Tâche 5 (RSD19)
====================================
Courbes d'apprentissage et courbe de validation du pipeline BreastDiagAI.

Méthode :
    * Split identique à src/train_model.py ; seul le TRAIN est utilisé (le TEST reste intact).
    * Pipeline = configuration retenue par la tâche 4 (results/tuning/best_params.json) ou, à défaut,
      celle du dépôt (C=1, L2, balanced). Scaler et SMOTE sont dans le pipeline -> ajustés dans
      chaque fold sur la seule partie d'entraînement.
    * learning_curve : tailles de 5 % à 100 % de la partie d'entraînement des folds
      (10 points), StratifiedKFold(5), Recall et ROC-AUC, moyenne ± écart-type, train vs validation.
      Calculée sur tout le TRAIN (400 000 lignes ; 5 % = 16 000 lignes d'apprentissage).
    * validation_curve sur C (0,001 à 100, échelle log) : sur un sous-échantillon stratifié du TRAIN
      (défaut 80 000 lignes, comme la tâche 4) pour limiter le temps de calcul.
    * Diagnostic automatique : écart train - validation et niveau de la validation à 100 %.

Sorties : results/learning_curves/{learning_curve_recall.png, learning_curve_auc.png,
          validation_curve_C.png, learning_curves.csv, validation_curve_C.csv, diagnostic.txt}

Usage : python src/learning_curves.py [--data CSV] [--n-sub-vc 80000] [--n-jobs 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, learning_curve, validation_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    N_FOLDS,
    RANDOM_STATE,
    RESULTS,
    build_pipeline,
    chemin_affiche,
    load_split,
    log,
    save_fig,
    sous_echantillon,
)

TAILLES = np.linspace(0.05, 1.0, 10)
C_RANGE = np.logspace(-3, 2, 11)
METRIQUES = {"recall": "Recall (sensibilité)", "roc_auc": "ROC-AUC"}


def params_retenus() -> dict:
    f = RESULTS / "tuning" / "best_params.json"
    if f.is_file():
        with open(f, encoding="utf-8") as fh:
            bp = json.load(fh)["meilleurs_parametres"]
        log(f"Configuration de la tâche 4 : {bp}")
        return {k: bp[k] for k in ("C", "l1_ratio", "solver", "class_weight")}
    log("best_params.json absent : configuration du dépôt (C=1, L2, balanced)")
    return {"C": 1.0, "l1_ratio": 0.0, "solver": "lbfgs", "class_weight": "balanced"}


def diagnostic(df: pd.DataFrame) -> str:
    """Phrase de diagnostic à partir des points à 100 % des données."""
    phrases = []
    for m, lib in METRIQUES.items():
        d = df[df.metrique == m].iloc[-1]
        ecart = d.train_moyenne - d.validation_moyenne
        phrases.append((m, lib, d.train_moyenne, d.validation_moyenne, ecart))
    rec = phrases[0]
    if rec[3] < 0.90 and rec[2] < 0.90:
        verdict = "SOUS-APPRENTISSAGE : scores train et validation bas tous les deux"
    elif max(abs(p[4]) for p in phrases) > 0.02:
        verdict = "SUR-APPRENTISSAGE : écart train - validation supérieur à 2 points"
    else:
        verdict = "BONNE GÉNÉRALISATION : courbes train et validation confondues à un niveau très élevé"
    details = "; ".join(
        f"{lib} train = {tr:.6f}, validation = {va:.6f} (écart {ec:+.6f})" for _, lib, tr, va, ec in phrases
    )
    plateau = df[(df.metrique == "recall")]
    gain = plateau.validation_moyenne.iloc[-1] - plateau.validation_moyenne.iloc[0]
    if abs(gain) < 0.002:
        conclusion = "plateau atteint, ajouter des données n’améliorerait pas le modèle"
    else:
        conclusion = "le modèle profite encore de données supplémentaires"
    return (
        f"Diagnostic : {verdict}. À 100 % des données : {details}. "
        f"Gain de Recall en validation entre {int(plateau.n_exemples.iloc[0]):,} et "
        f"{int(plateau.n_exemples.iloc[-1]):,} exemples : {gain:+.6f} "
        f"({conclusion})."
    )


def tracer_lc(df: pd.DataFrame, m: str, out: Path, nom: str) -> None:
    d = df[df.metrique == m]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for part, col, lib in [
        ("train", "#1e88e5", "Entraînement"),
        ("validation", "#c2185b", "Validation (CV 5 folds)"),
    ]:
        mu, sd = d[f"{part}_moyenne"], d[f"{part}_ecart_type"]
        ax.plot(d.n_exemples, mu, "o-", color=col, label=lib)
        ax.fill_between(d.n_exemples, mu - sd, mu + sd, color=col, alpha=0.2)
    ax.set_xlabel("Nombre d'exemples d'entraînement (avant SMOTE)")
    ax.set_ylabel(METRIQUES[m])
    ax.set_title(f"Courbe d'apprentissage — {METRIQUES[m]} (moyenne ± écart-type)")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    save_fig(fig, out / nom)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--n-sub-vc", type=int, default=80_000)
    p.add_argument("--n-jobs", type=int, default=4)
    a = p.parse_args(argv)
    out = RESULTS / "learning_curves"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X_train, _, y_train, _ = load_split(a.data)
    cols = list(X_train.columns)
    prm = params_retenus()
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # ---- learning_curve (TRAIN complet)
    rows = []
    for m in METRIQUES:
        log(f"learning_curve ({m}) sur {len(X_train):,} lignes ...")
        n, tr, va = learning_curve(
            build_pipeline(cols, **prm),
            X_train,
            y_train,
            train_sizes=TAILLES,
            cv=cv,
            scoring=m,
            n_jobs=a.n_jobs,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        for i, ni in enumerate(n):
            rows.append(
                {
                    "metrique": m,
                    "fraction": TAILLES[i],
                    "n_exemples": int(ni),
                    "train_moyenne": tr[i].mean(),
                    "train_ecart_type": tr[i].std(),
                    "validation_moyenne": va[i].mean(),
                    "validation_ecart_type": va[i].std(),
                }
            )
    lc = pd.DataFrame(rows)
    lc.to_csv(out / "learning_curves.csv", index=False, float_format="%.6f")
    log(f"  -> {chemin_affiche(out / 'learning_curves.csv')}")
    tracer_lc(lc, "recall", out, "learning_curve_recall.png")
    tracer_lc(lc, "roc_auc", out, "learning_curve_auc.png")

    # ---- validation_curve sur C (sous-échantillon)
    X_s, y_s = sous_echantillon(X_train, y_train, a.n_sub_vc)
    log(f"validation_curve sur C, {len(X_s):,} lignes (sous-échantillon stratifié du TRAIN) ...")
    vrows = []
    for m in METRIQUES:
        tr, va = validation_curve(
            build_pipeline(cols, **prm),
            X_s,
            y_s,
            param_name="model__C",
            param_range=C_RANGE,
            cv=cv,
            scoring=m,
            n_jobs=a.n_jobs,
        )
        for i, c in enumerate(C_RANGE):
            vrows.append(
                {
                    "metrique": m,
                    "C": c,
                    "train_moyenne": tr[i].mean(),
                    "train_ecart_type": tr[i].std(),
                    "validation_moyenne": va[i].mean(),
                    "validation_ecart_type": va[i].std(),
                }
            )
    vc = pd.DataFrame(vrows)
    vc.to_csv(out / "validation_curve_C.csv", index=False, float_format="%.6f")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, m in zip(axes, METRIQUES, strict=False):
        d = vc[vc.metrique == m]
        for part, col, lib in [("train", "#1e88e5", "Entraînement"), ("validation", "#c2185b", "Validation")]:
            mu, sd = d[f"{part}_moyenne"], d[f"{part}_ecart_type"]
            ax.semilogx(d.C, mu, "o-", color=col, label=lib)
            ax.fill_between(d.C, mu - sd, mu + sd, color=col, alpha=0.2)
        ax.axvline(prm["C"], color="grey", ls="--", lw=1, label=f"C retenu = {prm['C']:g}")
        ax.set_xlabel("C (échelle log)")
        ax.set_ylabel(METRIQUES[m])
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    fig.suptitle("Courbe de validation sur C (moyenne ± écart-type, CV 5 folds)")
    save_fig(fig, out / "validation_curve_C.png")

    phrase = diagnostic(lc)
    (out / "diagnostic.txt").write_text(phrase + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    log("\n" + lc.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    log("\n" + vc.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    log("\n" + phrase)
    log(f"Terminé en {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
