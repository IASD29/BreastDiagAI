"""
calibration.py — Tâche 6 (RSD19)
================================
Calibration des probabilités de malignité : modèle brut vs CalibratedClassifierCV.

Méthode :
    * Modèle brut = results/models/best_model.joblib du dépôt (le modèle servi par l'API).
    * Modèles calibrés = CalibratedClassifierCV(pipeline identique au dépôt, method='sigmoid' ou
      'isotonic', cv=StratifiedKFold(5)) ajustés sur le TRAIN uniquement : dans chaque fold le
      pipeline (imputer + scaler + SMOTE + régression logistique) est ajusté sur 4/5 du TRAIN et le
      calibrateur sur le 1/5 restant -> aucune donnée de test, aucune fuite.
    * Évaluation sur le test interne ET sur Wisconsin (correspondance de colonnes de
      src/external_validation.py ; 10 variables absentes imputées par la médiane du TRAIN).
    * Courbe de fiabilité à 10 classes de largeur égale (strategy='uniform'), Brier score,
      log-loss, ECE (erreur de calibration attendue, 10 classes), Recall / Précision au seuil 0,5.

Sorties : results/calibration/{calibration_interne.png, calibration_wisconsin.png,
          calibration_metrics.csv, histogramme_probabilites.png, calibration_bins.csv},
          results/models/calibrated_{sigmoid,isotonic}.joblib

Usage : python src/calibration.py [--data CSV] [--n-jobs 3]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    N_FOLDS,
    RANDOM_STATE,
    RESULTS,
    build_pipeline,
    chemin_affiche,
    colonnes_modele,
    load_best_model,
    load_split,
    load_wisconsin,
    log,
    metriques,
    save_fig,
)

N_BINS = 10
COULEURS = {"Brut": "#424242", "Sigmoid (Platt)": "#1e88e5", "Isotonique": "#c2185b"}


def ece(y, p, n_bins: int = N_BINS) -> float:
    """Expected Calibration Error : moyenne pondérée |fréquence observée - probabilité moyenne|."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.sum() * abs(y[m].mean() - p[m].mean())
    return tot / len(y)


def tracer_fiabilite(probas: dict, y, titre: str, path: Path) -> list[dict]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.2, 1]})
    rows = []
    for nom, p in probas.items():
        frac, moy = calibration_curve(y, p, n_bins=N_BINS, strategy="uniform")
        b = brier_score_loss(y, p)
        axes[0].plot(moy, frac, "o-", color=COULEURS[nom], label=f"{nom} (Brier = {b:.4f})")
        counts = np.histogram(p, bins=np.linspace(0, 1, N_BINS + 1))[0]
        axes[1].bar(
            np.arange(N_BINS) + {"Brut": -0.27, "Sigmoid (Platt)": 0, "Isotonique": 0.27}[nom],
            counts,
            width=0.27,
            color=COULEURS[nom],
            label=nom,
        )
        idx = np.minimum((np.asarray(p) * N_BINS).astype(int), N_BINS - 1)
        for k in range(N_BINS):
            m = idx == k
            rows.append(
                {
                    "jeu": titre,
                    "modele": nom,
                    "classe_proba": f"[{k / N_BINS:.1f} ; {(k + 1) / N_BINS:.1f}[",
                    "n": int(m.sum()),
                    "proba_moyenne": float(np.asarray(p)[m].mean()) if m.any() else np.nan,
                    "frequence_malins": float(np.asarray(y)[m].mean()) if m.any() else np.nan,
                }
            )
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Calibration parfaite")
    axes[0].set_xlabel("Probabilité de malignité prédite (moyenne de la classe)")
    axes[0].set_ylabel("Fréquence observée de malins")
    axes[0].set_title(f"Courbe de fiabilité (10 classes) — {titre}")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_yscale("log")
    axes[1].set_xticks(range(N_BINS), [f"{k / 10:.1f}" for k in range(N_BINS)], fontsize=8)
    axes[1].set_xlabel("Borne inférieure de la classe de probabilité")
    axes[1].set_ylabel("Nombre de patients (échelle log)")
    axes[1].set_title("Effectif par classe de probabilité")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, path)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--n-jobs", type=int, default=3)
    a = p.parse_args(argv)
    out = RESULTS / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X_train, X_test, y_train, y_test = load_split(a.data)
    brut = load_best_model()
    cols = colonnes_modele(brut)
    X_w, y_w, imp = load_wisconsin(cols)
    log(f"Wisconsin : {len(X_w)} patients ; {len(imp)} colonnes imputées par la médiane du TRAIN")

    modeles = {"Brut": brut}
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for meth, nom in [("sigmoid", "Sigmoid (Platt)"), ("isotonic", "Isotonique")]:
        log(f"CalibratedClassifierCV(method='{meth}', cv=5) sur le TRAIN ...")
        cal = CalibratedClassifierCV(build_pipeline(cols), method=meth, cv=cv, n_jobs=a.n_jobs)
        cal.fit(X_train, y_train)
        joblib.dump(cal, RESULTS / "models" / f"calibrated_{meth}.joblib")
        modeles[nom] = cal

    probas = {"test interne": {}, "Wisconsin": {}}
    rows = []
    for jeu, Xe, ye in [("test interne", X_test, y_test), ("Wisconsin", X_w, y_w)]:
        for nom, mod in modeles.items():
            pr = mod.predict_proba(Xe)[:, 1]
            probas[jeu][nom] = pr
            m = metriques(ye, pr)
            rows.append(
                {
                    "jeu": jeu,
                    "modele": nom,
                    "brier": m["brier"],
                    "log_loss": log_loss(ye, np.clip(pr, 1e-15, 1 - 1e-15)),
                    "ece_10_classes": ece(ye, pr),
                    "roc_auc": m["roc_auc"],
                    "recall_seuil_0.5": m["recall"],
                    "precision_seuil_0.5": m["precision"],
                    "faux_negatifs_0.5": m["fn"],
                    "faux_positifs_0.5": m["fp"],
                    "proba_moyenne": float(pr.mean()),
                    "prevalence_reelle": float(np.mean(ye)),
                }
            )
    met = pd.DataFrame(rows)
    met.to_csv(out / "calibration_metrics.csv", index=False, float_format="%.6f")
    log(f"  -> {chemin_affiche(out / 'calibration_metrics.csv')}")

    bins = tracer_fiabilite(probas["test interne"], y_test, "test interne", out / "calibration_interne.png")
    bins += tracer_fiabilite(probas["Wisconsin"], y_w, "Wisconsin", out / "calibration_wisconsin.png")
    pd.DataFrame(bins).to_csv(out / "calibration_bins.csv", index=False, float_format="%.6f")

    # Histogramme des probabilités par classe réelle
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for i, (jeu, ye) in enumerate([("test interne", y_test), ("Wisconsin", y_w)]):
        for j, nom in enumerate(modeles):
            ax = axes[i, j]
            pr, ya = probas[jeu][nom], np.asarray(ye)
            ax.hist(
                [pr[ya == 0], pr[ya == 1]],
                bins=np.linspace(0, 1, 21),
                stacked=True,
                color=["#1e88e5", "#c2185b"],
                label=["Bénin réel", "Malin réel"],
            )
            ax.set_yscale("log")
            ax.set_title(f"{jeu} — {nom}", fontsize=10)
            if i == 1:
                ax.set_xlabel("Probabilité de malignité prédite")
            if j == 0:
                ax.set_ylabel("Patients (échelle log)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Distribution des probabilités prédites par classe réelle")
    fig.tight_layout()
    save_fig(fig, out / "histogramme_probabilites.png")

    pd.set_option("display.width", 220)
    log("\n" + met.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log(f"Terminé en {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
