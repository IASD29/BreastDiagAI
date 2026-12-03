"""
threshold_analysis.py — Tâche 7 (RSD19)
=======================================
Analyse du seuil de décision du modèle BreastDiagAI (best_model.joblib, servi par l'API).

Méthode :
    * Seuils de 0,01 à 0,99 (pas 0,01) : Recall, Précision, F1, Spécificité, FN, FP
      sur le test interne ET sur Wisconsin.
    * Trois seuils proposés, CHOISIS SUR UNE VALIDATION (jamais sur le test ni sur Wisconsin) :
      probabilités « out-of-fold » du TRAIN obtenues par cross_val_predict (StratifiedKFold 5)
      avec le même pipeline que best_model.joblib (scaler + SMOTE ré-ajustés dans chaque fold).
        1. défaut 0,5 ;
        2. seuil qui maximise le F1 en validation ;
        3. seuil le plus HAUT garantissant Recall >= 0,99 en validation.
    * Seuil recommandé pour l'API = le plus BAS des trois (priorité clinique au Recall : un cancer
      raté coûte plus qu'une biopsie inutile), avec son effet sur le test et sur Wisconsin.
    * Information a posteriori (NON utilisée pour le choix) : seuil qu'il aurait fallu sur
      Wisconsin pour y atteindre Recall >= 0,99, et son coût en faux positifs.

Sorties : results/threshold/{precision_recall_vs_threshold.png, pr_curve_seuils.png,
          threshold_table.csv, recommended_threshold.json, seuils_proposes.csv}

Usage : python src/threshold_analysis.py [--data CSV] [--n-jobs 3]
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
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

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

SEUILS = np.round(np.arange(0.01, 1.00, 0.01), 2)
RECALL_CIBLE = 0.99


def table_seuils(y, proba, jeu: str) -> pd.DataFrame:
    rows = []
    for s in SEUILS:
        m = metriques(y, proba, s)
        rows.append(
            {
                "jeu": jeu,
                "seuil": s,
                "recall": m["recall"],
                "precision": m["precision"],
                "f1": m["f1"],
                "specificite": m["specificite"],
                "faux_negatifs": m["fn"],
                "faux_positifs": m["fp"],
                "vrais_positifs": m["tp"],
                "vrais_negatifs": m["tn"],
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None)
    p.add_argument("--n-jobs", type=int, default=3)
    a = p.parse_args(argv)
    out = RESULTS / "threshold"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X_train, X_test, y_train, y_test = load_split(a.data)
    model = load_best_model()
    cols = colonnes_modele(model)
    X_w, y_w, _ = load_wisconsin(cols)

    log("Probabilités out-of-fold sur le TRAIN (validation pour choisir les seuils) ...")
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    p_val = cross_val_predict(
        build_pipeline(cols), X_train, y_train, cv=cv, method="predict_proba", n_jobs=a.n_jobs
    )[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    p_w = model.predict_proba(X_w)[:, 1]

    tv, tt, tw = (
        table_seuils(y_train, p_val, "validation (OOF TRAIN)"),
        table_seuils(y_test, p_test, "test interne"),
        table_seuils(y_w, p_w, "Wisconsin"),
    )
    table = pd.concat([tv, tt, tw], ignore_index=True)
    table.to_csv(out / "threshold_table.csv", index=False, float_format="%.6f")
    log(f"  -> {chemin_affiche(out / 'threshold_table.csv')}")

    s_f1 = float(tv.loc[tv.f1.idxmax(), "seuil"])
    ok = tv[tv.recall >= RECALL_CIBLE]
    s_rec = float(ok.seuil.max())
    proposes = {"defaut_0.5": 0.5, "max_F1_validation": s_f1, f"recall_{RECALL_CIBLE}_validation": s_rec}
    nom_reco = min(proposes, key=proposes.get)
    s_reco = proposes[nom_reco]

    fn_w_05 = int(tw.loc[tw.seuil == 0.5, "faux_negatifs"].iloc[0])
    rows = []
    for nom, s in proposes.items():
        for jeu, t in [("validation (OOF TRAIN)", tv), ("test interne", tt), ("Wisconsin", tw)]:
            r = t.loc[np.isclose(t.seuil, s)].iloc[0].to_dict()
            r.update({"seuil_propose": nom})
            if jeu == "Wisconsin":
                r["cancers_recuperes_vs_0.5"] = fn_w_05 - int(r["faux_negatifs"])
            rows.append(r)
    prop = pd.DataFrame(rows)[
        [
            "seuil_propose",
            "seuil",
            "jeu",
            "recall",
            "precision",
            "f1",
            "specificite",
            "faux_negatifs",
            "faux_positifs",
            "cancers_recuperes_vs_0.5",
        ]
    ]
    prop.to_csv(out / "seuils_proposes.csv", index=False, float_format="%.6f")

    # Information a posteriori (Wisconsin), non utilisée pour choisir
    okw = tw[tw.recall >= RECALL_CIBLE]
    post = None
    if len(okw):
        rw = okw.loc[okw.seuil.idxmax()]
        post = {
            "seuil": float(rw.seuil),
            "recall": float(rw.recall),
            "faux_negatifs": int(rw.faux_negatifs),
            "faux_positifs": int(rw.faux_positifs),
            "specificite": float(rw.specificite),
        }

    def resume(t, s):
        r = t.loc[np.isclose(t.seuil, s)].iloc[0]
        return {
            k: (int(r[k]) if k in ("faux_negatifs", "faux_positifs") else float(r[k]))
            for k in ("recall", "precision", "f1", "specificite", "faux_negatifs", "faux_positifs")
        }

    reco = {
        "seuil_recommande": s_reco,
        "nom": nom_reco,
        "regle": "plus bas des 3 seuils proposés (priorité au Recall), seuils choisis sur les probabilités "
        "out-of-fold du TRAIN (CV 5 folds), jamais sur le test ni sur Wisconsin",
        "seuils_proposes": proposes,
        "validation_oof": {n: resume(tv, s) for n, s in proposes.items()},
        "test_interne": {n: resume(tt, s) for n, s in proposes.items()},
        "wisconsin": {
            n: {**resume(tw, s), "cancers_recuperes_vs_0.5": fn_w_05 - resume(tw, s)["faux_negatifs"]}
            for n, s in proposes.items()
        },
        "wisconsin_faux_negatifs_seuil_0.5": fn_w_05,
        "wisconsin_a_posteriori_recall_0.99": (
            post if post else "aucun seuil entre 0.01 et 0.99 n'atteint Recall >= 0.99 sur Wisconsin"
        ),
        "wisconsin_meilleur_seuil_balaye": {
            "seuil": float(tw.loc[tw.faux_negatifs.idxmin(), "seuil"]),
            "faux_negatifs": int(tw.faux_negatifs.min()),
            "faux_positifs": int(tw.loc[tw.faux_negatifs.idxmin(), "faux_positifs"]),
            "cancers_recuperes_vs_0.5": fn_w_05 - int(tw.faux_negatifs.min()),
            "remarque": "information a posteriori, NON utilisable pour choisir le seuil",
        },
        "wisconsin_proba_des_cancers_rates_au_seuil_0.5": {
            "n": fn_w_05,
            "mediane": float(np.median(p_w[(np.asarray(y_w) == 1) & (p_w < 0.5)])),
            "max": float(np.max(p_w[(np.asarray(y_w) == 1) & (p_w < 0.5)])),
            "n_inferieur_0.01": int(((np.asarray(y_w) == 1) & (p_w < 0.01)).sum()),
        },
        "remarque": "Le seuil recommandé est lu par l'API (app/backend/services/prediction_service.py).",
    }
    with open(out / "recommended_threshold.json", "w", encoding="utf-8") as f:
        json.dump(reco, f, indent=2, ensure_ascii=False)
    log(f"  -> {chemin_affiche(out / 'recommended_threshold.json')}")

    # ---- Figures
    marques = [
        (0.5, "Défaut 0,5", "#424242"),
        (s_f1, f"Max F1 = {s_f1:.2f}", "#1e88e5"),
        (s_rec, f"Recall ≥ 0,99 = {s_rec:.2f}", "#c2185b"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    for ax, (jeu, t) in zip(
        axes, [("Validation (OOF TRAIN)", tv), ("Test interne", tt), ("Wisconsin", tw)], strict=False
    ):
        for col, lib, c in [
            ("recall", "Recall", "#c2185b"),
            ("precision", "Précision", "#1e88e5"),
            ("f1", "F1", "#43a047"),
            ("specificite", "Spécificité", "#fb8c00"),
        ]:
            ax.plot(t.seuil, t[col], color=c, lw=2, label=lib)
        for s, _lib, c in marques:
            ax.axvline(s, color=c, ls="--", lw=1)
        ax.set_title(jeu)
        ax.set_xlabel("Seuil de décision (probabilité de malignité)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower center", fontsize=8)
    axes[2].text(
        0.02,
        0.05,
        "\n".join(f"-- {lib}" for _, lib, _ in marques),
        transform=axes[2].transAxes,
        fontsize=8,
        va="bottom",
    )
    fig.suptitle("Recall, Précision, F1 et Spécificité en fonction du seuil")
    fig.tight_layout()
    save_fig(fig, out / "precision_recall_vs_threshold.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (jeu, y, pr, t) in zip(
        axes, [("Test interne", y_test, p_test, tt), ("Wisconsin", y_w, p_w, tw)], strict=False
    ):
        prec, rec, _ = precision_recall_curve(y, pr)
        ax.plot(rec, prec, color="#5c6bc0", lw=2, label="Courbe PR")
        for s, lib, c in marques:
            r = t.loc[np.isclose(t.seuil, s)].iloc[0]
            ax.scatter(
                r.recall,
                r.precision,
                s=70,
                color=c,
                zorder=5,
                label=f"{lib} : R={r.recall:.3f}, P={r.precision:.3f}, FN={int(r.faux_negatifs)}",
            )
        ax.set_xlabel("Recall (sensibilité)")
        ax.set_ylabel("Précision")
        ax.set_title(f"Courbe Précision-Rappel — {jeu}")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, out / "pr_curve_seuils.png")

    pd.set_option("display.width", 220)
    log("\nSeuils proposés :")
    log(prop.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log(f"\nSeuil recommandé : {s_reco} ({nom_reco}) | Wisconsin FN à 0,5 = {fn_w_05}")
    if post:
        log(
            f"A posteriori sur Wisconsin, Recall >= 0,99 exigerait un seuil <= {post['seuil']} "
            f"(FP = {post['faux_positifs']})"
        )
    else:
        log("A posteriori : aucun seuil de 0,01 à 0,99 n'atteint Recall >= 0,99 sur Wisconsin")
    log(f"Wisconsin, meilleur seuil balayé (a posteriori) : {reco['wisconsin_meilleur_seuil_balaye']}")
    log(f"Probabilités des cancers ratés à 0,5 : {reco['wisconsin_proba_des_cancers_rates_au_seuil_0.5']}")
    log(f"Terminé en {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
