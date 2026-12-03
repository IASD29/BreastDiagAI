"""
external_validation.py
======================
Validation externe du meilleur modèle BreastDiagAI sur le jeu Wisconsin (sklearn, 569 patients).

Démarche :
    1. Chargement de ``sklearn.datasets.load_breast_cancer``. Dans sklearn, 0 = malin et
       1 = bénin : on ré-encode en ``diagnosis = 1 - target`` pour retrouver la convention du
       projet (0 = bénin, 1 = malin).
    2. Correspondance EXPLICITE des noms de colonnes sklearn -> noms du modèle (dictionnaire
       ``CORRESPONDANCE``). Les colonnes manquantes ou en trop sont listées.
       Si une colonne attendue par le modèle manque, le script l'explique et s'arrête
       proprement (code de sortie 2), SAUF si l'option ``--imputer-manquantes`` est donnée :
       les colonnes absentes sont alors passées à NaN et remplacées par la médiane du TRAIN
       grâce au SimpleImputer déjà présent dans le pipeline (aucun ré-entraînement).
    3. Application de ``best_model.joblib`` tel quel (pas de ré-entraînement, seuil 0,5).
    4. Métriques : Accuracy, Recall, Précision, F1, Spécificité, ROC-AUC, PR-AUC, Brier,
       matrice de confusion, faux négatifs ; IC 95 % bootstrap (1000 tirages) pour Recall et
       ROC-AUC ; test de Kolmogorov-Smirnov par variable (décalage de distribution).
    5. Comparaison avec ``results/models/test_metrics.json`` (test interne).

Usage (depuis le dossier IASD08) :
    python src/external_validation.py --imputer-manquantes --data ../../fdd/breast_cancer_cleaned.csv

Auteur : IASD08 — Projet BreastDiagAI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explainability import (  # noqa: E402
    DEFAULT_REPO,
    DPI,
    RANDOM_STATE,
    ROOT,
    FichierManquantError,
    chemin_affiche,
    load_model,
    load_test_data,
    load_test_metrics,
    resoudre_chemin_donnees,
)

DEFAULT_OUT = ROOT / "results" / "external_validation"
SEUIL = 0.5

# Correspondance explicite nom sklearn -> nom du modèle BreastDiagAI
_MESURES = {
    "radius": "radius",
    "texture": "texture",
    "perimeter": "perimeter",
    "area": "area",
    "smoothness": "smoothness",
    "compactness": "compactness",
    "concavity": "concavity",
    "concave points": "concave_points",
    "symmetry": "symmetry",
    "fractal dimension": "fractal_dimension",
}
CORRESPONDANCE: dict[str, str] = {}
for _sk, _nous in _MESURES.items():
    CORRESPONDANCE[f"mean {_sk}"] = f"{_nous}_mean"
    CORRESPONDANCE[f"{_sk} error"] = f"{_nous}_se"
    CORRESPONDANCE[f"worst {_sk}"] = f"{_nous}_worst"


# ----------------------------------------------------------------------
# 1. DONNÉES EXTERNES
# ----------------------------------------------------------------------
def charger_wisconsin() -> tuple[pd.DataFrame, pd.Series]:
    """Charge Wisconsin (sklearn) et ré-encode la cible : malin = 1, bénin = 0."""
    ds = load_breast_cancer(as_frame=True)
    X = ds.data.copy()
    # sklearn : target_names = ['malignant', 'benign'] -> 0 = malin, 1 = bénin
    assert list(ds.target_names) == ["malignant", "benign"]
    y = (1 - ds.target).astype(int).rename("diagnosis")
    print(
        f"Wisconsin : {X.shape[0]} patients x {X.shape[1]} variables | "
        f"malins (1) = {int(y.sum())} ({y.mean():.1%}), bénins (0) = {int((y == 0).sum())}"
    )
    return X, y


def aligner_colonnes(X_ext: pd.DataFrame, colonnes_modele: list[str]) -> dict:
    """Renomme les colonnes sklearn avec CORRESPONDANCE et liste manquantes / en trop."""
    inconnues = [c for c in X_ext.columns if c not in CORRESPONDANCE]
    X = X_ext.rename(columns=CORRESPONDANCE)
    manquantes = [c for c in colonnes_modele if c not in X.columns]
    en_trop = [c for c in X.columns if c not in colonnes_modele]
    communes = [c for c in colonnes_modele if c in X.columns]
    print(
        f"Colonnes attendues par le modèle : {len(colonnes_modele)} | présentes dans Wisconsin : "
        f"{len(communes)} | manquantes : {len(manquantes)} | en trop : {len(en_trop)}"
    )
    if manquantes:
        print("  Manquantes :", ", ".join(manquantes))
    if en_trop or inconnues:
        print("  En trop / sans correspondance :", ", ".join(en_trop + inconnues))
    return {"X": X, "manquantes": manquantes, "en_trop": en_trop + inconnues, "communes": communes}


# ----------------------------------------------------------------------
# 2. MÉTRIQUES
# ----------------------------------------------------------------------
def calculer_metriques(y, proba, seuil: float = SEUIL) -> dict:
    """Toutes les métriques demandées pour un vecteur de probabilités de malignité."""
    y = np.asarray(y)
    pred = (proba >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "specificite": tn / (tn + fp) if tn + fp else float("nan"),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "brier": brier_score_loss(y, proba),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "faux_negatifs": int(fn),
        "faux_positifs": int(fp),
        "n_patients": int(len(y)),
        "n_malins": int(y.sum()),
    }


def bootstrap_ic(y, proba, n_boot: int = 1000, seed: int = RANDOM_STATE, seuil: float = SEUIL) -> dict:
    """IC 95 % (percentiles 2,5-97,5) par bootstrap stratifié pour le Recall et le ROC-AUC."""
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    rec, auc = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        yb, pb = y[idx], proba[idx]
        rec.append(recall_score(yb, (pb >= seuil).astype(int)))
        auc.append(roc_auc_score(yb, pb))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"n_bootstrap": n_boot, "recall_ic95": q(rec), "roc_auc_ic95": q(auc)}


def decalage_distribution(X_int: pd.DataFrame, X_ext: pd.DataFrame, communes: list[str]) -> pd.DataFrame:
    """Test de Kolmogorov-Smirnov à 2 échantillons par variable commune (interne vs Wisconsin)."""
    rows = []
    for c in communes:
        a, b = X_int[c].astype(float).values, X_ext[c].astype(float).values
        ks = ks_2samp(a, b)
        z = abs(a.mean()) < 0.1 and abs(a.std() - 1) < 0.1
        rows.append(
            {
                "variable": c,
                "ks_statistique": ks.statistic,
                "p_value": ks.pvalue,
                "decalage_significatif_5pct": bool(ks.pvalue < 0.05),
                "moyenne_interne": a.mean(),
                "moyenne_wisconsin": b.mean(),
                "ecart_type_interne": a.std(),
                "ecart_type_wisconsin": b.std(),
                "rapport_moyennes_ext_int": b.mean() / a.mean() if abs(a.mean()) > 1e-3 else np.nan,
                "echelle_interne": "centrée-réduite (z-score)" if z else "unités physiques",
            }
        )
    return pd.DataFrame(rows).sort_values("ks_statistique", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------
# 3. FIGURES
# ----------------------------------------------------------------------
def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {chemin_affiche(path)}")


def tracer_confusion(cm, out: Path) -> None:
    cm = np.array(cm)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    lab = ["Bénin (0)", "Malin (1)"]
    ConfusionMatrixDisplay(cm, display_labels=lab).plot(
        ax=axes[0], cmap="RdPu", colorbar=False, values_format="d"
    )
    axes[0].set_title("Effectifs — Wisconsin (validation externe)")
    ConfusionMatrixDisplay(cm / cm.sum(1, keepdims=True), display_labels=lab).plot(
        ax=axes[1], cmap="RdPu", colorbar=False, values_format=".1%"
    )
    axes[1].set_title("Normalisée par classe réelle")
    for ax in axes:
        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
    fig.suptitle(f"Matrice de confusion — faux négatifs (cancers ratés) = {cm[1, 0]}")
    fig.tight_layout()
    _save(fig, out / "confusion_matrix.png")


def tracer_roc(y, proba, auc, ic, out: Path) -> None:
    fpr, tpr, _ = roc_curve(y, proba)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(
        fpr, tpr, color="#c2185b", lw=2, label=f"Wisconsin : AUC = {auc:.4f} (IC95 % {ic[0]:.3f}–{ic[1]:.3f})"
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Hasard")
    ax.set_xlabel("Taux de faux positifs (1 − spécificité)")
    ax.set_ylabel("Taux de vrais positifs (Recall)")
    ax.set_title("Courbe ROC — validation externe Wisconsin")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    _save(fig, out / "roc_curve.png")


def tracer_pr(y, proba, pr_auc, out: Path) -> None:
    prec, rec, _ = precision_recall_curve(y, proba)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(rec, prec, color="#5c6bc0", lw=2, label=f"Wisconsin : PR-AUC = {pr_auc:.4f}")
    ax.axhline(np.mean(y), color="k", ls="--", lw=1, label=f"Prévalence = {np.mean(y):.3f}")
    ax.set_xlabel("Recall (sensibilité)")
    ax.set_ylabel("Précision (valeur prédictive positive)")
    ax.set_title("Courbe Précision-Rappel — validation externe")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    _save(fig, out / "pr_curve.png")


def tracer_calibration(y, proba, brier, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    frac, moy = calibration_curve(y, proba, n_bins=10, strategy="quantile")
    axes[0].plot(moy, frac, "o-", color="#c2185b", label=f"Modèle (Brier = {brier:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Calibration parfaite")
    axes[0].set_xlabel("Probabilité de malignité prédite (moyenne par classe de risque)")
    axes[0].set_ylabel("Proportion réelle de malins")
    axes[0].set_title("Courbe de calibration — Wisconsin")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].hist(
        [proba[np.asarray(y) == 0], proba[np.asarray(y) == 1]],
        bins=20,
        stacked=True,
        color=["#1e88e5", "#c2185b"],
        label=["Bénin réel", "Malin réel"],
    )
    axes[1].set_xlabel("Probabilité de malignité prédite")
    axes[1].set_ylabel("Nombre de patients")
    axes[1].set_title("Distribution des probabilités prédites")
    axes[1].legend()
    fig.tight_layout()
    _save(fig, out / "calibration_curve.png")


# ----------------------------------------------------------------------
# 4. COMPARAISON INTERNE / EXTERNE
# ----------------------------------------------------------------------
LIBELLES = {
    "accuracy": "Accuracy",
    "recall": "Recall (sensibilité)",
    "precision": "Précision",
    "f1": "F1",
    "specificite": "Spécificité",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "brier": "Brier score (plus bas = mieux)",
    "faux_negatifs": "Faux négatifs (cancers ratés)",
    "faux_positifs": "Faux positifs",
    "n_patients": "Nombre de patients",
    "n_malins": "Nombre de malins",
    "taux_faux_negatifs": "Taux de cancers ratés (FN / malins)",
}


def metriques_internes(test_metrics: dict, recalc: dict | None) -> dict:
    """Métriques internes : celles de test_metrics.json, complétées (spécificité, PR-AUC, Brier...)
    soit à partir de la matrice de confusion, soit par re-prédiction du test (sans ré-entraînement)."""
    (tn, fp), (fn, tp) = test_metrics["confusion_matrix"]
    m = {k: test_metrics[k] for k in ("accuracy", "recall", "precision", "f1", "roc_auc")}
    m.update(
        {
            "specificite": tn / (tn + fp),
            "faux_negatifs": fn,
            "faux_positifs": fp,
            "n_patients": tn + fp + fn + tp,
            "n_malins": fn + tp,
            "pr_auc": recalc["pr_auc"] if recalc else float("nan"),
            "brier": recalc["brier"] if recalc else float("nan"),
        }
    )
    return m


def comparer(interne: dict, externe: dict) -> pd.DataFrame:
    for m in (interne, externe):
        m["taux_faux_negatifs"] = m["faux_negatifs"] / m["n_malins"]
    rows = []
    for k, lib in LIBELLES.items():
        i, e = interne.get(k, np.nan), externe.get(k, np.nan)
        rows.append(
            {
                "metrique": lib,
                "interne_test": i,
                "externe_wisconsin": e,
                "ecart_externe_moins_interne": (
                    e - i if k not in ("n_patients", "n_malins", "faux_negatifs", "faux_positifs") else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main(argv=None) -> int:
    """Point d'entrée de la validation externe."""
    p = argparse.ArgumentParser(description="Validation externe sur Wisconsin (sklearn)")
    p.add_argument("--repo", default=str(DEFAULT_REPO), help="Chemin du dépôt BreastDiagAI")
    p.add_argument(
        "--data", default=None, help="CSV nettoyé interne (pour PR-AUC/Brier internes et test KS) ; optionnel"
    )
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Dossier de sortie")
    p.add_argument(
        "--imputer-manquantes",
        action="store_true",
        help="Remplacer les colonnes absentes de Wisconsin par la médiane du TRAIN "
        "(SimpleImputer du pipeline) au lieu de s'arrêter",
    )
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=RANDOM_STATE)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        pipe = load_model(a.repo)
        test_metrics = load_test_metrics(a.repo)
    except FichierManquantError as e:
        print(f"ERREUR : {e}", file=sys.stderr)
        return 1
    colonnes = list(pipe.named_steps["preprocess"].get_feature_names_out())

    X_raw, y = charger_wisconsin()
    al = aligner_colonnes(X_raw, colonnes)
    with open(out / "colonnes_alignement.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "correspondance_sklearn_vers_modele": CORRESPONDANCE,
                "manquantes": al["manquantes"],
                "en_trop": al["en_trop"],
                "imputees_par_mediane_train": al["manquantes"] if a.imputer_manquantes else [],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    if al["manquantes"] and not a.imputer_manquantes:
        print(
            f"\nARRÊT : {len(al['manquantes'])} variable(s) utilisée(s) par le modèle n'existent pas "
            "dans Wisconsin.\n"
            "  Ces variables ont été ajoutées par le dataset Kaggle (500 000 lignes) ; elles ne font\n"
            "  pas partie des 30 mesures morphométriques d'origine de Wisconsin (Street et al., 1993).\n"
            "  Le pipeline exige les 40 colonnes : on ne peut pas appliquer le modèle tel quel.\n"
            "  Option : relancer avec --imputer-manquantes (valeurs remplacées par la médiane du TRAIN\n"
            "  via le SimpleImputer du pipeline, sans ré-entraînement). Voir colonnes_alignement.json.",
            file=sys.stderr,
        )
        return 2

    X = al["X"].copy()
    for c in al["manquantes"]:
        X[c] = np.nan  # rempli par SimpleImputer(median) ajusté sur le TRAIN
    if al["manquantes"]:
        print(
            f"Mode --imputer-manquantes : {len(al['manquantes'])} colonnes imputées par la médiane du TRAIN."
        )
    X = X[colonnes].astype(np.float32)

    proba = pipe.predict_proba(X)[:, 1]
    ext = calculer_metriques(y, proba)
    ext["bootstrap"] = bootstrap_ic(y, proba, a.n_bootstrap, a.seed)
    ext["colonnes_imputees"] = al["manquantes"]
    ext["seuil_decision"] = SEUIL

    # Données internes (optionnel) : métriques complémentaires + test KS
    recalc, ks = None, None
    try:
        data_path = resoudre_chemin_donnees(Path(a.repo), a.data)
        _, X_test, _, y_test = load_test_data(data_path)
        p_int = pipe.predict_proba(X_test)[:, 1]
        recalc = calculer_metriques(y_test, p_int)
        recalc["bootstrap"] = bootstrap_ic(y_test.values, p_int, min(a.n_bootstrap, 200), a.seed)
        ks = decalage_distribution(X_test, X, al["communes"])
    except FichierManquantError as e:
        print(f"Remarque : données internes indisponibles ({e}) ; PR-AUC/Brier internes et test KS omis.")

    interne = metriques_internes(test_metrics, recalc)
    comp = comparer(interne, dict(ext))

    print("\nSorties :")
    with open(out / "metrics_external.json", "w", encoding="utf-8") as f:
        json.dump(
            {"externe_wisconsin": ext, "interne_recalcule": recalc},
            f,
            indent=2,
            ensure_ascii=False,
            default=float,
        )
    print(f"  -> {chemin_affiche(out / 'metrics_external.json')}")
    comp.to_csv(out / "comparison_internal_external.csv", index=False, float_format="%.6g")
    print(f"  -> {chemin_affiche(out / 'comparison_internal_external.csv')}")
    if ks is not None:
        ks.to_csv(out / "distribution_shift.csv", index=False, float_format="%.6g")
        print(f"  -> {chemin_affiche(out / 'distribution_shift.csv')}")
    tracer_confusion(ext["confusion_matrix"], out)
    tracer_roc(y, proba, ext["roc_auc"], ext["bootstrap"]["roc_auc_ic95"], out)
    tracer_pr(y, proba, ext["pr_auc"], out)
    tracer_calibration(y, proba, ext["brier"], out)

    pd.set_option("display.width", 200)
    print("\n=== INTERNE (test) vs EXTERNE (Wisconsin) ===")
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    b = ext["bootstrap"]
    print(
        f"\nIC 95 % bootstrap ({b['n_bootstrap']} tirages) : Recall {b['recall_ic95']} | "
        f"ROC-AUC {b['roc_auc_ic95']}"
    )
    if ks is not None:
        print(
            f"Variables avec décalage significatif (KS, p < 0,05) : "
            f"{int(ks.decalage_significatif_5pct.sum())} / {len(ks)}"
        )
        print(
            ks.head(10)[
                [
                    "variable",
                    "ks_statistique",
                    "p_value",
                    "moyenne_interne",
                    "moyenne_wisconsin",
                    "echelle_interne",
                ]
            ].to_string(index=False, float_format=lambda v: f"{v:.4g}")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
