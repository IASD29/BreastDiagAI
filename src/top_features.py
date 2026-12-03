"""
top_features.py
===============
Top 10 des variables du meilleur modèle BreastDiagAI, classées par moyenne de |SHAP| (tâche IASD08).

Entrée  : results/explainability/shap_values.csv (produit par src/explainability.py)
          + le dataset nettoyé pour lire les valeurs d'origine des mêmes patients.
Sorties : results/explainability/top_features.csv, top_features.md, top_features.png

Le sens de l'effet est déduit du signe de la corrélation de Pearson entre la valeur SHAP
d'une variable et la valeur de cette variable : positive -> une valeur élevée augmente le
risque de malignité prédit ; négative -> une valeur élevée le diminue.

Usage (depuis le dossier IASD08) :
    python src/top_features.py --data ../../fdd/breast_cancer_cleaned.csv

Auteur : IASD08 — Projet BreastDiagAI
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explainability import (  # noqa: E402
    DEFAULT_OUT,
    DEFAULT_REPO,
    DPI,
    TARGET_COL,
    FichierManquantError,
    chemin_affiche,
    resoudre_chemin_donnees,
    verifier_fichier,
)

AUGMENTE = "augmente le risque de malignité"
DIMINUE = "le diminue"
SEUIL_DOMINANCE = 0.50  # une variable portant > 50 % de l'importance totale est jugée dominante

# Interprétations cliniques prudentes. {sens} est remplacé selon le signe observé.
# Les 30 variables Wisconsin sont décrites d'après la littérature (Street et al., 1993) ;
# les 10 variables ajoutées par le dataset Kaggle n'ont pas de protocole de mesure documenté.
INTERPRETATIONS = {
    "radius_mean": (
        "Le rayon moyen des noyaux cellulaires reflète la taille des cellules ; des noyaux plus grands sont "
        "classiquement associés à un risque accru de malignité."
    ),
    "texture_mean": (
        "La texture (écart-type des niveaux de gris) traduit l'hétérogénéité de la chromatine ; une texture "
        "plus irrégulière est habituellement associée à la malignité."
    ),
    "perimeter_mean": (
        "Le périmètre moyen des noyaux augmente avec leur taille ; des noyaux plus grands sont généralement "
        "associés à un risque accru de malignité."
    ),
    "area_mean": (
        "La surface moyenne des noyaux est un indicateur de taille cellulaire, habituellement plus élevée "
        "dans les tumeurs malignes."
    ),
    "smoothness_mean": (
        "La régularité locale du contour nucléaire ; un contour moins lisse est habituellement observé dans "
        "les lésions malignes."
    ),
    "compactness_mean": (
        "La compacité (périmètre²/surface) décrit la forme du noyau ; des noyaux moins arrondis sont souvent"
        " associés à la malignité."
    ),
    "concavity_mean": (
        "La profondeur des concavités du contour nucléaire ; des contours plus creusés sont associés à un "
        "risque accru de malignité."
    ),
    "concave_points_mean": (
        "Le nombre de points concaves du contour ; des contours plus irréguliers sont associés à la "
        "malignité."
    ),
    "symmetry_mean": "La symétrie du noyau ; une asymétrie marquée est un signe cytologique d'atypie.",
    "fractal_dimension_mean": (
        "La dimension fractale mesure la complexité du contour ; son lien avec la malignité est faible dans "
        "la littérature."
    ),
    "radius_se": (
        "La variabilité du rayon entre noyaux (erreur standard) traduit l'anisocaryose, un signe d'atypie "
        "cellulaire."
    ),
    "texture_se": "La variabilité de la texture entre noyaux ; son intérêt diagnostique isolé est limité.",
    "perimeter_se": (
        "La variabilité du périmètre entre noyaux traduit l'hétérogénéité de taille cellulaire, un signe "
        "d'atypie."
    ),
    "area_se": (
        "La variabilité de la surface entre noyaux traduit l'anisocaryose, souvent plus marquée dans les "
        "tumeurs malignes."
    ),
    "smoothness_se": (
        "La variabilité de la régularité du contour ; son intérêt diagnostique isolé est limité."
    ),
    "compactness_se": (
        "La variabilité de la compacité entre noyaux ; son intérêt diagnostique isolé est limité."
    ),
    "concavity_se": (
        "La variabilité de la concavité entre noyaux ; son intérêt diagnostique isolé est limité."
    ),
    "concave_points_se": (
        "La variabilité du nombre de points concaves entre noyaux ; son intérêt diagnostique isolé est "
        "limité."
    ),
    "symmetry_se": "La variabilité de la symétrie entre noyaux ; son intérêt diagnostique isolé est limité.",
    "fractal_dimension_se": (
        "La variabilité de la dimension fractale entre noyaux ; son intérêt diagnostique isolé est limité."
    ),
    "radius_worst": (
        "Le rayon des noyaux les plus atypiques (3 plus grandes valeurs) ; des valeurs élevées sont "
        "associées à un risque accru de malignité."
    ),
    "texture_worst": (
        "La texture des noyaux les plus atypiques ; une chromatine plus hétérogène est habituellement "
        "associée à la malignité."
    ),
    "perimeter_worst": (
        "Le périmètre des noyaux les plus atypiques ; des valeurs élevées sont classiquement associées à la "
        "malignité."
    ),
    "area_worst": (
        "Une surface tumorale élevée dans les cellules les plus atypiques est associée à un risque accru de "
        "malignité."
    ),
    "smoothness_worst": (
        "La régularité du contour des noyaux les plus atypiques ; des contours irréguliers évoquent la "
        "malignité."
    ),
    "compactness_worst": (
        "La compacité des noyaux les plus atypiques ; des formes irrégulières sont associées à la malignité."
    ),
    "concavity_worst": (
        "La concavité des noyaux les plus atypiques ; des contours très creusés sont associés à un risque "
        "accru de malignité."
    ),
    "concave_points_worst": (
        "Les points concaves des noyaux les plus atypiques, l'un des marqueurs les plus discriminants sur "
        "les données Wisconsin d'origine."
    ),
    "symmetry_worst": (
        "La symétrie des noyaux les plus atypiques ; une asymétrie marquée est un signe d'atypie."
    ),
    "fractal_dimension_worst": (
        "La complexité du contour des noyaux les plus atypiques ; lien modéré avec la malignité dans la "
        "littérature."
    ),
    "cell_density": (
        "La densité cellulaire ; une prolifération plus dense peut évoquer une lésion maligne (variable sans"
        " protocole de mesure documenté)."
    ),
    "nucleus_size": (
        "La taille du noyau ; une augmentation de taille nucléaire est un critère cytologique classique de "
        "malignité (variable non documentée)."
    ),
    "nucleus_texture": (
        "La texture nucléaire ; une chromatine hétérogène est un critère d'atypie (variable non documentée)."
    ),
    "mitosis_rate": (
        "Le taux de mitoses reflète la prolifération cellulaire ; un index mitotique élevé est un critère "
        "reconnu de grade et de malignité."
    ),
    "tumor_border_irregularity": (
        "L'irrégularité des bords tumoraux ; des bords irréguliers ou infiltrants évoquent une lésion "
        "maligne."
    ),
    "chromatin_density": (
        "La densité de la chromatine ; une hyperchromasie est un critère d'atypie nucléaire (variable non "
        "documentée)."
    ),
    "cell_variation": (
        "La variabilité cellulaire (pléomorphisme) ; un pléomorphisme marqué est associé à la malignité "
        "(variable non documentée)."
    ),
    "nuclear_variation": (
        "La variabilité nucléaire (anisocaryose) ; une forte hétérogénéité des noyaux est un critère "
        "d'atypie."
    ),
    "cytoplasm_ratio": (
        "Le rapport noyau/cytoplasme ; un rapport élevé est un critère cytologique de malignité (variable "
        "non documentée)."
    ),
    "cell_clump_thickness": (
        "L'épaisseur des amas cellulaires ; des amas épais et pluristratifiés sont associés à la malignité."
    ),
}


# Variables du dataset dont la distribution est centrée-réduite (moyenne ~0, écart-type ~1) :
# probablement générées artificiellement, leur interprétation physique est donc fragile.
def est_centree_reduite(x: pd.Series) -> bool:
    """Vrai si la variable ressemble à un z-score (moyenne ≈ 0 et écart-type ≈ 1)."""
    return abs(x.mean()) < 0.1 and abs(x.std() - 1) < 0.1


def charger_shap(out: Path) -> pd.DataFrame:
    """Charge shap_values.csv (index = index des patients dans le dataset nettoyé)."""
    path = verifier_fichier(
        out / "shap_values.csv", "Fichier shap_values.csv", "lancer d'abord  python src/explainability.py"
    )
    return pd.read_csv(path, index_col="index_dataset")


def charger_valeurs(data_path: Path, index: pd.Index, features: list[str]) -> pd.DataFrame:
    """Valeurs d'origine des variables pour les patients expliqués (même index que les SHAP)."""
    df = pd.read_csv(data_path, usecols=features)
    return df.loc[index, features].astype(np.float64)


def classer_variables(shap_df: pd.DataFrame, X: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Classe les variables par moyenne de |SHAP| et ajoute sens de l'effet et interprétation.

    Retour : DataFrame avec rang, variable, importance_shap_moyenne, pourcentage_importance,
    correlation_shap_valeur, sens_effet, interpretation_clinique.
    """
    features = list(X.columns)
    imp = shap_df[features].abs().mean()
    total = imp.sum()
    rows = []
    for f in imp.sort_values(ascending=False).index:
        corr = np.corrcoef(shap_df[f].values, X[f].values)[0, 1] if X[f].std() > 0 else 0.0
        sens = AUGMENTE if corr > 0 else DIMINUE
        txt = INTERPRETATIONS.get(f, "Interprétation clinique non documentée.")
        if corr < 0:
            txt += (
                " Ici, le modèle associe pourtant une valeur élevée à un risque légèrement plus "
                "faible : effet contre-intuitif, probablement dû à la colinéarité avec les autres "
                "mesures de taille (ajustement « toutes choses égales par ailleurs ») ou au bruit, "
                "à ne pas interpréter isolément."
            )
        if est_centree_reduite(X[f]):
            txt += " Variable fournie déjà centrée-réduite dans le dataset : prudence sur son sens physique."
        rows.append(
            {
                "variable": f,
                "importance_shap_moyenne": imp[f],
                "pourcentage_importance": 100 * imp[f] / total,
                "correlation_shap_valeur": corr,
                "sens_effet": sens,
                "interpretation_clinique": txt,
            }
        )
    res = pd.DataFrame(rows)
    res.insert(0, "rang", np.arange(1, len(res) + 1))
    return res.head(top) if top else res


def variables_dominantes(classement_complet: pd.DataFrame) -> list[str]:
    """Remarques sur les variables qui portent l'essentiel de l'importance (risque de dépendance)."""
    notes = []
    for _, r in classement_complet.iterrows():
        if r.pourcentage_importance / 100 >= SEUIL_DOMINANCE:
            second = classement_complet.iloc[1]
            ratio = r.importance_shap_moyenne / second.importance_shap_moyenne
            notes.append(
                f"⚠️ Variable dominante : **{r.variable}** porte {r.pourcentage_importance:.1f} % de "
                f"l'importance SHAP totale, soit {ratio:.0f} fois plus que la 2e variable "
                f"({second.variable}). Le modèle dépend presque entièrement de cette mesure : "
                f"une erreur de mesure, un changement d'unité ou de protocole d'acquisition sur "
                f"{r.variable} suffirait à faire basculer le diagnostic, et les autres variables ne "
                f"peuvent pas compenser. Sur ce dataset, {r.variable} est quasi séparatrice à elle "
                f"seule (cf. notebook 03, section 11.2), ce qui explique des scores proches de 1 "
                f"mais limite la portée clinique du modèle."
            )
    return notes


def ecrire_markdown(top: pd.DataFrame, notes: list[str], n_patients: int, path: Path) -> Path:
    """Écrit top_features.md : tableau Markdown + remarques."""
    lignes = [
        "# Top 10 des variables — importance SHAP",
        "",
        f"Classement par moyenne de |SHAP| (log-odds de malignité) sur {n_patients:,} patients "
        "du jeu de test (échantillon stratifié). Modèle : Régression Logistique (best_model.joblib).",
        "",
        "| Rang | Variable | Importance SHAP moyenne | % importance | Sens de l'effet "
        "| Interprétation clinique |",
        "|---:|---|---:|---:|---|---|",
    ]
    for _, r in top.iterrows():
        lignes.append(
            f"| {r.rang} | `{r.variable}` | {r.importance_shap_moyenne:.4f} | "
            f"{r.pourcentage_importance:.2f} % | {r.sens_effet} | {r.interpretation_clinique} |"
        )
    lignes += [
        "",
        f"Les 10 premières variables cumulent {top.pourcentage_importance.sum():.2f} % "
        "de l'importance SHAP totale.",
        "",
    ]
    if notes:
        lignes += ["## Remarques", ""] + [n + "\n" for n in notes]
    lignes += [
        "Ces interprétations sont descriptives : elles expliquent le comportement du modèle, "
        "pas une relation de causalité, et ne remplacent pas l'avis d'un anatomopathologiste."
    ]
    path.write_text("\n".join(lignes), encoding="utf-8")
    print(f"  -> {chemin_affiche(path)}")
    return path


def tracer(top: pd.DataFrame, path: Path) -> Path:
    """Barres horizontales colorées selon le sens de l'effet (échelle log : area_worst écrase le reste)."""
    d = top.iloc[::-1]
    couleurs = ["#c2185b" if s == AUGMENTE else "#1e88e5" for s in d.sens_effet]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(d.variable, d.importance_shap_moyenne, color=couleurs)
    for i, (v, p) in enumerate(zip(d.importance_shap_moyenne, d.pourcentage_importance, strict=False)):
        ax.text(v * 1.1, i, f"{v:.3f}  ({p:.2f} %)", va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(right=d.importance_shap_moyenne.max() * 20)
    ax.set_xlabel("Moyenne de |valeur SHAP| (log-odds, échelle logarithmique)")
    ax.set_ylabel("Variable")
    ax.set_title("Top 10 des variables par importance SHAP")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color="#c2185b", label="Valeur élevée → augmente le risque de malignité"),
            Patch(color="#1e88e5", label="Valeur élevée → diminue le risque"),
        ],
        loc="lower right",
    )
    ax.grid(axis="x", alpha=0.3, which="both")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {chemin_affiche(path)}")
    return path


def main(argv=None) -> int:
    """Point d'entrée : lit les SHAP, produit top_features.csv / .md / .png."""
    p = argparse.ArgumentParser(description="Top 10 des variables par importance SHAP")
    p.add_argument("--repo", default=str(DEFAULT_REPO), help="Chemin du dépôt BreastDiagAI")
    p.add_argument("--data", default=None, help="CSV nettoyé (breast_cancer_cleaned.csv)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Dossier results/explainability")
    p.add_argument("--top", type=int, default=10, help="Nombre de variables retenues")
    a = p.parse_args(argv)
    out = Path(a.out)
    try:
        shap_df = charger_shap(out)
        data_path = resoudre_chemin_donnees(Path(a.repo), a.data)
    except FichierManquantError as e:
        print(f"ERREUR : {e}", file=sys.stderr)
        return 1
    features = [c for c in shap_df.columns if c not in ("diagnosis", "proba_malin", TARGET_COL)]
    X = charger_valeurs(data_path, shap_df.index, features)

    complet = classer_variables(shap_df, X, top=0)
    top = complet.head(a.top)
    notes = variables_dominantes(complet)

    print("Sorties :")
    top.drop(columns="correlation_shap_valeur").to_csv(
        out / "top_features.csv", index=False, float_format="%.6g"
    )
    print(f"  -> {chemin_affiche(out / 'top_features.csv')}")
    complet.to_csv(out / "importance_shap_toutes_variables.csv", index=False, float_format="%.6g")
    ecrire_markdown(top, notes, len(shap_df), out / "top_features.md")
    tracer(top, out / "top_features.png")

    pd.set_option("display.width", 200)
    print(
        "\n"
        + top[
            ["rang", "variable", "importance_shap_moyenne", "pourcentage_importance", "sens_effet"]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )
    for n in notes:
        print("\n" + n.replace("**", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
