"""
explainability.py
=================
Explicabilité SHAP du meilleur modèle BreastDiagAI (tâche IASD08).

Démarche :
    1. Chargement du pipeline exporté ``results/models/best_model.joblib``
       (ColumnTransformer[SimpleImputer médiane + RobustScaler] -> SMOTE -> modèle).
    2. Reproduction EXACTE du split de ``src/train_model.py`` (float32, test_size=0.20,
       stratify=y, random_state=42) puis vérification que le modèle redonne la
       matrice de confusion de ``test_metrics.json`` (preuve que c'est bien le même test).
    3. SMOTE n'intervient pas à la prédiction : on récupère le préprocesseur
       (imputer + scaler) et le classifieur, on transforme X_test avec le préprocesseur,
       puis on explique le classifieur dans l'espace transformé.
         * modèle linéaire (Régression Logistique) -> shap.LinearExplainer
         * modèle à arbres (XGBoost, Random Forest, ...) -> shap.TreeExplainer
         * autre -> shap.KernelExplainer (lent : petit échantillon)
       Le fond (background) est un échantillon de 100 à 200 lignes du TRAIN seulement.
    4. Figures (PNG 300 dpi, en français) et valeurs SHAP exportées dans results/explainability/.

Les valeurs SHAP d'un modèle logistique sont exprimées en log-odds de malignité
(une valeur positive pousse vers « malin », une valeur négative vers « bénin »).

Usage (depuis le dossier IASD08) :
    python src/explainability.py --repo ../../../BreastDiagAI \
        --data ../../fdd/breast_cancer_cleaned.csv --out results/explainability

Auteur : IASD08 — Projet BreastDiagAI
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

# ----------------------------------------------------------------------
# PARAMÈTRES (identiques à src/train_model.py du dépôt)
# ----------------------------------------------------------------------
TARGET_COL = "diagnosis"
RANDOM_STATE = 42
TEST_SIZE = 0.20
DPI = 300

# Racine du livrable IASD08 (dossier parent de src/)
ROOT = Path(__file__).resolve().parents[1]
# Valeurs par défaut, surchargeables par variables d'environnement ou par la ligne de commande
# Si les scripts sont dans le dépôt BreastDiagAI (src/), le dépôt est ROOT ; sinon le livrable
# autonome IASD08 cherche le dépôt cloné à côté (../../../BreastDiagAI).
_DANS_DEPOT = (ROOT / "results" / "models" / "best_model.joblib").is_file()
DEFAULT_REPO = Path(
    os.environ.get("BREASTDIAG_REPO", ROOT if _DANS_DEPOT else ROOT.parents[2] / "BreastDiagAI")
)
DEFAULT_DATA = os.environ.get("BREASTDIAG_DATA")
DEFAULT_OUT = ROOT / "results" / "explainability"

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": DPI, "font.size": 10})


class FichierManquantError(FileNotFoundError):
    """Erreur levée quand un fichier indispensable (modèle, données, métriques) est absent."""


def chemin_affiche(p: str | Path) -> str:
    """Retourne un chemin relatif au dossier IASD08 (pour ne jamais afficher de chemin personnel)."""
    try:
        return os.path.relpath(Path(p).resolve(), ROOT)
    except ValueError:
        return Path(p).name


def verifier_fichier(p: str | Path, description: str, aide: str = "") -> Path:
    """Vérifie qu'un fichier existe, sinon lève FichierManquantError avec un message clair."""
    p = Path(p)
    if not p.is_file():
        msg = f"{description} introuvable : {chemin_affiche(p)}"
        if aide:
            msg += f"\n  -> {aide}"
        raise FichierManquantError(msg)
    return p


def resoudre_chemin_donnees(repo: Path, data: str | Path | None) -> Path:
    """Détermine le CSV nettoyé : --data, sinon variable BREASTDIAG_DATA, sinon
    ``<repo>/data/processed/breast_cancer_cleaned.csv``, sinon ``../../fdd/breast_cancer_cleaned.csv``
    (relatif au livrable autonome).
    """
    if data:  # chemin donné explicitement : il doit exister
        return verifier_fichier(data, "Dataset nettoyé (option --data)")
    candidats = [
        DEFAULT_DATA,
        repo / "data" / "processed" / "breast_cancer_cleaned.csv",
        ROOT.parents[1] / "fdd" / "breast_cancer_cleaned.csv",
    ]
    for c in candidats:
        if c and Path(c).is_file():
            return Path(c)
    raise FichierManquantError(
        "Dataset nettoyé breast_cancer_cleaned.csv introuvable.\n"
        "  -> Le passer avec --data <chemin> (il n'est pas versionné dans le dépôt : "
        "voir data/processed/README.md pour le régénérer)."
    )


# ----------------------------------------------------------------------
# 1. MODÈLE ET DONNÉES
# ----------------------------------------------------------------------
def load_model(repo: str | Path):
    """Charge le pipeline ``results/models/best_model.joblib`` du dépôt.

    Paramètres
    ----------
    repo : chemin du dépôt BreastDiagAI (lecture seule).

    Retour
    ------
    Le pipeline imblearn (preprocess -> smote -> model), non modifié.
    """
    path = verifier_fichier(
        Path(repo) / "results" / "models" / "best_model.joblib",
        "Modèle best_model.joblib",
        "lancer d'abord  python src/train_model.py  dans le dépôt",
    )
    pipe = joblib.load(path)
    print(f"Modèle chargé : {chemin_affiche(path)}")
    print("  Étapes du pipeline :", " -> ".join(f"{n} ({type(s).__name__})" for n, s in pipe.steps))
    return pipe


def load_test_metrics(repo: str | Path) -> dict:
    """Charge ``results/models/test_metrics.json`` (métriques internes de référence)."""
    path = verifier_fichier(
        Path(repo) / "results" / "models" / "test_metrics.json", "Fichier test_metrics.json"
    )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_test_data(data_path: str | Path):
    """Recharge le dataset nettoyé et reproduit EXACTEMENT le split de train_model.py.

    Mêmes étapes que ``load_data`` + ``split_data`` du dépôt : X converti en float32,
    y en int, ``train_test_split(test_size=0.20, stratify=y, random_state=42)``.
    Aucune statistique n'est calculée sur le test : il n'y a donc pas de fuite.

    Retour
    ------
    X_train, X_test, y_train, y_test. X_train ne sert qu'à tirer le fond SHAP.
    """
    path = verifier_fichier(data_path, "Dataset nettoyé")
    df = pd.read_csv(path)
    if TARGET_COL not in df.columns:
        raise KeyError(f"Colonne cible '{TARGET_COL}' absente de {chemin_affiche(path)}")
    X = df.drop(columns=[TARGET_COL])
    num_cols = X.select_dtypes(include=[np.number]).columns
    X[num_cols] = X[num_cols].astype(np.float32)
    y = df[TARGET_COL].astype(int)
    del df
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"Données : {len(X):,} lignes x {X.shape[1]} variables | "
        f"TRAIN {X_train.shape} | TEST {X_test.shape}"
    )
    return X_train, X_test, y_train, y_test


def verifier_reproduction(pipe, X_test, y_test, test_metrics: dict) -> np.ndarray:
    """Vérifie que le modèle redonne sur ce test la matrice de confusion de test_metrics.json.

    Retourne les probabilités de malignité prédites sur tout le test.
    """
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred).tolist()
    ok = cm == test_metrics.get("confusion_matrix")
    print(
        f"Matrice de confusion recalculée {cm} | référence {test_metrics.get('confusion_matrix')} "
        f"-> split reproduit à l'identique : {ok}"
    )
    if not ok:
        print("  ATTENTION : le split ou le modèle diffère de celui de train_model.py.")
    return proba


def split_pipeline(pipe):
    """Sépare le pipeline en (préprocesseur, classifieur), SMOTE étant ignoré (fit uniquement)."""
    steps = dict(pipe.steps)
    if "preprocess" not in steps or "model" not in steps:
        raise KeyError(f"Étapes attendues 'preprocess' et 'model', trouvées : {list(steps)}")
    return steps["preprocess"], steps["model"]


# ----------------------------------------------------------------------
# 2. CALCUL SHAP
# ----------------------------------------------------------------------
def compute_shap_values(
    pipe, X_train, X_test, y_test, n_background: int = 150, n_explain: int = 10000, seed: int = RANDOM_STATE
) -> dict:
    """Calcule les valeurs SHAP du classifieur sur un échantillon stratifié du test.

    * Le préprocesseur (imputer + RobustScaler, ajusté sur le TRAIN) transforme les données ;
      SMOTE est ignoré car il n'agit qu'à l'entraînement.
    * Fond : ``n_background`` lignes tirées au hasard dans le TRAIN (100 à 200 conseillé).
    * Choix de l'explainer : LinearExplainer si le modèle a des coefficients,
      TreeExplainer si c'est un modèle à arbres, KernelExplainer sinon.

    Retour
    ------
    dict avec : shap (DataFrame n x p), base_value, X_raw (valeurs d'origine, pour l'affichage),
    y, proba, explainer, type_explainer.
    """
    import shap

    pre, clf = split_pipeline(pipe)
    features = list(pre.get_feature_names_out())
    rng = np.random.RandomState(seed)

    bg_idx = rng.choice(len(X_train), size=min(n_background, len(X_train)), replace=False)
    background = pre.transform(X_train.iloc[bg_idx])

    if n_explain and n_explain < len(X_test):
        X_exp, _, y_exp, _ = train_test_split(
            X_test, y_test, train_size=n_explain, stratify=y_test, random_state=seed
        )
    else:
        X_exp, y_exp = X_test, y_test
    X_exp_t = pre.transform(X_exp)

    nom = type(clf).__name__
    if hasattr(clf, "coef_"):
        explainer = shap.LinearExplainer(
            clf, shap.maskers.Independent(background, max_samples=len(background))
        )
        kind = "LinearExplainer"
    elif (
        any(k in nom for k in ("Tree", "Forest", "XGB", "LGBM", "GradientBoosting", "Boost"))
        and "Ada" not in nom
    ):
        explainer = shap.TreeExplainer(clf, data=background, model_output="raw")
        kind = "TreeExplainer"
    else:
        f = lambda z: clf.predict_proba(z)[:, 1]  # noqa: E731
        explainer = shap.KernelExplainer(f, background)
        kind = "KernelExplainer"
        if len(X_exp_t) > 300:  # Kernel SHAP est très coûteux
            X_exp, y_exp = X_exp.iloc[:300], y_exp.iloc[:300]
            X_exp_t = X_exp_t[:300]
    print(
        f"Classifieur : {nom} -> {kind} | fond = {len(background)} lignes du TRAIN | "
        f"lignes expliquées = {len(X_exp_t):,}"
    )

    values = np.asarray(explainer.shap_values(X_exp_t))
    if values.ndim == 3:  # (n, p, classes) : on garde la classe « malin »
        values = values[..., 1]
    base = np.ravel(explainer.expected_value)[-1]

    # Contrôle d'additivité : base + somme des SHAP = sortie du modèle
    if kind == "LinearExplainer":
        ecart = np.abs(base + values.sum(1) - clf.decision_function(X_exp_t)).max()
        print(f"  Additivité vérifiée (log-odds) : écart max = {ecart:.2e}")

    return {
        "shap": pd.DataFrame(values, columns=features, index=X_exp.index),
        "base_value": float(base),
        "X_raw": X_exp[features].astype(np.float64),
        "X_t": X_exp_t,
        "y": y_exp,
        "proba": pipe.predict_proba(X_exp)[:, 1],
        "explainer": explainer,
        "preprocess": pre,
        "type_explainer": kind,
    }


def shap_for_rows(res: dict, X_rows: pd.DataFrame) -> np.ndarray:
    """Valeurs SHAP de quelques lignes supplémentaires avec le même explainer."""
    v = np.asarray(res["explainer"].shap_values(res["preprocess"].transform(X_rows)))
    return v[..., 1] if v.ndim == 3 else v


# ----------------------------------------------------------------------
# 3. FIGURES
# ----------------------------------------------------------------------
UNITE = "valeur SHAP (log-odds de malignité)"


TRADUCTIONS = {
    "High": "Élevée",
    "Low": "Faible",
    "higher": "vers malin",
    "lower": "vers bénin",
    "base value": "valeur de base",
    "other features": "autres variables",
    "Feature value": "Valeur de la variable",
}
NOM_CLASSE = {"malin": "malin", "benin": "bénin"}


def franciser(fig) -> None:
    """Traduit en français les libellés anglais générés automatiquement par shap."""
    for t in fig.findobj(matplotlib.text.Text):
        txt = t.get_text()
        for en, fr in TRADUCTIONS.items():
            if en in txt:
                txt = txt.replace(en, fr)
        t.set_text(txt)


def format_proba(p: float) -> str:
    """Formate une probabilité extrême lisiblement (évite d'afficher 1.000000 ou 0.000000)."""
    if p >= 0.999999:
        return "> 0,999999"
    if p <= 1e-6:
        return "< 10⁻⁶"
    return f"{p:.4f}".replace(".", ",")


def _save(fig, out: Path, name: str) -> Path:
    franciser(fig)
    path = out / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {chemin_affiche(path)}")
    return path


def plot_summary(res: dict, out: Path, max_display: int = 20) -> Path:
    """Beeswarm SHAP : chaque point est un patient ; couleur = valeur de la variable."""
    import shap

    shap.summary_plot(
        res["shap"].values,
        res["X_raw"],
        max_display=max_display,
        show=False,
        color_bar_label="Valeur de la variable (bleu = faible, rouge = élevée)",
    )
    fig = plt.gcf()
    fig.set_size_inches(9, 8)
    ax = plt.gca() if len(fig.axes) == 1 else fig.axes[0]
    ax.set_xlabel(f"Impact sur la prédiction — {UNITE}")
    ax.set_title(
        f"Résumé SHAP — {max_display} variables les plus influentes\n"
        f"({len(res['shap']):,} patients du jeu de test, positif = vers « malin »)"
    )
    return _save(fig, out, "shap_summary.png")


def plot_bar(res: dict, out: Path, max_display: int = 20) -> Path:
    """Importance globale : moyenne de |SHAP| par variable."""
    imp = res["shap"].abs().mean().sort_values(ascending=True).tail(max_display)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(imp.index, imp.values, color="#c2185b")
    for i, v in enumerate(imp.values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Moyenne de |valeur SHAP| (log-odds)")
    ax.set_ylabel("Variable")
    ax.set_title(f"Importance globale SHAP — {max_display} premières variables")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out, "shap_bar.png")


def patients_les_plus_surs(proba_test: np.ndarray, y_test: pd.Series) -> dict:
    """Indices (dans X_test) du malin à la plus forte probabilité et du bénin à la plus faible,
    parmi les patients correctement classés."""
    y = y_test.values
    pred = (proba_test >= 0.5).astype(int)
    mal = np.where((y == 1) & (pred == 1))[0]
    ben = np.where((y == 0) & (pred == 0))[0]
    return {"malin": int(mal[np.argmax(proba_test[mal])]), "benin": int(ben[np.argmin(proba_test[ben])])}


def plot_force(
    res: dict, x_row: pd.Series, shap_row: np.ndarray, proba: float, classe: str, out: Path
) -> Path:
    """Force plot (matplotlib=True) d'un patient : contributions qui poussent vers malin / bénin."""
    import shap

    shap.force_plot(
        res["base_value"],
        shap_row,
        x_row.round(2).values,
        feature_names=list(x_row.index),
        matplotlib=True,
        show=False,
        text_rotation=20,
        contribution_threshold=0.03,
    )
    fig = plt.gcf()
    # La légende interne « higher ⇄ lower » de shap se chevauche : on la masque,
    # le sous-titre explique les couleurs.
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() in ("higher", "lower") or "arrow" in t.get_text():
            t.set_visible(False)
    score = res["base_value"] + shap_row.sum()
    fig.suptitle(
        f"Force plot SHAP — patient {NOM_CLASSE[classe]} le plus sûr du test\n"
        f"score f(x) = {score:.2f} log-odds, P(malin) {format_proba(proba)} ; "
        f"rouge = pousse vers malin, bleu = vers bénin",
        y=1.35,
        fontsize=12,
    )
    return _save(fig, out, f"shap_force_{classe}.png")


def plot_waterfall(
    res: dict,
    x_row: pd.Series,
    shap_row: np.ndarray,
    proba: float,
    classe: str,
    out: Path,
    max_display: int = 12,
) -> Path:
    """Waterfall plot d'un patient : du score moyen E[f(X)] à la sortie f(x), variable par variable."""
    import shap

    exp = shap.Explanation(
        values=shap_row,
        base_values=res["base_value"],
        data=x_row.round(2).values,
        feature_names=list(x_row.index),
    )
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 7)
    ax = fig.axes[0]
    ax.set_xlabel(f"Sortie du modèle — {UNITE}\nE[f(X)] = score moyen du fond, f(x) = score du patient")
    ax.set_title(
        f"Waterfall SHAP — patient {NOM_CLASSE[classe]} le plus sûr du test "
        f"(P(malin) {format_proba(proba)})"
    )
    return _save(fig, out, f"shap_waterfall_{classe}.png")


def plot_dependence(res: dict, out: Path, top: int = 3) -> Path:
    """Dependence plots des ``top`` variables principales (valeur d'origine vs SHAP)."""
    import shap

    order = res["shap"].abs().mean().sort_values(ascending=False).index[:top]
    fig, axes = plt.subplots(1, top, figsize=(6 * top, 5))
    for ax, feat in zip(np.atleast_1d(axes), order, strict=False):
        shap.dependence_plot(
            feat, res["shap"].values, res["X_raw"], ax=ax, show=False, interaction_index="auto"
        )
        ax.set_xlabel(f"{feat} (valeur d'origine)")
        ax.set_ylabel(f"SHAP de {feat} (log-odds)")
        ax.set_title(f"Dépendance SHAP — {feat}")
    fig.suptitle(
        "Dependence plots des 3 variables principales " "(couleur = variable la plus en interaction)", y=1.02
    )
    fig.tight_layout()
    return _save(fig, out, "shap_dependence_top3.png")


def save_shap_values(res: dict, out: Path) -> Path:
    """Exporte les valeurs SHAP (+ index d'origine, diagnostic réel, probabilité prédite)."""
    df = res["shap"].copy()
    df.insert(0, "proba_malin", res["proba"])
    df.insert(0, "diagnosis", res["y"].values)
    df.index.name = "index_dataset"
    path = out / "shap_values.csv"
    df.to_csv(path, float_format="%.6g")
    meta = {
        "type_explainer": res["type_explainer"],
        "base_value_logodds": res["base_value"],
        "n_lignes_expliquees": len(df),
        "unite": "log-odds de malignité",
    }
    with open(out / "shap_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  -> {chemin_affiche(path)} ({len(df):,} lignes)")
    return path


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Explicabilité SHAP du meilleur modèle BreastDiagAI")
    p.add_argument("--repo", default=str(DEFAULT_REPO), help="Chemin du dépôt BreastDiagAI (lecture seule)")
    p.add_argument("--data", default=None, help="CSV nettoyé (breast_cancer_cleaned.csv)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Dossier de sortie des figures")
    p.add_argument("--n-background", type=int, default=150, help="Taille du fond SHAP (100 à 200)")
    p.add_argument(
        "--n-explain",
        type=int,
        default=10000,
        help="Nombre de patients du test expliqués (échantillon stratifié ; 0 = tout le test)",
    )
    p.add_argument("--seed", type=int, default=RANDOM_STATE, help="Graine aléatoire")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Point d'entrée : charge modèle et données, calcule SHAP, produit toutes les figures."""
    args = parse_args(argv)
    if not 100 <= args.n_background <= 200:
        print(f"Remarque : --n-background={args.n_background} hors de la plage conseillée 100-200.")
    repo, out = Path(args.repo), Path(args.out)
    try:
        if not repo.is_dir():
            raise FichierManquantError(f"Dépôt introuvable : {chemin_affiche(repo)} (option --repo)")
        pipe = load_model(repo)
        test_metrics = load_test_metrics(repo)
        data_path = resoudre_chemin_donnees(repo, args.data)
        X_train, X_test, y_train, y_test = load_test_data(data_path)
    except (FichierManquantError, KeyError) as e:
        print(f"ERREUR : {e}", file=sys.stderr)
        return 1

    out.mkdir(parents=True, exist_ok=True)
    proba_test = verifier_reproduction(pipe, X_test, y_test, test_metrics)
    res = compute_shap_values(pipe, X_train, X_test, y_test, args.n_background, args.n_explain, args.seed)

    print("Figures :")
    plot_summary(res, out)
    plot_bar(res, out)
    for classe, i in patients_les_plus_surs(proba_test, y_test).items():
        x_row = X_test.iloc[[i]]
        sv = shap_for_rows(res, x_row)[0]
        xr = x_row.iloc[0].astype(np.float64)
        print(
            f"  Patient {classe} le plus sûr : index dataset {X_test.index[i]} | "
            f"P(malin) = {proba_test[i]:.3e}"
        )
        plot_force(res, xr, sv, proba_test[i], classe, out)
        plot_waterfall(res, xr, sv, proba_test[i], classe, out)
    plot_dependence(res, out)
    save_shap_values(res, out)

    imp = res["shap"].abs().mean().sort_values(ascending=False)
    print("\nTop 10 (moyenne |SHAP|, log-odds) :")
    print(imp.head(10).round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
