"""
exploratory_analysis.py
========================
Analyse exploratoire (EDA) — Projet BreastDiagAI (Groupe IASD29)

Ce script explore le dataset nettoyé en profondeur, au-delà du simple
nettoyage, pour mieux comprendre les différences entre les tumeurs
bénignes et malignes avant l'entraînement du modèle.

Usage :
    python exploratory_analysis.py --input breast_cancer_cleaned.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("BreastDiagAI-EDA")

TARGET_COL = "diagnosis"
OUTPUT_DIR = Path("results/eda")


def load_data(path: str) -> pd.DataFrame:
    """Charge le dataset nettoyé, en vérifiant que le fichier existe."""
    file_path = Path(path)
    if not file_path.exists():
        logger.error(f"Fichier introuvable : {file_path.resolve()}")
        logger.error("-> Régénère-le avec src/clean_data.py avant de lancer ce script.")
        sys.exit(1)
    df = pd.read_csv(file_path)
    logger.info(f"Dataset chargé : {df.shape[0]:,} lignes x {df.shape[1]} colonnes")
    return df


def compute_group_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule les statistiques descriptives (moyenne, écart-type, min, max)
    séparément pour les tumeurs bénignes (0) et malignes (1).

    Args:
        df: le dataset nettoyé complet.

    Returns:
        Un DataFrame résumé, aussi sauvegardé en CSV dans results/eda/.
    """
    logger.info("Calcul des statistiques par groupe (bénin vs malin)...")
    num_cols = df.select_dtypes(include=[np.number]).columns.drop(TARGET_COL)

    stats = df.groupby(TARGET_COL)[num_cols].agg(["mean", "std", "min", "max"]).T
    stats.columns = ["Bénin (0)", "Malin (1)"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats.to_csv(OUTPUT_DIR / "stats_by_group.csv")
    logger.info(f"Statistiques sauvegardées : {OUTPUT_DIR / 'stats_by_group.csv'}")
    return stats


def main(input_path: str) -> None:
    """Exécute le pipeline complet d'analyse exploratoire sur toutes les features."""
    df = load_data(input_path)
    compute_group_statistics(df)
    # Les figures EDA (01 à 12) sont produites par le notebook 02.
    logger.info("=== EDA TERMINÉE === Tous les résultats sont dans results/eda/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse exploratoire BreastDiagAI")
    parser.add_argument("--input", "-i", default="breast_cancer_cleaned.csv")
    args = parser.parse_args()
    main(args.input)