#!/usr/bin/env bash
# BreastDiagAI - Démarrage du backend FastAPI (Linux / Mac)
# Prérequis : pip install -r requirements.txt (à la racine du dépôt)
set -e
cd "$(dirname "$0")/.." || exit 1
cd app/backend && uvicorn main:app --reload --port 8000
