#!/usr/bin/env bash
# BreastDiagAI - Démarrage du frontend React / Vite (Linux / Mac)
set -e
cd "$(dirname "$0")/.." || exit 1
cd app/frontend && npm install && npm run dev
