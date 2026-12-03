#!/usr/bin/env bash
# BreastDiagAI - Lance le backend FastAPI et le frontend React ensemble (Linux / Mac)
# Ctrl+C arrête les deux.
cd "$(dirname "$0")" || exit 1

./run_backend.sh &
BACKEND_PID=$!
trap 'kill "$BACKEND_PID" 2>/dev/null' EXIT INT TERM

echo "Backend  : http://127.0.0.1:8000/docs"
echo "Frontend : http://localhost:5173"
./run_frontend.sh
