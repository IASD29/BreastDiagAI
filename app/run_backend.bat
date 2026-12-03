@echo off
title BreastDiagAI - Demarrage Backend FastAPI
echo ========================================================
echo    BreastDiagAI - Demarrage du Backend FastAPI
echo    Campagne Octobre Rose 2026
echo ========================================================
echo Prerequis : pip install -r requirements.txt (a la racine du depot)
cd backend
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
pause
