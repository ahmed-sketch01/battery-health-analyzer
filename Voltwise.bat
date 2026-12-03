@echo off
setlocal
chcp 65001 >nul
title Voltwise - Analyseur de sante de batterie
cd /d "%~dp0"

rem Premier lancement : creer l'environnement virtuel et installer l'application
if not exist ".venv\Scripts\python.exe" (
    echo Creation de l'environnement virtuel...
    py -3.14 -m venv .venv || python -m venv .venv
    if errorlevel 1 (
        echo Impossible de creer l'environnement virtuel. Installez d'abord Python 3.14 depuis python.org.
        pause
        exit /b 1
    )
    echo Installation des dependances, cela prend une minute...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -e .
    if errorlevel 1 (
        echo L'installation a echoue.
        pause
        exit /b 1
    )
)

rem Choisir le premier port libre a partir de 8501 (un ancien serveur peut encore occuper 8501)
set PORT=
for /f %%P in ('".venv\Scripts\python.exe" src\batterysim\ui\free_port.py') do set PORT=%%P
if not defined PORT (
    echo Aucun port libre entre 8501 et 8520. Fermez les anciennes fenetres Voltwise puis reessayez.
    pause
    exit /b 1
)

echo Demarrage de Voltwise sur http://localhost:%PORT% ...
echo Fermez cette fenetre pour arreter l'application.
".venv\Scripts\python.exe" -m streamlit run src\batterysim\ui\app.py --server.port %PORT% --browser.gatherUsageStats false
if errorlevel 1 pause
endlocal
