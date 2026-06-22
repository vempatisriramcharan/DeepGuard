@echo off
REM ─────────────────────────────────────────────────────────────
REM  DeepGuard / Sach-AI  — Quick Launch Script
REM  Double-click or run from any terminal
REM ─────────────────────────────────────────────────────────────

SET VENV=e:\CIP\DeepGuard_Project\.venv\Scripts
SET PROJECT=e:\CIP\DeepGuard_Project\DeepGuard

:menu
cls
echo.
echo  ==========================================================
echo   DeepGuard / Sach-AI  ^|  Multimodal Deepfake Detection
echo  ==========================================================
echo.
echo  [1] Launch Web UI   (Streamlit)
echo  [2] Launch REST API (FastAPI)
echo  [3] Environment Check
echo  [4] Train Models
echo  [5] Exit
echo.
set /p choice=Select option (1-5): 

if "%choice%"=="1" goto opt1
if "%choice%"=="2" goto opt2
if "%choice%"=="3" goto opt3
if "%choice%"=="4" goto opt4
if "%choice%"=="5" exit
goto menu

:opt1
echo.
echo  Starting Streamlit UI on http://localhost:8501 ...
echo  Press Ctrl+C to stop.
echo.
cd /d "%PROJECT%"
start http://localhost:8501
"%VENV%\python.exe" main.py ui
pause
goto menu

:opt2
echo.
echo  Starting FastAPI on http://localhost:8000 ...
echo  Press Ctrl+C to stop.
echo.
cd /d "%PROJECT%"
start http://localhost:8000/docs
"%VENV%\python.exe" main.py api
pause
goto menu
:opt3
echo.
cd /d "%PROJECT%"
"%VENV%\python.exe" main.py check
pause
goto menu

:opt4
echo.
echo  Which modality? (video / audio / image / all)
set /p mod=Modality: 
cd /d "%PROJECT%"
"%VENV%\python.exe" main.py train --modality %mod%
pause
goto menu
