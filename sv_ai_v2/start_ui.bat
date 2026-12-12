@echo off
chcp 65001 >nul
rem Step43A: keep this file pure ASCII, no parentheses in echo
rem or rem lines. See setup_all.bat header for the reason.
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 control panel
echo ============================================
echo Import decks, manage the training pool, check training
echo status, and start self evolution from one window.
echo Stop: close the panel window, or press Ctrl+C here.
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] python not found. Install Python 3.11 and tick add to PATH.
  pause
  exit /b 1
)
python main.py --mode ui
echo.
echo Program ended. If there is an error above, please screenshot it and report it.
pause
