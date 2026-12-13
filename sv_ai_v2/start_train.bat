@echo off
chcp 65001 >nul
rem Step37C: keep this file pure ASCII, no parentheses in echo
rem or rem lines. See setup_all.bat header for the reason.
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 offline training
echo ============================================
echo Uses 14 meta decks plus your Evidence Royal deck, first 60%% uniform, last 40%% your deck weighted x3, about 1 second per game on CPU.
echo You can keep using the computer while training. Interrupted training can resume.
echo.
set EPISODES=500
set /p EPISODES=Enter training episodes, or press Enter for 500:
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] python not found. Install Python 3.11 and tick add to PATH.
  pause
  exit /b 1
)
python main.py --mode train --episodes %EPISODES% --resume --workers -1
echo.
echo Training ended. See the evaluation above, new vs old and random win rates. If it regressed, the old weights are kept automatically. If there is an error above, please screenshot it and report it.
pause
