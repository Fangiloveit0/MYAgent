@echo off
chcp 65001 >nul
rem Step37C: keep this file pure ASCII, no parentheses in echo
rem or rem lines. See setup_all.bat header for the reason.
cd /d "%~dp0"
rem Step50 auto update before launch; failure only warns and never blocks
if "%SV_AI_NO_AUTO_UPDATE%"=="1" goto skip_auto_update
if not exist "%~dp0..\.git" goto skip_auto_update
where git >nul 2>nul
if errorlevel 1 goto skip_auto_update
echo Checking for updates ...
pushd "%~dp0.."
git pull --ff-only
if errorlevel 1 echo [WARNING] Auto update failed. Starting with current version. Screenshot the lines above if this keeps happening.
popd
:skip_auto_update
echo ============================================
echo  sv_ai_v2 live tactical assist
echo ============================================
echo Please check first:
echo   1. Game is open, resolution 1920x1080, borderless window
echo   2. After entering a match, keep the game in the foreground
echo Hotkeys: Alt+S analysis suggestion, Alt+H deck tracker toggle
echo Stop: switch back to this window and press Ctrl+C
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] python not found. Install Python 3.11 and tick add to PATH.
  pause
  exit /b 1
)
python main.py --mode live
echo.
echo Program ended. If there is an error above, please screenshot it and report it.
pause
