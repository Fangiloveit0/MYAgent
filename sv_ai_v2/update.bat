@echo off
chcp 65001 >nul
rem Step37C: keep this file pure ASCII, no parentheses in echo
rem or rem lines. See setup_all.bat header for the reason.
cd /d "%~dp0.."
echo ============================================
echo  sv_ai_v2 update: git pull, crawl latest cards, build-meta, compile
echo ============================================
echo Step 1/4: pulling latest code ...
git checkout main
if errorlevel 1 (
  echo [ERROR] git checkout main failed, often uncommitted local changes conflict. Please screenshot this and report it, do not delete files yourself.
  pause
  exit /b 1
)
git pull
if errorlevel 1 (
  echo [ERROR] git pull failed. Check network and Git install, then screenshot this and report it.
  pause
  exit /b 1
)
echo.
echo Step 2/4: crawling latest card pool ...
cd sv_ai_v2
python main.py --mode crawl --max-pages 60
if errorlevel 1 (
  echo [ERROR] Card crawl did not complete. Existing cards are kept. Screenshot this and report it, effect compile will not run on stale card text.
  pause
  exit /b 1
)
echo.
echo Step 3/4: updating meta deck mapping ...
python main.py --mode build-meta
if errorlevel 1 echo [WARNING] build-meta did not fully succeed. Please screenshot the output above and report it.
echo.
echo Step 4/4: recompiling latest 6 sets ...
rem Step35A: --force recompiles the latest 6 sets, otherwise
rem already compiled cards would not pick up new compile rules
rem from Step34.
python compile_effects_llm.py --provider local --force
if errorlevel 1 (
  echo [WARNING] Effect compile did not fully succeed. Please screenshot the output above and report it.
) else (
  echo Update complete.
)
pause
