@echo off
chcp 65001 >nul
rem Step37C: keep this file pure ASCII, no parentheses in echo
rem or rem lines. See setup_all.bat header for the reason.
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 one-click packaging, PyInstaller onedir
echo ============================================
echo Note: packaging spec is not yet verified on a real machine, see PACKAGING.md
echo Output: dist\sv_ai_v2\sv_ai_v2.exe, use it together with the _internal folder beside it
echo Note: repackaging first backs up data accumulated in the dist copy, card library, decks, weights and match logs, then merges it back. Nothing is deleted.
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] python not found. Install Python 3.11 and tick add to PATH.
  pause
  exit /b 1
)
echo [1/5] Checking runtime dependencies: torch, PyQt6, opencv, rapidocr and more ...
python -c "import torch, PyQt6, cv2, numpy, PIL, imagehash, rapidocr_onnxruntime, dxcam, keyboard, playwright, httpx, pydantic" >nul 2>nul
if errorlevel 1 (
  echo       Dependencies incomplete, installing requirements.txt automatically, may take a few minutes ...
  python -m pip install -r requirements.txt
  if errorlevel 1 goto :fail
) else (
  echo       Runtime dependencies already complete, skipping install.
)
echo [2/5] Checking packaging tool PyInstaller ...
python -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
  echo       PyInstaller not installed, installing automatically from requirements-build.txt ...
  python -m pip install -r requirements-build.txt
  if errorlevel 1 goto :fail
  python -m PyInstaller --version >nul 2>nul
  if errorlevel 1 goto :fail
) else (
  echo       PyInstaller already installed, skipping install.
)
echo [3/5] Running PyInstaller packaging, may take a few minutes, do not close this window ...
rem Step32 G1: --noconfirm replaces the whole dist\sv_ai_v2
rem folder, so data accumulated in the dist copy, cards, decks,
rem weights and match logs, would be lost if not synced back.
rem Back it up to dist_data_backup first, merge back at step 5,
rem newer file wins. robocopy is used so empty folders or no
rem files to copy are not treated as failure, only exit code 8
rem or higher fails. The old backup is not deleted first: if a
rem previous packaging run died midway, that backup may be the
rem only copy of user data, so /XO union-merges both sides.
if exist "dist\sv_ai_v2\data\" (
  echo       Existing dist data found, backing up to dist_data_backup\data first, merged back after packaging ...
  robocopy "dist\sv_ai_v2\data" "dist_data_backup\data" /E /XO /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 goto :fail
  echo       dist data backed up.
)
python -m PyInstaller --noconfirm --clean sv_ai_v2.spec
if errorlevel 1 goto :fail
if not exist "dist\sv_ai_v2\sv_ai_v2.exe" (
  echo [ERROR] Packaging ended but dist\sv_ai_v2\sv_ai_v2.exe was not found. Please screenshot the output above and report it.
  goto :fail
)
echo [4/5] Copying read-only resources beside the exe: meta_decks, examples, docs ...
xcopy /E /I /Y "meta_decks" "dist\sv_ai_v2\meta_decks" >nul
if errorlevel 1 goto :fail
xcopy /E /I /Y "examples" "dist\sv_ai_v2\examples" >nul
if errorlevel 1 goto :fail
copy /Y "README.md" "dist\sv_ai_v2\README.md" >nul
if errorlevel 1 goto :fail
copy /Y "PACKAGING.md" "dist\sv_ai_v2\PACKAGING.md" >nul
if errorlevel 1 goto :fail
echo [5/5] Preparing data folder beside the exe for card library, weights and decks ...
if not exist "dist\sv_ai_v2\data\decks" mkdir "dist\sv_ai_v2\data\decks"
if not exist "dist\sv_ai_v2\data\class_icons" mkdir "dist\sv_ai_v2\data\class_icons"
if exist "data\cards.json" (
  echo       Existing data folder found, copying card library, weights and decks to dist without overwriting newer files ...
  xcopy /E /I /Y /D "data" "dist\sv_ai_v2\data" >nul
)
rem Step32 G1: merge the pre-packaging dist data backup back,
rem /XO keeps whichever side is newer, source data or dist
rem accumulated data. Clear the backup on success, keep
rem dist_data_backup on failure for manual restore.
if exist "dist_data_backup\data\" (
  echo       Merging back the dist data backed up before packaging, newer file wins ...
  robocopy "dist_data_backup\data" "dist\sv_ai_v2\data" /E /XO /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 goto :fail
  rmdir /s /q "dist_data_backup"
  echo       dist data merged back, backup cleared.
)
if not exist "dist\sv_ai_v2\data\cards.json" (
  echo       No existing data\cards.json found. For first use, run in order:
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode crawl
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode compile --provider local
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode build-meta
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode import-deck --file meta_decks\06_midrange_abysscraft.txt
)
echo.
echo ============================================
echo  Packaging complete.
echo  exe path: %CD%\dist\sv_ai_v2\sv_ai_v2.exe
echo  Start live: dist\sv_ai_v2\sv_ai_v2.exe --mode live
echo  Stop live: switch back to the console window and press Ctrl+C
echo  Note: copy the whole dist\sv_ai_v2 folder, not only the exe.
echo ============================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Packaging failed. Please screenshot the error above and report it.
pause
exit /b 1
