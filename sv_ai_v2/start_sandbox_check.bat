@echo off
chcp 65001 >nul
rem One-click sandbox verification: update, backup old model,
rem reset sandbox state, run one short sandbox round, save log.
rem Pure ASCII, no parentheses in echo or rem lines.
cd /d "%~dp0.."
echo ============================================
echo  sv_ai_v2 sandbox check, one click
echo ============================================
echo Step 1/5: pulling latest code ...
git checkout main
if errorlevel 1 (
  echo [ERROR] git checkout main failed. Screenshot this and report it.
  pause
  exit /b 1
)
git pull
if errorlevel 1 (
  echo [ERROR] git pull failed. Check network, screenshot and report.
  pause
  exit /b 1
)
cd sv_ai_v2
echo.
echo Step 2/5: backing up old model weights ...
if not exist backup_old_model mkdir backup_old_model
for %%f in (*.pt *.pth) do copy /y "%%f" "backup_old_model\%%f" >nul
echo Backup done, old weights kept in backup_old_model folder.
echo.
echo Step 3/5: resetting sandbox state, old state is archived ...
echo Step 4/5: running one sandbox round, this takes a while ...
python main.py --mode sandbox --sandbox-reset --sandbox-rounds 1 --sandbox-games 6 > sandbox_check_log.txt 2>&1
type sandbox_check_log.txt
echo.
echo Step 5/5: done. Log saved as sandbox_check_log.txt
echo Please send the whole log file content back for checking.
pause
