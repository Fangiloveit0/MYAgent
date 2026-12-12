@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================
echo  sv_ai_v2 更新 (git pull + build-meta)
echo ============================================
echo 步驟 1/2：拉取最新程式碼...
git checkout main
git pull
if errorlevel 1 (
  echo [錯誤] git pull 失敗，請確認網路與 Git 安裝，並截圖回報。
  pause
  exit /b 1
)
echo.
echo 步驟 2/2：更新主流構築對應資料...
cd sv_ai_v2
python main.py --mode build-meta
if errorlevel 1 (
  echo [警告] build-meta 未完全成功，請截圖上方輸出回報。
) else (
  echo 更新完成。
)
pause
