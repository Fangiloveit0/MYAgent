@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================
echo  sv_ai_v2 更新 (git pull + build-meta + 效果編譯)
echo ============================================
echo 步驟 1/3：拉取最新程式碼...
git checkout main
git pull
if errorlevel 1 (
  echo [錯誤] git pull 失敗，請確認網路與 Git 安裝，並截圖回報。
  pause
  exit /b 1
)
echo.
echo 步驟 2/3：更新主流構築對應資料...
cd sv_ai_v2
python main.py --mode build-meta
if errorlevel 1 echo [警告] build-meta 未完全成功，請截圖上方輸出回報。
echo.
echo 步驟 3/3：重新編譯卡片效果...
python compile_effects_llm.py --provider local
if errorlevel 1 (
  echo [警告] 效果編譯未完全成功，請截圖上方輸出回報。
) else (
  echo 更新完成。
)
pause
