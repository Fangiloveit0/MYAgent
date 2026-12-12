@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 打包 (PyInstaller onedir)
echo ============================================
echo 注意：打包規格尚未實機驗證，詳見 PACKAGING.md
echo 產出：dist\sv_ai_v2\sv_ai_v2.exe
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo [錯誤] 找不到 python，請先安裝 Python 3.11 並勾選加入 PATH。
  pause
  exit /b 1
)
echo [1/4] 安裝執行依賴...
python -m pip install -r requirements.txt
if errorlevel 1 goto :fail
echo [2/4] 安裝打包工具 PyInstaller...
python -m pip install -r requirements-build.txt
if errorlevel 1 goto :fail
echo [3/4] 執行 PyInstaller（可能需數分鐘）...
python -m PyInstaller --noconfirm --clean sv_ai_v2.spec
if errorlevel 1 goto :fail
echo [4/4] 準備 data 目錄...
if not exist "dist\sv_ai_v2\data\decks" mkdir "dist\sv_ai_v2\data\decks"
if exist "data\cards.json" (
  echo 偵測到既有 data\，複製卡片庫/權重/牌組到 dist（不覆蓋既有檔）...
  xcopy /E /I /Y /D "data" "dist\sv_ai_v2\data" >nul
) else (
  echo 未偵測到既有 data\cards.json，打包版首次使用前需先執行：
  echo   dist\sv_ai_v2\sv_ai_v2.exe --mode crawl
  echo   dist\sv_ai_v2\sv_ai_v2.exe --mode build-meta
)
echo.
echo 打包完成：dist\sv_ai_v2\sv_ai_v2.exe
echo 啟動 live：dist\sv_ai_v2\sv_ai_v2.exe --mode live
echo 停止：切回主控台視窗按 Ctrl+C
pause
exit /b 0

:fail
echo.
echo [錯誤] 打包失敗，請截圖上方錯誤訊息回報。
pause
exit /b 1
