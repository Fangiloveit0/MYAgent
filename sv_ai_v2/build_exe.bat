@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 一鍵打包 (PyInstaller onedir)
echo ============================================
echo 注意：打包規格尚未實機驗證，詳見 PACKAGING.md
echo 產出：dist\sv_ai_v2\sv_ai_v2.exe（連同同目錄 _internal\ 一起使用）
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo [錯誤] 找不到 python，請先安裝 Python 3.11 並勾選加入 PATH。
  pause
  exit /b 1
)
echo [1/5] 檢查執行依賴（torch/PyQt6/opencv/rapidocr 等）...
python -c "import torch, PyQt6, cv2, numpy, PIL, imagehash, rapidocr_onnxruntime, dxcam, keyboard, playwright, httpx, pydantic" >nul 2>nul
if errorlevel 1 (
  echo       依賴未齊全，自動安裝 requirements.txt（可能需數分鐘）...
  python -m pip install -r requirements.txt
  if errorlevel 1 goto :fail
) else (
  echo       執行依賴已齊全，略過安裝。
)
echo [2/5] 檢查打包工具 PyInstaller...
python -m PyInstaller --version >nul 2>nul
if errorlevel 1 (
  echo       未安裝 PyInstaller，自動安裝（requirements-build.txt）...
  python -m pip install -r requirements-build.txt
  if errorlevel 1 goto :fail
  python -m PyInstaller --version >nul 2>nul
  if errorlevel 1 goto :fail
) else (
  echo       PyInstaller 已安裝，略過安裝。
)
echo [3/5] 執行 PyInstaller 打包（可能需數分鐘，請勿關閉視窗）...
python -m PyInstaller --noconfirm --clean sv_ai_v2.spec
if errorlevel 1 goto :fail
if not exist "dist\sv_ai_v2\sv_ai_v2.exe" (
  echo [錯誤] 打包結束但找不到 dist\sv_ai_v2\sv_ai_v2.exe，請截圖上方訊息回報。
  goto :fail
)
echo [4/5] 複製唯讀資源到 exe 旁（meta_decks / examples / 說明文件）...
xcopy /E /I /Y "meta_decks" "dist\sv_ai_v2\meta_decks" >nul
if errorlevel 1 goto :fail
xcopy /E /I /Y "examples" "dist\sv_ai_v2\examples" >nul
if errorlevel 1 goto :fail
copy /Y "README.md" "dist\sv_ai_v2\README.md" >nul
copy /Y "PACKAGING.md" "dist\sv_ai_v2\PACKAGING.md" >nul
echo [5/5] 準備 data 目錄（卡片庫/權重/牌組寫在 exe 旁）...
if not exist "dist\sv_ai_v2\data\decks" mkdir "dist\sv_ai_v2\data\decks"
if not exist "dist\sv_ai_v2\data\class_icons" mkdir "dist\sv_ai_v2\data\class_icons"
if exist "data\cards.json" (
  echo       偵測到既有 data\，複製卡片庫/權重/牌組到 dist（不覆蓋較新檔）...
  xcopy /E /I /Y /D "data" "dist\sv_ai_v2\data" >nul
) else (
  echo       未偵測到既有 data\cards.json，首次使用請依序執行：
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode crawl
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode compile --provider local
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode build-meta
  echo         dist\sv_ai_v2\sv_ai_v2.exe --mode import-deck --file meta_decks\06_midrange_abysscraft.txt
)
echo.
echo ============================================
echo  打包完成！
echo  exe 路徑：%CD%\dist\sv_ai_v2\sv_ai_v2.exe
echo  啟動 live：dist\sv_ai_v2\sv_ai_v2.exe --mode live
echo  停止 live：切回主控台視窗按 Ctrl+C
echo  注意：請整包複製 dist\sv_ai_v2\ 資料夾，不要只複製 exe。
echo ============================================
pause
exit /b 0

:fail
echo.
echo [錯誤] 打包失敗，請截圖上方錯誤訊息回報。
pause
exit /b 1
