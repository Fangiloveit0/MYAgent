@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 一鍵打包 (PyInstaller onedir)
echo ============================================
echo 注意：打包規格尚未實機驗證，詳見 PACKAGING.md
echo 產出：dist\sv_ai_v2\sv_ai_v2.exe（連同同目錄 _internal\ 一起使用）
echo 注意：重打包會先備份 dist 版累積的 data（卡片庫/牌組/權重/對局紀錄），打包後合併回，不會刪除。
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
rem Step32 G1：--noconfirm 會整包取代 dist\sv_ai_v2\，使用者在 dist 版
rem 累積的 data（cards/牌組/權重/對局紀錄）若未同步回原始碼會遺失；
rem 打包前先備份到 dist_data_backup\，[5/5] 再合併回（較新者勝）。
rem 用 robocopy：空目錄/無檔案可複製時不誤判失敗（exit 8 以上才失敗）。
rem 備份不先刪舊 dist_data_backup：上次打包中途失敗時舊備份可能是
rem 使用者資料唯一副本，故以 /XO 聯集合併（較新者勝）保留兩邊檔案。
if exist "dist\sv_ai_v2\data\" (
  echo       偵測到既有 dist data，先備份到 dist_data_backup\data（打包後合併回）...
  robocopy "dist\sv_ai_v2\data" "dist_data_backup\data" /E /XO /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 goto :fail
  echo       dist data 已備份。
)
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
if errorlevel 1 goto :fail
copy /Y "PACKAGING.md" "dist\sv_ai_v2\PACKAGING.md" >nul
if errorlevel 1 goto :fail
echo [5/5] 準備 data 目錄（卡片庫/權重/牌組寫在 exe 旁）...
if not exist "dist\sv_ai_v2\data\decks" mkdir "dist\sv_ai_v2\data\decks"
if not exist "dist\sv_ai_v2\data\class_icons" mkdir "dist\sv_ai_v2\data\class_icons"
if exist "data\cards.json" (
  echo       偵測到既有 data\，複製卡片庫/權重/牌組到 dist（不覆蓋較新檔）...
  xcopy /E /I /Y /D "data" "dist\sv_ai_v2\data" >nul
)
rem Step32 G1：把打包前備份的 dist data 合併回（/XO 較新者勝，
rem 原始碼 data 與 dist 累積資料何者較新就保留何者）；成功後清備份，
rem 失敗 goto :fail 時保留 dist_data_backup\ 供手動還原。
if exist "dist_data_backup\data\" (
  echo       合併回打包前備份的 dist data（較新者勝）...
  robocopy "dist_data_backup\data" "dist\sv_ai_v2\data" /E /XO /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 goto :fail
  rmdir /s /q "dist_data_backup"
  echo       dist data 已合併回，備份已清除。
)
if not exist "dist\sv_ai_v2\data\cards.json" (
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
