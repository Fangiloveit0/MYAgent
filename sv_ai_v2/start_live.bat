@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 即時戰術輔助 (live)
echo ============================================
echo 請先確認：
echo   1. 遊戲已開啟，解析度 1920x1080、無邊框視窗模式
echo   2. 進入對局後，讓遊戲保持在最前景
echo 快捷鍵：Alt+S 分析建議 / Alt+H 記牌器開關
echo 停止：切回本視窗按 Ctrl+C
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo [錯誤] 找不到 python，請先安裝 Python 3.11 並勾選加入 PATH。
  pause
  exit /b 1
)
python main.py --mode live
echo.
echo 程式已結束。若上方有錯誤訊息，請截圖回報。
pause
