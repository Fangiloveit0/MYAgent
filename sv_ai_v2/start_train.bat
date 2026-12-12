@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 離線訓練 (train)
echo ============================================
echo 使用 13 套主流構築+你的證據連携皇家對弈（前 60%% 均勻、後 40%% 你的牌組 x3 加權），CPU 約每局 1 秒。
echo 訓練期間可照常使用電腦；中斷後可用續訓接續。
echo.
set EPISODES=500
set /p EPISODES=請輸入訓練局數 episodes（直接按 Enter 使用 500）:
where python >nul 2>nul
if errorlevel 1 (
  echo [錯誤] 找不到 python，請先安裝 Python 3.11 並勾選加入 PATH。
  pause
  exit /b 1
)
python main.py --mode train --episodes %EPISODES% --resume
echo.
echo 訓練結束。請看上方評估結果（新 vs 舊/隨機勝率）；退步時會自動保留舊權重。若上方有錯誤訊息，請截圖回報。
pause
