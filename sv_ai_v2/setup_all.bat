@echo off
chcp 65001 >nul
setlocal
title sv_ai_v2 setup_all 一鍵全流程
rem ============================================================
rem  sv_ai_v2 一鍵全流程（Step 33）
rem  依序：[1/6] git 更新 -> [2/6] 效果重編譯 -> [3/6] build-meta
rem        -> [4/6] bench -> [5/6] train 1000 -> [6/6] calibrate
rem
rem  失敗策略（理由）：
rem  - [1] git、[2] 編譯、[3] build-meta、[5] train 為致命停點：
rem    後續步驟依賴其產出（新程式碼/新效果/主流構築對應/新權重），
rem    失敗還繼續跑只會浪費十幾分鐘訓練，或校準到舊權重誤導顯示。
rem    其中 build-meta 在 update.bat 只是警告，但本流程後面接長
rem    訓練，對應資料錯誤會污染訓練配對，故在此升級為致命。
rem  - [4] bench 為警告續行：只是延遲量測與推薦 sims，不影響
rem    train/calibrate 正確性；且 bench 排在 train 之前，尚無
rem    權重時本來就可能失敗，不該擋下後面的訓練。
rem  - [6] calibrate 為警告但整體標示未完全成功：權重已訓練
rem    完成可用，只是勝率顯示維持未校準；事後可單獨重跑
rem    calibrate，不必重訓。
rem  結束碼：0=全成功、1=致命步驟失敗已停點、2=跑完但有警告。
rem ============================================================
cd /d "%~dp0.."
echo ============================================
echo  sv_ai_v2 一鍵全流程 setup_all
echo  更新 -^> 重編譯效果 -^> build-meta -^> bench
echo  -^> train 1000 局 -^> calibrate 勝率校準
echo ============================================
echo 預估耗時：約 15 至 40 分鐘，依 CPU 而定，僅供參考。
echo   train 1000 局約 10 分鐘起，calibrate 數分鐘至十餘分鐘，
echo   其餘步驟通常各在數分鐘內。期間 CPU 占用高，遊戲與
echo   live 可能變慢，建議不要同時進行對局。
echo 中斷方式：按 Ctrl+C 可隨時中斷；若跳出 Terminate batch
echo   job 詢問，輸入 Y 確認停止。中斷後重新雙擊本腳本即可，
echo   train 帶 --resume 會自 checkpoint 續訓，不必從零開始；
echo   只差 calibrate 時也可單獨執行該步，不必重跑全流程。
echo.
set "FAIL_STEP=前置檢查"
set "FAIL_HINT=請確認本腳本位於 MYAgent repo 的 sv_ai_v2 資料夾內執行，不要把 bat 單獨複製到桌面，桌面請改用捷徑。"
if not exist "sv_ai_v2\main.py" goto :fail
set "FAIL_HINT=找不到 git，請先安裝 Git 並確認已加入 PATH，安裝後重開視窗再執行本腳本。"
where git >nul 2>nul
if errorlevel 1 goto :fail
set "FAIL_HINT=找不到 python，請先安裝 Python 3.11 並勾選加入 PATH，安裝後重開視窗再執行本腳本。"
where python >nul 2>nul
if errorlevel 1 goto :fail
rem Step35A：where 找到的可能是 WindowsApps 商店 stub，
rem 實際執行 --version 驗證 python 真的可跑，避免第 2 步才爆
set "FAIL_HINT=python 無法實際執行（可能只是 Microsoft Store 捷徑 stub），請安裝 Python 3.11 並勾選加入 PATH 後重開視窗再執行本腳本。"
python --version >nul 2>nul
if errorlevel 1 goto :fail
set "WARN_BENCH=0"
set "WARN_CALIBRATE=0"
echo 按任意鍵開始全流程；若不想執行，請直接關閉視窗或按 Ctrl+C。
pause >nul
echo.
echo [1/6] 更新程式碼：git checkout main + git pull ...
set "FAIL_STEP=[1/6] git 更新"
set "FAIL_HINT=常見原因是本機有未提交改動與更新衝突、網路中斷或尚未登入 GitHub。請不要自行刪除或覆蓋檔案，先截圖回報，確認後再處理。"
git checkout main
if errorlevel 1 goto :fail
git pull
if errorlevel 1 goto :fail
cd /d "%~dp0"
echo.
echo [2/6] 重編譯卡片效果：compile_effects_llm --provider local --force ...
set "FAIL_STEP=[2/6] 效果重編譯"
set "FAIL_HINT=效果未編譯完成就訓練會用到舊效果，故停在此步。請截圖上方錯誤回報，不要直接跳過跑 train。"
python compile_effects_llm.py --provider local --force
if errorlevel 1 goto :fail
echo.
echo [3/6] 更新主流構築對應：build-meta ...
set "FAIL_STEP=[3/6] build-meta"
set "FAIL_HINT=主流構築對應失敗會影響訓練配對與對手推斷，故停在此步。若為網路問題，確認連線後重新雙擊本腳本即可。"
python main.py --mode build-meta
if errorlevel 1 goto :fail
echo.
echo [4/6] 延遲量測：bench（失敗只警告，不擋後續訓練）...
python main.py --mode bench
if errorlevel 1 set "WARN_BENCH=1"
if "%WARN_BENCH%"=="1" echo [警告] bench 未成功，僅影響延遲量測與推薦 sims，繼續後續步驟；請截圖上方 bench 輸出回報。
echo.
echo [5/6] 離線訓練：train 1000 局，--resume 續訓（耗時最長，請耐心等候）...
set "FAIL_STEP=[5/6] train 訓練"
set "FAIL_HINT=train 未完成就不跑 calibrate，避免校準到舊權重。重新雙擊本腳本會以 --resume 自 checkpoint 續訓，不必從零開始。"
python main.py --mode train --episodes 1000 --resume
if errorlevel 1 goto :fail
echo.
echo [6/6] 勝率校準：calibrate（自我對局蒐集，數分鐘至十餘分鐘）...
python main.py --mode calibrate
if errorlevel 1 set "WARN_CALIBRATE=1"
if "%WARN_CALIBRATE%"=="1" echo [警告] calibrate 未成功，權重仍可使用，只是勝率顯示維持未校準；請截圖上方輸出回報，事後可單獨重跑 calibrate，不必重訓。
echo.
echo ============================================
if "%WARN_BENCH%"=="1" echo  [警告] [4/6] bench 未成功，請截圖該段輸出回報。
if "%WARN_CALIBRATE%"=="1" echo  [警告] [6/6] calibrate 未成功，請截圖該段輸出回報。
if "%WARN_BENCH%%WARN_CALIBRATE%"=="00" goto :all_ok
echo  全流程已跑完，但未完全成功（見上方警告）。
echo  其餘步驟已完成，可先啟動 live 使用；警告步驟修正後
echo  可單獨重跑，不必重跑整個 setup_all。
echo ============================================
pause
exit /b 2

:all_ok
echo  全流程成功完成：更新、編譯、build-meta、bench、
echo  train 1000、calibrate 全部通過。
echo  下一步：雙擊 start_live.bat 啟動即時輔助。
echo ============================================
pause
exit /b 0

:fail
echo.
echo ============================================
echo  [錯誤] %FAIL_STEP% 失敗，已停止，不會執行後續步驟。
echo  %FAIL_HINT%
echo  請截圖上方完整錯誤訊息回報，包含步驟編號與錯誤原文，
echo  不要只截最後一行。修正後重新雙擊 setup_all.bat 即可；
echo  train 已完成的進度會以 --resume 續訓，不必從零開始。
echo ============================================
pause
exit /b 1
