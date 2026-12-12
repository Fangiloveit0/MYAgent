@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 建立桌面捷徑
echo ============================================
echo 將在桌面建立三個捷徑：
echo   sv_ai_v2 即時輔助 - 啟動 live 即時戰術輔助
echo   sv_ai_v2 更新     - git pull 並更新卡片資料
echo   sv_ai_v2 訓練     - 離線訓練模型
echo 之後雙擊桌面捷徑即可，不必再手動切換目錄。
echo.
set "SV_SRC=%~dp0"
where powershell >nul 2>nul
if errorlevel 1 (
  echo [錯誤] 找不到 PowerShell，無法建立捷徑。
  echo 請確認 Windows PowerShell 已安裝並在 PATH 中，或手動對三個 bat 按右鍵建立捷徑。
  pause
  exit /b 1
)
for %%F in (start_live.bat update.bat start_train.bat) do (
  if not exist "%SV_SRC%%%F" (
    echo [錯誤] 找不到 %%F。
    echo 請確認 install_shortcut.bat 與 start_live.bat、update.bat、start_train.bat 放在同一個 sv_ai_v2 目錄，再重新執行。
    pause
    exit /b 1
  )
)
echo 正在建立桌面捷徑...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $ErrorActionPreference='Stop'; $src=$env:SV_SRC; $desktop=[Environment]::GetFolderPath('Desktop'); if (-not $desktop) { throw '找不到桌面目錄' }; $ws=New-Object -ComObject WScript.Shell; $items=@(@('start_live.bat','sv_ai_v2 即時輔助.lnk','啟動 sv_ai_v2 即時戰術輔助 live'),@('update.bat','sv_ai_v2 更新.lnk','更新 sv_ai_v2 程式與卡片資料'),@('start_train.bat','sv_ai_v2 訓練.lnk','訓練 sv_ai_v2 模型')); foreach ($i in $items) { $lnk=$ws.CreateShortcut((Join-Path $desktop $i[1])); $lnk.TargetPath=Join-Path $src $i[0]; $lnk.WorkingDirectory=$src.TrimEnd('\'); $lnk.Description=$i[2]; $lnk.Save(); Write-Host ('已建立捷徑：'+$i[1]) } } catch { Write-Host ('[錯誤] 建立捷徑失敗：'+$_.Exception.Message); exit 1 }"
if errorlevel 1 (
  echo [錯誤] 建立捷徑失敗，請看上方訊息並截圖回報。
  pause
  exit /b 1
)
echo.
echo 完成：三個捷徑已建立在桌面，雙擊即可使用。
echo 捷徑指向目前目錄：%SV_SRC%
echo 若之後搬移或改名 sv_ai_v2 資料夾，請重新執行本檔更新捷徑。
pause
