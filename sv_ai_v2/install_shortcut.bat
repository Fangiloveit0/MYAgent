@echo off
chcp 65001 >nul
rem Step37C: keep this file pure ASCII, no parentheses in echo
rem or rem lines. See setup_all.bat header for the reason.
rem Desktop shortcut names keep their original Chinese names,
rem built in PowerShell from Unicode code points below, so the
rem bat itself needs no non-ASCII bytes and existing shortcuts
rem are overwritten instead of duplicated under English names.
cd /d "%~dp0"
echo ============================================
echo  sv_ai_v2 create desktop shortcuts
echo ============================================
echo Five shortcuts will be created on the desktop:
echo   sv_ai_v2 live assist - start live tactical assist
echo   sv_ai_v2 update      - git pull and refresh card data
echo   sv_ai_v2 train       - offline model training
echo   sv_ai_v2 ui          - open the operation panel
echo   sv_ai_v2 setup all   - retrain from scratch
echo Shortcut names on the desktop keep their original Chinese names.
echo After this, double-click a desktop shortcut, no manual cd needed.
echo.
set "SV_SRC=%~dp0"
where powershell >nul 2>nul
if errorlevel 1 (
  echo [ERROR] PowerShell not found, cannot create shortcuts.
  echo Make sure Windows PowerShell is installed and on PATH, or right-click the five bat files to create shortcuts manually.
  pause
  exit /b 1
)
for %%F in (start_live.bat update.bat start_train.bat start_ui.bat setup_all.bat) do (
  if not exist "%SV_SRC%%%F" (
    echo [ERROR] %%F not found.
    echo Make sure install_shortcut.bat sits in the same sv_ai_v2 folder as start_live.bat, update.bat, start_train.bat, start_ui.bat and setup_all.bat, then run again.
    pause
    exit /b 1
  )
)
echo Creating desktop shortcuts ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $ErrorActionPreference='Stop'; function U($s){ -join ($s -split ' ' | ForEach-Object { [char][Convert]::ToInt32($_,16) }) }; $src=$env:SV_SRC; $desktop=[Environment]::GetFolderPath('Desktop'); if (-not $desktop) { throw 'Desktop folder not found' }; $ws=New-Object -ComObject WScript.Shell; $items=@(@('start_live.bat',('sv_ai_v2 '+(U '5373 6642 8f14 52a9')+'.lnk'),'Start sv_ai_v2 live tactical assist'),@('update.bat',('sv_ai_v2 '+(U '66f4 65b0')+'.lnk'),'Update sv_ai_v2 code and card data'),@('start_train.bat',('sv_ai_v2 '+(U '8a13 7df4')+'.lnk'),'Train sv_ai_v2 model'),@('start_ui.bat',('sv_ai_v2 '+(U '64cd 4f5c 9762 677f')+'.lnk'),'Open sv_ai_v2 operation panel'),@('setup_all.bat',('sv_ai_v2 '+(U '91cd 8a13')+'.lnk'),'Retrain sv_ai_v2 model from scratch')); foreach ($i in $items) { $lnk=$ws.CreateShortcut((Join-Path $desktop $i[1])); $lnk.TargetPath=Join-Path $src $i[0]; $lnk.WorkingDirectory=$src.TrimEnd('\'); $lnk.Description=$i[2]; $lnk.Save(); Write-Host ('Created shortcut: '+$i[1]) } } catch { Write-Host ('[ERROR] Failed to create shortcuts: '+$_.Exception.Message); exit 1 }"
if errorlevel 1 (
  echo [ERROR] Failed to create shortcuts. Please screenshot the output above and report it.
  pause
  exit /b 1
)
echo.
echo Done: five shortcuts are on the desktop, double-click to use.
echo Shortcuts point at the current folder: %SV_SRC%
echo If the sv_ai_v2 folder is moved or renamed later, run this file again to refresh the shortcuts.
pause
