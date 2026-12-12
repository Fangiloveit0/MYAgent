@echo off
chcp 65001 >nul
setlocal
title sv_ai_v2 setup_all
rem ============================================================
rem  sv_ai_v2 setup_all one-click full pipeline, Step 33.
rem  IMPORTANT, Step 37C: this file must stay pure ASCII.
rem  cmd.exe parses batch files in the OEM codepage, 950 on
rem  Traditional Chinese Windows, and tracks file offsets in
rem  bytes. UTF-8 Chinese text plus chcp 65001 makes offsets
rem  drift after the codepage switch, so cmd executes line
rem  fragments such as a stray warning tag or a cut-off word.
rem  A UTF-8 BOM is not a fix either, cmd does not skip it and
rem  the first line breaks. ASCII bytes decode identically in
rem  every codepage, so offsets stay exact. chcp 65001 is kept
rem  only so Python and git can print Chinese output correctly.
rem  Also avoid parentheses and unescaped special characters
rem  in echo, rem, set and title lines. A closing parenthesis
rem  inside an if block ends the block early. Tests enforce
rem  both rules, see tests/test_step37c.py.
rem
rem  Order: 1/6 git update, 2/6 recompile effects,
rem  3/6 build-meta, 4/6 bench, 5/6 train 1000,
rem  6/6 calibrate.
rem
rem  Failure policy:
rem  - Steps 1, 2, 3 and 5 are fatal stops. Later steps depend
rem    on their output, new code, new effects, meta deck
rem    mapping and new weights. Continuing after a failure
rem    would waste a long training run or calibrate stale
rem    weights and mislead the display. build-meta is only a
rem    warning in update.bat, but here it feeds training pairs,
rem    so it is upgraded to fatal.
rem  - Step 4 bench is warn-and-continue. It only measures
rem    latency and recommends sims, and before training there
rem    may be no weights yet, so it must not block training.
rem  - Step 6 calibrate warns but marks the run not fully
rem    successful. Trained weights stay usable, win rate just
rem    stays uncalibrated, and calibrate can be rerun alone.
rem  Exit codes: 0 all ok, 1 fatal step failed and stopped,
rem  2 finished with warnings.
rem ============================================================
cd /d "%~dp0.."
echo ============================================
echo  sv_ai_v2 setup_all one-click full pipeline
echo  update, recompile effects, build-meta, bench,
echo  train 1000 games, calibrate win rate
echo ============================================
echo Estimated time: about 15 to 40 minutes, depends on CPU.
echo   Train 1000 games takes 10 minutes or more, calibrate
echo   takes several to over ten minutes, other steps usually
echo   finish within a few minutes each. CPU load is high, the
echo   game and live may slow down, do not play matches now.
echo To stop: press Ctrl+C at any time. If asked Terminate
echo   batch job, type Y to confirm. Run this script again to
echo   resume, train uses --resume from its checkpoint, no
echo   need to start over. If only calibrate is missing, run
echo   that step alone instead of the whole pipeline.
echo.
set "FAIL_STEP=preflight checks"
set "FAIL_HINT=Make sure this script runs inside the sv_ai_v2 folder of the MYAgent repo. Do not copy the bat alone to the desktop, use a shortcut there instead."
if not exist "sv_ai_v2\main.py" goto :fail
set "FAIL_HINT=git not found. Install Git, make sure it is on PATH, then reopen this window and run again."
where git >nul 2>nul
if errorlevel 1 goto :fail
set "FAIL_HINT=python not found. Install Python 3.11, tick add to PATH, then reopen this window and run again."
where python >nul 2>nul
if errorlevel 1 goto :fail
rem Step35A: where may find the WindowsApps store stub, so run
rem --version to prove python really works before step 2.
set "FAIL_HINT=python cannot actually run, it may only be the Microsoft Store stub. Install Python 3.11, tick add to PATH, reopen this window and run again."
python --version >nul 2>nul
if errorlevel 1 goto :fail
set "WARN_BENCH=0"
set "WARN_CALIBRATE=0"
echo Press any key to start. To cancel, close this window or press Ctrl+C.
pause >nul
echo.
echo [1/6] Updating code: git checkout main, git pull ...
set "FAIL_STEP=[1/6] git update"
set "FAIL_HINT=Common causes: uncommitted local changes conflicting with the update, network down, or not logged in to GitHub. Do not delete or overwrite files yourself. Screenshot this output and report it first."
git checkout main
if errorlevel 1 goto :fail
git pull
if errorlevel 1 goto :fail
cd /d "%~dp0"
echo.
echo [2/6] Recompiling card effects: compile_effects_llm --provider local --force ...
set "FAIL_STEP=[2/6] effect recompile"
set "FAIL_HINT=Training on stale effects would be wrong, so the pipeline stops here. Screenshot the error above and report it, do not skip ahead to train."
python compile_effects_llm.py --provider local --force
if errorlevel 1 goto :fail
echo.
echo [3/6] Updating meta deck mapping: build-meta ...
set "FAIL_STEP=[3/6] build-meta"
set "FAIL_HINT=A wrong meta deck mapping would pollute training pairs and opponent inference, so the pipeline stops here. If it is a network problem, check the connection and run this script again."
python main.py --mode build-meta
if errorlevel 1 goto :fail
echo.
echo [4/6] Latency check: bench. Failure only warns, training still runs ...
python main.py --mode bench
if errorlevel 1 set "WARN_BENCH=1"
if "%WARN_BENCH%"=="1" echo [WARNING] bench did not succeed. Only latency measurement and recommended sims are affected, continuing. Please screenshot the bench output above and report it.
echo.
echo [5/6] Offline training: train 1000 games with --resume. Longest step, please wait ...
set "FAIL_STEP=[5/6] train"
set "FAIL_HINT=Calibrating stale weights would mislead, so calibrate is skipped. Run this script again and train resumes from its checkpoint, no need to start over."
python main.py --mode train --episodes 1000 --resume
if errorlevel 1 goto :fail
echo.
echo [6/6] Win rate calibration: calibrate 90 games. Self-play collection, several to over ten minutes ...
rem Step37B: pass --games 90 explicitly, matching
rem calibration.DEFAULT_GAMES. The old default of 60 games
rem measured only 175 samples, below the n at least 200
rem threshold, so the fit was rejected.
python main.py --mode calibrate --games 90
if errorlevel 1 set "WARN_CALIBRATE=1"
if "%WARN_CALIBRATE%"=="1" echo [WARNING] calibrate did not succeed. Weights are still usable, win rate just stays uncalibrated. Please screenshot the output above and report it. Calibrate can be rerun alone later, no retraining needed.
echo.
echo ============================================
if "%WARN_BENCH%"=="1" echo  [WARNING] [4/6] bench did not succeed, please screenshot that section and report it.
if "%WARN_CALIBRATE%"=="1" echo  [WARNING] [6/6] calibrate did not succeed, please screenshot that section and report it.
if "%WARN_BENCH%%WARN_CALIBRATE%"=="00" goto :all_ok
echo  Pipeline finished, but not fully successful, see warnings above.
echo  Other steps are done, live can be started now. After fixing
echo  the warned step, rerun only that step, not all of setup_all.
echo ============================================
pause
exit /b 2

:all_ok
echo  Full pipeline succeeded: update, compile, build-meta, bench,
echo  train 1000 and calibrate all passed.
echo  Next step: double-click start_live.bat to start live assist.
echo ============================================
pause
exit /b 0

:fail
echo.
echo ============================================
echo  [ERROR] %FAIL_STEP% failed, stopped. Later steps will not run.
echo  %FAIL_HINT%
echo  Please screenshot the full error above, including the step
echo  number and the original error text, not only the last line.
echo  After fixing it, double-click setup_all.bat again. Finished
echo  train progress resumes with --resume, no need to start over.
echo ============================================
pause
exit /b 1
