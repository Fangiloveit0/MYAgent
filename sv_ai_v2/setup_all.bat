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
rem  Order: 1/7 git update, 2/7 crawl latest cards,
rem  3/7 recompile latest 6 sets, 4/7 build-meta,
rem  5/7 bench, 6/7 reset old model and sandbox CR then
rem  train 1000 from scratch, 7/7 calibrate.
rem
rem  Failure policy:
rem  - Steps 1, 2, 3, 4 and 6 are fatal stops. The reset in
rem    step 6 is fatal too. Later steps depend
rem    on their output, new code, new effects, meta deck
rem    mapping and new weights. Continuing after a failure
rem    would waste a long training run or calibrate stale
rem    weights and mislead the display. build-meta is only a
rem    warning in update.bat, but here it feeds training pairs,
rem    so it is upgraded to fatal.
rem  - Step 5 bench is warn-and-continue. It only measures
rem    latency and recommends sims, and before training there
rem    may be no weights yet, so it must not block training.
rem  - Step 7 calibrate warns but marks the run not fully
rem    successful. Trained weights stay usable, win rate just
rem    stays uncalibrated, and calibrate can be rerun alone.
rem  Exit codes: 0 all ok, 1 fatal step failed and stopped,
rem  2 finished with warnings.
rem ============================================================
cd /d "%~dp0.."
echo ============================================
echo  sv_ai_v2 setup_all one-click full pipeline
echo  update, crawl latest cards, recompile latest 6 sets,
echo  build-meta, bench, reset old model, train 1000 from scratch, calibrate
echo ============================================
echo Estimated time: about 15 to 40 minutes, depends on CPU.
echo   Train 1000 games takes 10 minutes or more, calibrate
echo   takes several to over ten minutes, other steps usually
echo   finish within a few minutes each. CPU load is high, the
echo   game and live may slow down, do not play matches now.
echo WARNING: step 6 backs up old weights and sandbox state
echo   with a date suffix, resets sandbox CR to 1500, then
echo   trains from scratch without resume. Old backups are kept.
echo To stop: press Ctrl+C at any time. If asked Terminate
echo   batch job, type Y to confirm. Running setup_all again
echo   resets the model again, so do not rerun the whole
echo   pipeline just to redo calibrate. Run that step alone.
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
echo [1/7] Updating code: git checkout main, git pull ...
set "FAIL_STEP=[1/7] git update"
set "FAIL_HINT=Common causes: uncommitted local changes conflicting with the update, network down, or not logged in to GitHub. Do not delete or overwrite files yourself. Screenshot this output and report it first."
git checkout main
if errorlevel 1 goto :fail
git pull
if errorlevel 1 goto :fail
cd /d "%~dp0"
echo.
echo [2/7] Crawling latest card pool: main --mode crawl --max-pages 60 ...
set "FAIL_STEP=[2/7] card crawl"
set "FAIL_HINT=The latest card text is required before effect compile. Check network and Chromium, screenshot this output, then run setup_all again. Existing cards and training data are kept."
python main.py --mode crawl --max-pages 60
if errorlevel 1 goto :fail
echo.
echo [3/7] Recompiling latest 6 sets: compile_effects_llm --provider local --force ...
set "FAIL_STEP=[3/7] effect recompile"
set "FAIL_HINT=Training on stale effects would be wrong, so the pipeline stops here. Screenshot the error above and report it, do not skip ahead to train."
python compile_effects_llm.py --provider local --force
if errorlevel 1 goto :fail
echo.
echo [4/7] Updating meta deck mapping: build-meta ...
set "FAIL_STEP=[4/7] build-meta"
set "FAIL_HINT=A wrong meta deck mapping would pollute training pairs and opponent inference, so the pipeline stops here. If it is a network problem, check the connection and run this script again."
python main.py --mode build-meta
if errorlevel 1 goto :fail
echo.
echo [5/7] Latency check: bench. Failure only warns, training still runs ...
python main.py --mode bench
if errorlevel 1 set "WARN_BENCH=1"
if "%WARN_BENCH%"=="1" echo [WARNING] bench did not succeed. Only latency measurement and recommended sims are affected, continuing. Please screenshot the bench output above and report it.
echo.
echo [6/7] Reset old model and sandbox CR, then train 1000 games from scratch with parallel workers. Longest step, please wait ...
set "FAIL_STEP=[6/7] reset and train"
set "FAIL_HINT=Reset or training failed, so calibrate is skipped. Dated backups are kept. Screenshot the error above and report it. Do not train by hand before the reset succeeds, or polluted old weights may load again."
python reset_model_state.py
if errorlevel 1 goto :fail
python main.py --mode train --episodes 1000 --workers -1
if errorlevel 1 goto :fail
echo.
echo [7/7] Win rate calibration: calibrate 90 games. Self-play collection, several to over ten minutes ...
rem Step37B: pass --games 90 explicitly, matching
rem calibration.DEFAULT_GAMES. The old default of 60 games
rem measured only 175 samples, below the n at least 200
rem threshold, so the fit was rejected.
python main.py --mode calibrate --games 90
if errorlevel 1 set "WARN_CALIBRATE=1"
if "%WARN_CALIBRATE%"=="1" echo [WARNING] calibrate did not succeed. Weights are still usable, win rate just stays uncalibrated. Please screenshot the output above and report it. Calibrate can be rerun alone later, no retraining needed.
echo.
echo ============================================
if "%WARN_BENCH%"=="1" echo  [WARNING] [5/7] bench did not succeed, please screenshot that section and report it.
if "%WARN_CALIBRATE%"=="1" echo  [WARNING] [7/7] calibrate did not succeed, please screenshot that section and report it.
if "%WARN_BENCH%%WARN_CALIBRATE%"=="00" goto :all_ok
echo  Pipeline finished, but not fully successful, see warnings above.
echo  Other steps are done, live can be started now. After fixing
echo  the warned step, rerun only that step, not all of setup_all.
echo ============================================
pause
exit /b 2

:all_ok
echo  Full pipeline succeeded: update, crawl, compile, build-meta, bench,
echo  reset, train 1000 from scratch and calibrate all passed.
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
echo  After fixing it, double-click setup_all.bat again. Note
echo  that setup_all resets the model again with dated backups.
echo ============================================
pause
exit /b 1
