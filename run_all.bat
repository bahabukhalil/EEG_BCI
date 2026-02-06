@echo off
REM Script to run all pipeline steps with logging and visualizations
REM Usage: run_all.bat

REM Set UTF-8 encoding
chcp 65001 > nul

cd /d "C:\Users\port\.vscode\EEG_BCI"

REM Create logs and plots directories
if not exist logs mkdir logs
if not exist plots mkdir plots

echo.
echo ================================================================================
echo                  Running Complete EEG BCI Pipeline with Visualizations
echo ================================================================================
echo.

REM Setup log file
set logfile=logs\pipeline_output.log
echo [START] Pipeline started on %date% %time% > %logfile%

REM Step 1: Build Dataset
echo.
echo [STEP 1/5] Building Dataset
echo ================================================================================ >> %logfile%
echo [STEP 1/5] Building Dataset >> %logfile%
echo Started: %date% %time% >> %logfile%
echo ================================================================================ >> %logfile%
python preprocessing/build_dataset.py >> %logfile% 2>&1
if %errorlevel% equ 0 (
    echo [OK] Dataset built successfully
    echo [OK] Dataset built successfully >> %logfile%
) else (
    echo [FAILED] Dataset building failed
    echo [FAILED] Dataset building failed >> %logfile%
    goto :end
)

REM Step 2: Training
echo.
echo [STEP 2/5] Training Model
echo ================================================================================ >> %logfile%
echo [STEP 2/5] Training Model >> %logfile%
echo Started: %date% %time% >> %logfile%
echo ================================================================================ >> %logfile%
python main_train.py >> %logfile% 2>&1
if %errorlevel% equ 0 (
    echo [OK] Model trained successfully
    echo [OK] Model trained successfully >> %logfile%
) else (
    echo [FAILED] Training failed
    echo [FAILED] Training failed >> %logfile%
    goto :end
)

REM Step 3: Evaluation
echo.
echo [STEP 3/5] Evaluating Model
echo ================================================================================ >> %logfile%
echo [STEP 3/5] Evaluating Model >> %logfile%
echo Started: %date% %time% >> %logfile%
echo ================================================================================ >> %logfile%
python realtime/evaluate_full_dataset.py >> %logfile% 2>&1
if %errorlevel% equ 0 (
    echo [OK] Model evaluated successfully
    echo [OK] Model evaluated successfully >> %logfile%
) else (
    echo [FAILED] Evaluation failed
    echo [FAILED] Evaluation failed >> %logfile%
    goto :end
)

REM Step 4: Real-time Simulation
echo.
echo [STEP 4/5] Running Real-time Simulation
echo ================================================================================ >> %logfile%
echo [STEP 4/5] Running Real-time Simulation >> %logfile%
echo Started: %date% %time% >> %logfile%
echo ================================================================================ >> %logfile%
python realtime/realtime_simulation.py >> %logfile% 2>&1
if %errorlevel% equ 0 (
    echo [OK] Simulation completed successfully
    echo [OK] Simulation completed successfully >> %logfile%
) else (
    echo [FAILED] Simulation failed
    echo [FAILED] Simulation failed >> %logfile%
    goto :end
)

REM Step 5: Create Visualizations
echo.
echo [STEP 5/5] Creating Visualizations
echo ================================================================================ >> %logfile%
echo [STEP 5/5] Creating Visualizations >> %logfile%
echo Started: %date% %time% >> %logfile%
echo ================================================================================ >> %logfile%
python create_visualizations.py >> %logfile% 2>&1
if %errorlevel% equ 0 (
    echo [OK] Visualizations created successfully
    echo [OK] Visualizations created successfully >> %logfile%
) else (
    echo [FAILED] Visualization creation failed
    echo [FAILED] Visualization creation failed >> %logfile%
    goto :end
)

REM Summary
:end
echo.
echo ================================================================================
echo                             SUMMARY
echo ================================================================================
echo.
echo Log file: %logfile%
echo Plots folder: plots\
echo.
echo All steps completed. Check the log file for details.
echo Visualizations saved in plots/ folder:
echo   - 01_dataset_statistics.png
echo   - 02_training_performance.png
echo   - 03_evaluation_results.png
echo   - 04_realtime_performance.png
echo   - 05_pipeline_summary.png
echo.
echo ================================================================================
echo.

REM Open log file
start notepad %logfile%

REM Open plots folder
start explorer plots\

pause
