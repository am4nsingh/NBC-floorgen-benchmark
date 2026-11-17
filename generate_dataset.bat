@echo off
REM ============================================================
REM  generate_dataset.bat
REM  One-time script to generate the 600-plan benchmark dataset.
REM
REM  This creates a JSON file at datasets\paper_600.json that
REM  contains all 600 plans (300 legal + 100 subtle + 100 medium
REM  + 100 obvious violations) with ground truth.
REM
REM  Run this ONCE.  Then use --dataset in all benchmark runs
REM  to skip regeneration.
REM
REM  Requires: ResPlan.pkl + Shapely + NetworkX (in the venv)
REM ============================================================

SET VENV_PYTHON=C:\Users\amans\Documents\Claude\Projects\Floor Plans\resnet\Scripts\python.exe
SET BENCHMARK_DIR=C:\Users\amans\Documents\Claude\Projects\Floor Plans Benchmarking
SET RESPLAN_PKL=C:\Users\amans\Documents\Claude\Projects\Floor Plans\ResPlan\ResPlan.pkl
SET OUTPUT_FILE=%BENCHMARK_DIR%\datasets\paper_600.json

REM ── Change to the benchmark directory so Python can find all modules ──
cd /d "%BENCHMARK_DIR%"

echo.
echo ============================================================
echo  NBC Benchmark — Dataset Generator (one-time)
echo ============================================================
echo  Python      : %VENV_PYTHON%
echo  Directory   : %BENCHMARK_DIR%
echo  ResPlan.pkl : %RESPLAN_PKL%
echo  Output      : %OUTPUT_FILE%
echo ============================================================
echo.

REM Check Python exists
IF NOT EXIST "%VENV_PYTHON%" (
    echo ERROR: Python not found at %VENV_PYTHON%
    echo.
    echo Please check the VENV_PYTHON path in this .bat file.
    pause
    exit /b 1
)

REM Check benchmark directory exists
IF NOT EXIST "%BENCHMARK_DIR%" (
    echo ERROR: Benchmark directory not found at %BENCHMARK_DIR%
    pause
    exit /b 1
)

REM Check generate_dataset.py exists
IF NOT EXIST "%BENCHMARK_DIR%\generate_dataset.py" (
    echo ERROR: generate_dataset.py not found at %BENCHMARK_DIR%
    echo Please make sure the file is saved to that folder.
    pause
    exit /b 1
)

REM Check dataset source exists
IF NOT EXIST "%RESPLAN_PKL%" (
    echo ERROR: ResPlan.pkl not found at %RESPLAN_PKL%
    pause
    exit /b 1
)

REM Check if dataset already exists
IF EXIST "%OUTPUT_FILE%" (
    echo.
    echo Dataset already exists at:
    echo   %OUTPUT_FILE%
    echo.
    SET /P OVERWRITE="Regenerate it? (y/N): "
    IF /I NOT "%OVERWRITE%"=="y" (
        echo Keeping existing dataset. Done.
        pause
        exit /b 0
    )
)

echo Generating 600-plan dataset...
echo (300 legal + 100 subtle + 100 medium + 100 obvious violations)
echo This may take a few minutes...
echo.

"%VENV_PYTHON%" "%BENCHMARK_DIR%\generate_dataset.py" ^
    --pkl "%RESPLAN_PKL%" ^
    --output "%OUTPUT_FILE%"

IF %ERRORLEVEL% NEQ 0 (
    echo.
    echo Dataset generation FAILED. Check the error above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Dataset generated successfully!
echo.
echo  File: %OUTPUT_FILE%
echo.
echo  You can now run benchmarks using this dataset:
echo    run_llama3.bat             (uses dataset automatically)
echo    python run_benchmark.py --dataset "%OUTPUT_FILE%" --llms gpt4o
echo    python run_paper_benchmark.py --dataset "%OUTPUT_FILE%" --llms claude
echo ============================================================
echo.
pause
