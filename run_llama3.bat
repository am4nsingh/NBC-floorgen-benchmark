@echo off
REM ============================================================
REM  run_llama3.bat
REM  Runs the NBC Floor Plan Benchmark using Llama 3 via Ollama.
REM
REM  BEFORE running this:
REM    1. Install Ollama from https://ollama.com
REM    2. Open a terminal and run:  ollama pull llama3
REM    3. Run install_deps.bat once to install Python packages
REM    4. Run generate_dataset.bat ONCE to create the 600-plan dataset
REM
REM  Then double-click this file or run from Command Prompt.
REM ============================================================

SET VENV_PYTHON=C:\Users\amans\Documents\Claude\Projects\Floor Plans\resnet\Scripts\python.exe
SET BENCHMARK_DIR=C:\Users\amans\Documents\Claude\Projects\Floor Plans Benchmarking
SET RESPLAN_PKL=C:\Users\amans\Documents\Claude\Projects\Floor Plans\ResPlan\ResPlan.pkl
SET DATASET_FILE=%BENCHMARK_DIR%\datasets\paper_600.json
SET OLLAMA_URL=http://localhost:11434

REM ── Change to benchmark directory so Python finds all modules ──
cd /d "%BENCHMARK_DIR%"

REM ── Number of plans for the standard (no-mutation) test ──
SET SAMPLE_SIZE=20

echo.
echo ============================================================
echo  NBC Floor Plan Benchmark - Llama 3 (Ollama)
echo ============================================================
echo  Python  : %VENV_PYTHON%
echo  Dataset : %DATASET_FILE%
echo  Ollama  : %OLLAMA_URL%
echo ============================================================
echo.

REM Check Python exists
IF NOT EXIST "%VENV_PYTHON%" (
    echo ERROR: Python not found at %VENV_PYTHON%
    pause
    exit /b 1
)

REM Check Ollama is running
echo Checking Ollama is running...
curl -s "%OLLAMA_URL%/api/tags" >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo.
    echo ERROR: Ollama is not running at %OLLAMA_URL%
    echo.
    echo Please:
    echo   1. Install Ollama from https://ollama.com
    echo   2. Open a new terminal and run: ollama serve
    echo   3. In another terminal run:     ollama pull llama3
    echo   4. Then run this script again
    echo.
    pause
    exit /b 1
)
echo   Ollama is running OK.
echo.

REM Check llama3 model is pulled
echo Checking llama3 model is available...
curl -s "%OLLAMA_URL%/api/tags" | findstr "llama3" >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo.
    echo llama3 model not found. Pulling it now (this may take several minutes)...
    echo.
    curl -X POST "%OLLAMA_URL%/api/pull" -d "{\"name\":\"llama3\"}"
    echo.
)
echo   llama3 model found OK.
echo.

REM Set environment variables
SET RESPLAN_PKL_PATH=%RESPLAN_PKL%
SET OLLAMA_BASE_URL=%OLLAMA_URL%

REM ── Check if pre-generated dataset exists ──────────────────
IF NOT EXIST "%DATASET_FILE%" (
    echo.
    echo Pre-generated dataset not found at:
    echo   %DATASET_FILE%
    echo.
    echo Generating it now (one-time operation)...
    echo.
    "%VENV_PYTHON%" "%BENCHMARK_DIR%\generate_dataset.py" ^
        --pkl "%RESPLAN_PKL%" ^
        --output "%DATASET_FILE%"
    IF %ERRORLEVEL% NEQ 0 (
        echo.
        echo Dataset generation failed. Check the error above.
        pause
        exit /b 1
    )
    echo.
)

echo Using pre-generated dataset: %DATASET_FILE%
echo.

REM ── Run standard benchmark (no mutations) ──────────────────
echo [STEP 1/2] Running standard NBC compliance benchmark...
echo            (Testing if llama3 can evaluate clean plans correctly)
echo.
"%VENV_PYTHON%" "%BENCHMARK_DIR%\run_benchmark.py" ^
    --pkl "%RESPLAN_PKL%" ^
    --sample %SAMPLE_SIZE% ^
    --llms llama3 ^
    --tag llama3_standard ^
    --log-level INFO

IF %ERRORLEVEL% NEQ 0 (
    echo.
    echo Standard benchmark failed. Check the error above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Standard benchmark complete!
echo  Results saved to: %BENCHMARK_DIR%\results\llama3_standard\
echo ============================================================
echo.

REM ── Run violation detection benchmark (using saved dataset) ─
echo [STEP 2/2] Running violation detection benchmark...
echo            (Testing if llama3 can spot illegal plans)
echo            Using pre-generated 600-plan dataset
echo.
"%VENV_PYTHON%" "%BENCHMARK_DIR%\run_benchmark.py" ^
    --dataset "%DATASET_FILE%" ^
    --llms llama3 ^
    --tag llama3_violations ^
    --log-level INFO

IF %ERRORLEVEL% NEQ 0 (
    echo.
    echo Violation detection benchmark failed. Check the error above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  ALL DONE!
echo.
echo  Results:
echo    Standard   : %BENCHMARK_DIR%\results\llama3_standard\
echo    Violations : %BENCHMARK_DIR%\results\llama3_violations\
echo.
echo  Open the .txt report files to see how llama3 performed.
echo ============================================================
echo.
pause
