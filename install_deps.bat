@echo off
REM ============================================================
REM  install_deps.bat
REM  Installs the extra packages needed for the NBC benchmark
REM  into your existing resnet Python environment.
REM
REM  Run this ONCE before running the benchmark.
REM  Double-click this file or run it from Command Prompt.
REM ============================================================

SET VENV_PYTHON=C:\Users\amans\Documents\Claude\Projects\Floor Plans\resnet\Scripts\python.exe

echo.
echo ============================================================
echo  NBC Benchmark - Dependency Installer
echo ============================================================
echo  Using Python: %VENV_PYTHON%
echo.

REM Check Python exists
IF NOT EXIST "%VENV_PYTHON%" (
    echo ERROR: Python not found at %VENV_PYTHON%
    echo Please check the path and try again.
    pause
    exit /b 1
)

echo [1/2] Installing openai package (needed for Ollama API compatibility)...
"%VENV_PYTHON%" -m pip install "openai>=1.30" --quiet
IF %ERRORLEVEL% NEQ 0 (
    echo WARNING: openai install failed. Ollama will use raw HTTP fallback instead.
    echo          This is OK - the benchmark will still work.
)

echo [2/2] Verifying key packages are available...
"%VENV_PYTHON%" -c "import shapely; print('  shapely OK:', shapely.__version__)"
"%VENV_PYTHON%" -c "import networkx; print('  networkx OK:', networkx.__version__)"
"%VENV_PYTHON%" -c "import matplotlib; print('  matplotlib OK:', matplotlib.__version__)"
"%VENV_PYTHON%" -c "import requests; print('  requests OK:', requests.__version__)"
"%VENV_PYTHON%" -c "import tqdm; print('  tqdm OK')"

echo.
echo ============================================================
echo  Done! You can now run run_llama3.bat
echo ============================================================
echo.
pause
