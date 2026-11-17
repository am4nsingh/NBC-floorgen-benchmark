@echo off
REM Double-click launcher for push_to_github.ps1
REM (just calls PowerShell with the right execution policy)

cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0push_to_github.ps1"
pause
