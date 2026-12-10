
@echo off
setlocal

:: Get today's date dynamically (YYYY-MM-DD)
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set "RUN_DATE=%%i"

echo =====================================
echo Running daily pipeline for %RUN_DATE%
echo =====================================

:: First: Bootstrap
call "%~dp0run_daily.bat" --bootstrap --date %RUN_DATE%

if errorlevel 1 (
    echo Bootstrap failed!
    exit /b 1
)

:: Second: Regular daily execution
call "%~dp0run_daily.bat" --date %RUN_DATE%

if errorlevel 1 (
    echo Daily execution failed!
    exit /b 1
)

echo Pipeline completed successfully.
endlocal
