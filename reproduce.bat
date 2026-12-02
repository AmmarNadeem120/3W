@echo off
rem Regenerate the benchmark results and open the explorer. See SETUP.md.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "src\reproduce.ps1" %*
set "reproduce_exit=%ERRORLEVEL%"
echo.
if "%reproduce_exit%"=="0" (
    echo Finished. The log is runs\reproduce.log.
) else (
    echo Reproduction stopped. See the error above and runs\reproduce.log.
)
if "%~1"=="" pause
exit /b %reproduce_exit%
