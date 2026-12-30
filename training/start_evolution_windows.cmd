@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 goto workdir_error
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
title RED-ALPHA - Local launcher
echo [RED-ALPHA] Opening the formal training wizard.
if not exist "redalpha\__init__.py" goto missing_project
if not exist ".venv\Scripts\python.exe" goto no_venv
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto no_venv
".venv\Scripts\python.exe" -m redalpha.evolution wizard %*
set "RA_EXIT=%ERRORLEVEL%"
goto finish
:no_venv
echo [ERROR] Install the project training dependencies first.
echo Run install_windows.cmd or open the GUI system settings.
set "RA_EXIT=3"
goto finish
:finish
if "%RA_EXIT%"=="0" goto success
echo [ERROR] The operation failed. Keep the error output above.
popd
pause
exit /b %RA_EXIT%
:success
popd
exit /b 0
:missing_project
echo [ERROR] Extract the entire ZIP or place this launcher beside the redalpha folder.
set "RA_EXIT=2"
goto finish
:missing_python
echo [ERROR] A compatible Python is required. Python 3.12 is recommended.
set "RA_EXIT=3"
goto finish
:workdir_error
echo [ERROR] Cannot open the project directory. Extract the ZIP first.
pause
exit /b 2
