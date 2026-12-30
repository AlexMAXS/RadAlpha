@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 goto workdir_error
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
title RED-ALPHA - Local launcher
echo [RED-ALPHA] Checking local GUI connectivity. No training will be started.
if not exist "redalpha\__init__.py" goto missing_project
if exist ".venv\Scripts\python.exe" goto try_venv
goto try_launcher
:try_venv
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 goto run_venv
echo [WARN] The project virtual environment could not start. Trying installed Python for the GUI.
:try_launcher
where py.exe >nul 2>nul
if errorlevel 1 goto try_python
py -3.12 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 goto run_py312
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 goto run_py3
:try_python
where python.exe >nul 2>nul
if errorlevel 1 goto missing_python
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto missing_python
goto run_python
:run_venv
".venv\Scripts\python.exe" -m redalpha.gui_server --diagnose --no-browser %*
set "RA_EXIT=%ERRORLEVEL%"
goto finish
:run_py312
py -3.12 -m redalpha.gui_server --diagnose --no-browser %*
set "RA_EXIT=%ERRORLEVEL%"
goto finish
:run_py3
py -3 -m redalpha.gui_server --diagnose --no-browser %*
set "RA_EXIT=%ERRORLEVEL%"
goto finish
:run_python
python -m redalpha.gui_server --diagnose --no-browser %*
set "RA_EXIT=%ERRORLEVEL%"
goto finish
:finish
echo [REPORT] gui_data/startup_check.json
echo [LOG] gui_data/startup.log
if "%RA_EXIT%"=="0" goto success
echo [ERROR] The operation failed. Keep the error output above.
popd
pause
exit /b %RA_EXIT%
:success
popd
pause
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
