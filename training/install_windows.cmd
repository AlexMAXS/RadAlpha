@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 goto workdir_error
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
title RED-ALPHA - Local launcher
echo [RED-ALPHA] Installing training dependencies. Options: cpu or cu126.
if not exist "redalpha\__init__.py" goto missing_project
if exist ".venv\Scripts\python.exe" goto install_deps
if exist ".venv" goto broken_venv
where py.exe >nul 2>nul
if errorlevel 1 goto try_python
py -3.12 -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)" >nul 2>nul
if not errorlevel 1 goto create_py312
py -3 -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)" >nul 2>nul
if not errorlevel 1 goto create_py3
:try_python
where python.exe >nul 2>nul
if errorlevel 1 goto missing_python
python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)" >nul 2>nul
if errorlevel 1 goto missing_python
goto create_python
:create_py312
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto install_deps
:create_py3
py -3 -m venv .venv
if errorlevel 1 goto failed
goto install_deps
:create_python
python -m venv .venv
if errorlevel 1 goto failed
goto install_deps
:install_deps
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)" >nul 2>nul
if errorlevel 1 goto broken_venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
if /I "%~1"=="cu126" goto gpu_wheel
if /I "%~1"=="cpu" goto cpu_wheel
".venv\Scripts\python.exe" -c "import torch; assert torch.version.cuda" >nul 2>nul
if not errorlevel 1 goto gpu_wheel
:cpu_wheel
set "WHEEL=cpu"
".venv\Scripts\python.exe" -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
goto requirements
:gpu_wheel
set "WHEEL=cu126"
".venv\Scripts\python.exe" -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto failed
:requirements
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
if "%WHEEL%"=="cpu" goto node_check
".venv\Scripts\python.exe" -c "from redalpha.devices import probe; r=probe(); print(r); assert r['available']"
if errorlevel 1 goto failed
:node_check
where node.exe >nul 2>nul
if errorlevel 1 goto missing_node
node -e "process.exit(Number(process.versions.node.split('.')[0]) >= 20 ? 0 : 1)"
if errorlevel 1 goto missing_node
where npm.cmd >nul 2>nul
if errorlevel 1 goto missing_node
pushd bridge
if errorlevel 1 goto failed
call npm.cmd ci --ignore-scripts --no-audit --no-fund
if errorlevel 1 goto bridge_failed
call npm.cmd run build
if errorlevel 1 goto bridge_failed
popd
echo [OK] Installation complete. Run START_RA2_GUI.cmd.
set "RA_EXIT=0"
goto finish
:bridge_failed
popd
goto failed
:missing_node
echo [WARN] Training dependencies installed. Node.js 20+ and npm are needed for the real-game bridge.
goto failed
:broken_venv
echo [ERROR] The existing .venv is incomplete or incompatible. It has not been deleted.
goto failed
:failed
set "RA_EXIT=1"
goto finish
:finish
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
