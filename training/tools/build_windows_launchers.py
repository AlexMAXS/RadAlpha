"""Release helper: emit only ASCII, CRLF Windows command scripts.

The command files intentionally avoid code-page changes and parenthesized CMD
control-flow blocks. The Python application continues to display Chinese.
"""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECK_GUI = '-c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"'
CHECK_TRAIN = '-c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)"'


def head(message):
    return [
        '@echo off',
        'setlocal EnableExtensions DisableDelayedExpansion',
        'pushd "%~dp0"',
        'if errorlevel 1 goto workdir_error',
        'set "PYTHONUTF8=1"',
        'set "PYTHONUNBUFFERED=1"',
        'title RED-ALPHA - Local launcher',
        'echo [RED-ALPHA] '+message,
        r'if not exist "redalpha\__init__.py" goto missing_project',
    ]


def finish(always_pause=False, diagnostic=False):
    out=[':finish']
    if diagnostic:
        out+=['echo [REPORT] gui_data/startup_check.json','echo [LOG] gui_data/startup.log']
    out += [
        'if "%RA_EXIT%"=="0" goto success',
        'echo [ERROR] The operation failed. Keep the error output above.',
        'popd', 'pause', 'exit /b %RA_EXIT%',
        ':success', 'popd',
    ]
    if always_pause:out+=['pause']
    out += ['exit /b 0',
            ':missing_project',
            'echo [ERROR] Extract the entire ZIP or place this launcher beside the redalpha folder.',
            'set "RA_EXIT=2"', 'goto finish',
            ':missing_python',
            'echo [ERROR] A compatible Python is required. Python 3.12 is recommended.',
            'set "RA_EXIT=3"', 'goto finish',
            ':workdir_error','echo [ERROR] Cannot open the project directory. Extract the ZIP first.',
            'pause','exit /b 2']
    return out


def launch(command, message, *, always_pause=False, diagnostic=False, require_venv=False):
    lines=head(message)
    if require_venv:
        lines += ['if not exist ".venv\\Scripts\\python.exe" goto no_venv',
                  '".venv\\Scripts\\python.exe" '+CHECK_GUI+' >nul 2>nul',
                  'if errorlevel 1 goto no_venv',
                  '".venv\\Scripts\\python.exe" '+command+' %*',
                  'set "RA_EXIT=%ERRORLEVEL%"','goto finish',
                  ':no_venv','echo [ERROR] Install the project training dependencies first.',
                  'echo Run install_windows.cmd or open the GUI system settings.',
                  'set "RA_EXIT=3"','goto finish']
    else:
        lines += [
            'if exist ".venv\\Scripts\\python.exe" goto try_venv',
            'goto try_launcher',
            ':try_venv',
            '".venv\\Scripts\\python.exe" '+CHECK_GUI+' >nul 2>nul',
            'if not errorlevel 1 goto run_venv',
            'echo [WARN] The project virtual environment could not start. Trying installed Python for the GUI.',
            ':try_launcher',
            'where py.exe >nul 2>nul','if errorlevel 1 goto try_python',
            'py -3.12 '+CHECK_GUI+' >nul 2>nul','if not errorlevel 1 goto run_py312',
            'py -3 '+CHECK_GUI+' >nul 2>nul','if not errorlevel 1 goto run_py3',
            ':try_python','where python.exe >nul 2>nul','if errorlevel 1 goto missing_python',
            'python '+CHECK_GUI+' >nul 2>nul','if errorlevel 1 goto missing_python',
            'goto run_python',
        ]
        for label,exe in [('run_venv','".venv\\Scripts\\python.exe"'),('run_py312','py -3.12'),('run_py3','py -3'),('run_python','python')]:
            lines += [':'+label,exe+' '+command+' %*','set "RA_EXIT=%ERRORLEVEL%"','goto finish']
    return lines+finish(always_pause,diagnostic)


def install():
    return head('Installing training dependencies. Options: cpu or cu126.')+[
        'if exist ".venv\\Scripts\\python.exe" goto install_deps',
        'if exist ".venv" goto broken_venv',
        'where py.exe >nul 2>nul','if errorlevel 1 goto try_python',
        'py -3.12 '+CHECK_TRAIN+' >nul 2>nul','if not errorlevel 1 goto create_py312',
        'py -3 '+CHECK_TRAIN+' >nul 2>nul','if not errorlevel 1 goto create_py3',
        ':try_python','where python.exe >nul 2>nul','if errorlevel 1 goto missing_python',
        'python '+CHECK_TRAIN+' >nul 2>nul','if errorlevel 1 goto missing_python','goto create_python',
        ':create_py312','py -3.12 -m venv .venv','if errorlevel 1 goto failed','goto install_deps',
        ':create_py3','py -3 -m venv .venv','if errorlevel 1 goto failed','goto install_deps',
        ':create_python','python -m venv .venv','if errorlevel 1 goto failed','goto install_deps',
        ':install_deps',
        '".venv\\Scripts\\python.exe" '+CHECK_TRAIN+' >nul 2>nul','if errorlevel 1 goto broken_venv',
        '".venv\\Scripts\\python.exe" -m pip install --upgrade pip','if errorlevel 1 goto failed',
        'if /I "%~1"=="cu126" goto gpu_wheel',
        'if /I "%~1"=="cpu" goto cpu_wheel',
        '".venv\\Scripts\\python.exe" -c "import torch; assert torch.version.cuda" >nul 2>nul',
        'if not errorlevel 1 goto gpu_wheel',
        ':cpu_wheel',
        'set "WHEEL=cpu"',
        '".venv\\Scripts\\python.exe" -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu',
        'if errorlevel 1 goto failed',
        'goto requirements',
        ':gpu_wheel',
        'set "WHEEL=cu126"',
        '".venv\\Scripts\\python.exe" -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126',
        'if errorlevel 1 goto failed',
        ':requirements',
        '".venv\\Scripts\\python.exe" -m pip install -r requirements.txt',
        'if errorlevel 1 goto failed',
        '".venv\\Scripts\\python.exe" -m pip check',
        'if errorlevel 1 goto failed',
        'if "%WHEEL%"=="cpu" goto node_check',
        '".venv\\Scripts\\python.exe" -c "from redalpha.devices import probe; r=probe(); print(r); assert r[\'available\']"',
        'if errorlevel 1 goto failed',
        ':node_check',
        'where node.exe >nul 2>nul','if errorlevel 1 goto missing_node',
        'node -e "process.exit(Number(process.versions.node.split(\'.\')[0]) >= 20 ? 0 : 1)"','if errorlevel 1 goto missing_node',
        'where npm.cmd >nul 2>nul','if errorlevel 1 goto missing_node',
        'pushd bridge','if errorlevel 1 goto failed',
        'call npm.cmd ci --ignore-scripts --no-audit --no-fund','if errorlevel 1 goto bridge_failed',
        'call npm.cmd run build','if errorlevel 1 goto bridge_failed',
        'popd','echo [OK] Installation complete. Run START_RA2_GUI.cmd.',
        'set "RA_EXIT=0"','goto finish',
        ':bridge_failed','popd','goto failed',
        ':missing_node','echo [WARN] Training dependencies installed. Node.js 20+ and npm are needed for the real-game bridge.',
        'goto failed',
        ':broken_venv','echo [ERROR] The existing .venv is incomplete or incompatible. It has not been deleted.',
        'goto failed',
        ':failed','set "RA_EXIT=1"','goto finish',
    ]+finish(True)


def verify_all():
    return head('Running local test suite.')+[
        'if not exist ".venv\\Scripts\\python.exe" goto no_venv',
        '".venv\\Scripts\\python.exe" -m unittest discover -s tests -v','if errorlevel 1 goto failed',
        'where npm.cmd >nul 2>nul','if errorlevel 1 goto failed',
        'pushd bridge','if errorlevel 1 goto failed',
        'call npm.cmd test','set "RA_EXIT=%ERRORLEVEL%"','popd',
        'if not "%RA_EXIT%"=="0" goto finish',
        'echo [OK] Test suite passed.','goto finish',
        ':no_venv','echo [ERROR] Install the project training dependencies first.','goto failed',
        ':failed','set "RA_EXIT=1"','goto finish',
    ]+finish(True)


def scripts():
    gui=launch('-m redalpha.gui_server','Starting the local GUI. Keep this window open.')
    return {
        'START_RA2_GUI.cmd':gui,
        'start_gui_windows.cmd':gui,
        'start_windows.cmd':gui,
        'verify_gui_windows.cmd':launch('-m redalpha.gui_server --diagnose --no-browser','Checking local GUI connectivity. No training will be started.',always_pause=True,diagnostic=True),
        'start_terminal_windows.cmd':launch('-m redalpha menu','Opening the text-mode console.',require_venv=True),
        'start_evolution_windows.cmd':launch('-m redalpha.evolution wizard','Opening the formal training wizard.',require_venv=True),
        'install_windows.cmd':install(),
        'verify_windows.cmd':verify_all(),
    }


def encode(lines):
    return ('\r\n'.join(lines)+'\r\n').encode('ascii')


def main():
    for name,lines in scripts().items():
        data=encode(lines);(ROOT/name).write_bytes(data)
        print(name,len(data),'ASCII CRLF bytes')


if __name__=='__main__':main()
