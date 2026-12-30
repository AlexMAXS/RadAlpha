#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
if ! command -v node >/dev/null; then
    printf '%s\n' '教学模式已经安装。真实红警2需要 Node.js 20+ 并在 bridge 中 npm ci / npm run build。'
    exit 1
fi
(
    cd bridge
    npm ci --ignore-scripts --no-audit --no-fund
    npm run build
)
printf '%s\n' '安装完成：./start_linux.sh'
