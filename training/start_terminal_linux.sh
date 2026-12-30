#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' '请先安装训练依赖：bash install_linux.sh，或进入 GUI 系统设置。'
    exit 1
fi
exec .venv/bin/python -m redalpha menu
