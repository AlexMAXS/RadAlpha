#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' '请先运行 bash install_linux.sh'
    exit 1
fi
if [[ "$#" == 0 ]]; then
    exec .venv/bin/python -m redalpha.evolution wizard
fi
exec .venv/bin/python -m redalpha.evolution "$@"
