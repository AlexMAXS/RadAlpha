#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [[ -x .venv/bin/python ]]; then
    exec .venv/bin/python -m redalpha.gui_server "$@"
fi
exec python3 -m redalpha.gui_server "$@"
