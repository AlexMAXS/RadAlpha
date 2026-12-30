#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
.venv/bin/python -m unittest discover -s tests -v
(
    cd bridge
    npm test
)
