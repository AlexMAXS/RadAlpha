#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash start_linux.sh --diagnose --no-browser
printf '%s\n' '本机自检通过。详细结果：gui_data/startup_check.json；日志：gui_data/startup.log'
