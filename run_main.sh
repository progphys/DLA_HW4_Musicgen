#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="${HOME}/.deno/bin:${PATH}"
export YTDLP_BIN="${PROJECT_ROOT}/.tools/yt-dlp"
exec "${PROJECT_ROOT}/.venv/bin/python" "${PROJECT_ROOT}/main.py" "$@"
