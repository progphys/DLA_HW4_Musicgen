#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${PROJECT_ROOT}/.env"
ENV_EXAMPLE_FILE="${PROJECT_ROOT}/.env.example"
VENV_DIR="${PROJECT_ROOT}/.venv"
TOOLS_DIR="${PROJECT_ROOT}/.tools"
YTDLP_BIN="${TOOLS_DIR}/yt-dlp"

if [[ ! -f "${ENV_FILE}" ]]; then
  if [[ -f "${ENV_EXAMPLE_FILE}" ]]; then
    cp "${ENV_EXAMPLE_FILE}" "${ENV_FILE}"
    echo "Создан .env из .env.example"
  else
    echo "Не найден .env.example"
    exit 1
  fi
fi

set -a
source "${ENV_FILE}"
set +a

: "${PYENV_PYTHON_VERSION:=3.10.19}"
: "${AUDIOCRAFT_REPO_URL:=https://github.com/facebookresearch/audiocraft.git}"
: "${AUDIOCRAFT_DIR:=${PROJECT_ROOT}/audiocraft}"
: "${HW4_AUDIOCRAFT_DATASET_ROOT:=${PROJECT_ROOT}/data/audiocraft_dataset}"
: "${HW4_DORA_DIR:=${PROJECT_ROOT}/outputs/dora}"

mkdir -p \
  "${PROJECT_ROOT}/data" \
  "${PROJECT_ROOT}/data/wav" \
  "${PROJECT_ROOT}/data/metadata" \
  "${PROJECT_ROOT}/outputs" \
  "${PROJECT_ROOT}/outputs/test_generations" \
  "${PROJECT_ROOT}/prompts" \
  "${PROJECT_ROOT}/patches" \
  "${HW4_AUDIOCRAFT_DATASET_ROOT}" \
  "${HW4_DORA_DIR}" \
  "${TOOLS_DIR}"

if ! command -v pyenv >/dev/null 2>&1; then
  echo "Не найден pyenv"
  exit 1
fi

pyenv install -s "${PYENV_PYTHON_VERSION}"
pyenv local "${PYENV_PYTHON_VERSION}"

if [[ ! -d "${VENV_DIR}" ]]; then
  python -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel

if [[ ! -d "${AUDIOCRAFT_DIR}/.git" ]]; then
  git clone "${AUDIOCRAFT_REPO_URL}" "${AUDIOCRAFT_DIR}"
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y ffmpeg
  else
    echo "ffmpeg не найден, установи его вручную"
    exit 1
  fi
fi

if [[ ! -x "${HOME}/.deno/bin/deno" ]]; then
  curl -fsSL https://deno.land/install.sh | sh
fi

if [[ ! -x "${YTDLP_BIN}" ]]; then
  curl -L \
    "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux" \
    -o "${YTDLP_BIN}"
  chmod +x "${YTDLP_BIN}"
fi

if [[ ! -f "${PROJECT_ROOT}/patches/audiocraft_hw4.patch" ]]; then
  echo "Не найден patch: ${PROJECT_ROOT}/patches/audiocraft_hw4.patch"
  exit 1
fi

pushd "${AUDIOCRAFT_DIR}" >/dev/null
if ! grep -q "general_mood: tp.Optional\[str\] = None" "audiocraft/data/music_dataset.py"; then
  patch -p1 < "${PROJECT_ROOT}/patches/audiocraft_hw4.patch"
else
  echo "Патч уже применён"
fi
popd >/dev/null

export PATH="${HOME}/.deno/bin:${PATH}"

"${VENV_DIR}/bin/pip" install --prefer-binary -r "${PROJECT_ROOT}/requirements.txt"
"${VENV_DIR}/bin/pip" install -e "${AUDIOCRAFT_DIR}" --no-deps

cat > "${PROJECT_ROOT}/run_main.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
export PATH="\${HOME}/.deno/bin:\${PATH}"
export YTDLP_BIN="\${PROJECT_ROOT}/.tools/yt-dlp"
exec "\${PROJECT_ROOT}/.venv/bin/python" "\${PROJECT_ROOT}/main.py" "\$@"
EOF

chmod +x "${PROJECT_ROOT}/run_main.sh"

echo
echo "Готово"
echo "Дальше запускай так:"
echo "  ./run_main.sh download --limit 1"
echo "  ./run_main.sh enrich --limit 10"
echo "  ./run_main.sh build"
echo "  ./run_main.sh train"