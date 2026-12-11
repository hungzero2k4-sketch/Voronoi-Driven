#!/usr/bin/env bash
# One-time setup: Python virtual environment + packages (+ frontend build if needed).
# Works on Linux/macOS and on Windows 10/11 in Git Bash.
#   ./setup.sh                 install / update
#   ./setup.sh --rebuild-web   also rebuild the frontend (needs Node.js 18+)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) WINDOWS=1; VENV_PY="backend/.venv/Scripts/python.exe" ;;
  *)                    WINDOWS=0; VENV_PY="backend/.venv/bin/python" ;;
esac

# --- 1. Python 3.10 – 3.13 (torch 2.6 and scikit-learn 1.7.2 wheels) ---------
version_ok() { "$@" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' >/dev/null 2>&1; }
PY=()
if [ "$WINDOWS" = 1 ] && command -v py >/dev/null 2>&1; then
  for v in 3.12 3.11 3.10 3.13; do
    if version_ok py -"$v"; then PY=(py -"$v"); break; fi
  done
fi
if [ ${#PY[@]} -eq 0 ]; then
  for c in python3.12 python3.11 python3.10 python3.13 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && version_ok "$c"; then PY=("$c"); break; fi
  done
fi
if [ ${#PY[@]} -eq 0 ]; then
  echo "[ERROR] Python 3.10-3.13 not found. Install Python 3.12 from https://www.python.org/downloads/" >&2
  echo "        (Windows: tick 'Add python.exe to PATH' during installation)" >&2
  exit 1
fi
echo "[1/3] Python: $("${PY[@]}" --version 2>&1)"

# --- 2. Virtual environment + packages ---------------------------------------
if [ ! -x "$VENV_PY" ]; then
  # A .venv copied from another OS is unusable here: recreate it in place.
  "${PY[@]}" -m venv --clear backend/.venv
fi
echo "[2/3] Installing Python packages (torch CPU, scikit-learn 1.7.2, FastAPI, ...)"
"$VENV_PY" -m pip install --upgrade pip >/dev/null
"$VENV_PY" -m pip install -r backend/requirements.txt
"$VENV_PY" -c "import torch, sklearn, fastapi, uvicorn, scipy, pandas, matplotlib, joblib; assert sklearn.__version__ == '1.7.2', sklearn.__version__; print('      torch', torch.__version__, '| scikit-learn', sklearn.__version__)"

# --- 3. Frontend (prebuilt in frontend/dist; Node.js only needed to rebuild) --
if [ ! -f frontend/dist/index.html ] || [ "${1:-}" = "--rebuild-web" ]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "[ERROR] frontend/dist is missing and Node.js (npm) is not installed: https://nodejs.org" >&2
    exit 1
  fi
  echo "[3/3] Building the frontend"
  (cd frontend && npm install && npm run build)
else
  echo "[3/3] Frontend: using prebuilt frontend/dist"
fi
echo "Setup complete. Start the app with ./run.sh"
