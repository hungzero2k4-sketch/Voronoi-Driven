#!/usr/bin/env bash
# Start the Voronoi buckling viewer (Linux/macOS, or Windows 10/11 in Git Bash).
#   ./run.sh                       http://127.0.0.1:8765
#   PORT=9000 ./run.sh             other port
#   HOST=0.0.0.0 ./run.sh          reachable from other machines on the network
# The first run installs everything via setup.sh.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) VENV_PY="backend/.venv/Scripts/python.exe" ;;
  *)                    VENV_PY="backend/.venv/bin/python" ;;
esac

if [ ! -x "$VENV_PY" ] || [ ! -f frontend/dist/index.html ]; then
  echo "Environment not found - running setup.sh first"
  ./setup.sh
fi

URL="http://$([ "$HOST" = "0.0.0.0" ] && echo 127.0.0.1 || echo "$HOST"):$PORT"
echo "Starting server: $URL  (Ctrl+C to stop; models take ~10-30 s to load)"
cd backend
exec "../$VENV_PY" -m uvicorn app:app --host "$HOST" --port "$PORT"
