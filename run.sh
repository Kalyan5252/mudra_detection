#!/usr/bin/env bash
set -euo pipefail

# run.sh — activate the local .venv and start the FastAPI app with uvicorn
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "$DIR/.venv/bin/activate" ]; then
  echo ".venv not found — creating one and installing requirements..."
  python3 -m venv "$DIR/.venv"
  . "$DIR/.venv/bin/activate"
  python -m pip install --upgrade pip
  python -m pip install -r "$DIR/requirements.txt"
else
  . "$DIR/.venv/bin/activate"
fi

# Start uvicorn using the module path main:app
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
