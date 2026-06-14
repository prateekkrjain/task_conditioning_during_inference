#!/usr/bin/env bash
# Create the single environment used for inference, analysis, and MLflow.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/.venv}"
PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python was not found. Install Python 3.10 or newer." >&2
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  "$PYTHON" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .

echo
echo "Environment ready: $VENV_DIR"
echo "Activate it with: source \"$VENV_DIR/bin/activate\""
echo "Run tests with:   python -m unittest discover -s tests -v"
echo "Prepare data:      task-prepare --help"
echo "Generate/evaluate: task-generate --help"
echo "Credential setup:  cp credentials/hf_token.example credentials/hf_token"
