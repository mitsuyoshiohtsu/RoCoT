#!/usr/bin/env bash
set -euo pipefail

# -----------------------------
# Configuration
# -----------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"

if command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
else
  SUDO=""
fi

echo "[INFO] Using Python: $($PYTHON_BIN --version)"

# -----------------------------
# Python dependencies
# -----------------------------
echo "[INFO] Upgrading pip..."
"$PYTHON_BIN" -m pip install --upgrade pip

echo "[INFO] Installing Python requirements..."
"$PYTHON_BIN" -m pip install -r requirements.txt

echo "[INFO] Setup completed successfully."
