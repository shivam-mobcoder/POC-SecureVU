#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Creating virtual environment"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Installing dependencies"
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

echo "==> Creating data directories"
mkdir -p data/recordings data/clips data/db

echo "==> Downloading ONNX models"
python scripts/download_models.py

if [[ ! -f config/cameras.yaml ]]; then
  echo "==> Creating config/cameras.yaml from example"
  cp config/cameras.example.yaml config/cameras.yaml
fi

echo ""
echo "Setup complete. Activate with: source .venv/bin/activate"
echo "Run with: python -m securevu.main"
