#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DEBIAN_FRONTEND=noninteractive

if ! python3 -c "import ensurepip" 2>/dev/null; then
  echo "Installing with apt: python3-venv"
  sudo apt-get update -y -q
  sudo apt-get install -y -q python3-venv
fi

if [ ! -x .venv/bin/pip ]; then
  rm -rf .venv
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt
python check_env.py || true
echo
echo "Setup done. Activate with:  source .venv/bin/activate"
