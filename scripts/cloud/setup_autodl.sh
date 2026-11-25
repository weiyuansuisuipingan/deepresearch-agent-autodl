#!/usr/bin/env bash
set -euo pipefail
# Run from repository root inside a fresh Python 3.11 virtual environment.
# Override only if your NVIDIA driver supports the selected PyTorch CUDA build.
python -m pip install --upgrade 'pip==25.3'
python -m pip install 'torch==2.9.1' --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip check
python -m cloud_research check
