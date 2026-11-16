#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
videofem_python=python3
if [ -x .venv/bin/python ]; then videofem_python=.venv/bin/python; fi
if ! "$videofem_python" -c 'import numpy, scipy' 2>/dev/null; then
  echo 'Bağımlılıklar eksik. Önce: bash setup.sh'
  exit 1
fi
exec "$videofem_python" app.py "$@"
