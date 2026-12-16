#!/usr/bin/env bash
# Run the test suite, then every experiment in order. Target: < 5 minutes total.
set -euo pipefail
cd "$(dirname "$0")"

if [ -x .venv/bin/python ]; then PY=.venv/bin/python
elif [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe   # Windows venv
else PY=python; fi

start=$(date +%s)
echo "=== tests ==="
"$PY" -m pytest -q tests

for exp in experiments/0*.py; do
  echo
  echo "=== $exp ==="
  "$PY" "$exp"
done
echo
echo "=== all done in $(( $(date +%s) - start ))s ==="
