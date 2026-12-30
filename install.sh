#!/bin/sh
# NeuralWRF installer for macOS and Linux
cd "$(dirname "$0")" || exit 1
for v in python3.13 python3.12 python3.11 python3.14 python3.10 python3; do
  if command -v "$v" >/dev/null 2>&1 && "$v" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,14))' 2>/dev/null; then
    exec "$v" installer/install.py "$@"
  fi
done
echo "NeuralWRF needs Python 3.13. Install it from https://www.python.org/downloads/ and run this file again."
exit 1
