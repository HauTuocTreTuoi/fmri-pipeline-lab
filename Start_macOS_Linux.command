#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUTF8=1
export UV_UNMANAGED_INSTALL="$PWD/.runtime/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python"
export UV_CACHE_DIR="$PWD/.runtime/cache"
UV="$UV_UNMANAGED_INSTALL/uv"
PY="$PWD/.runtime/venv/bin/python"
if [ ! -x "$PY" ] || ! cmp -s requirements.txt .runtime/ready; then
  mkdir -p "$UV_UNMANAGED_INSTALL"
  if [ ! -x "$UV" ]; then
    curl -fsSL https://astral.sh/uv/install.sh -o .runtime/uv-install.sh
    sh .runtime/uv-install.sh
  fi
  if [ ! -x "$PY" ]; then "$UV" venv --python 3.12 .runtime/venv; fi
  "$UV" pip install --python "$PY" -r requirements.txt
  cp requirements.txt .runtime/ready
fi
if [ "$(uname -s)" = "Darwin" ]; then
  # Reuse the OpenMP runtime bundled with the macOS scikit-learn wheel.
  OMP_LIB=$(find "$PWD/.runtime/venv/lib" -name 'libomp*.dylib' -print -quit)
  if [ -n "$OMP_LIB" ]; then
    mkdir -p "$PWD/.runtime/openmp"
    ln -sf "$OMP_LIB" "$PWD/.runtime/openmp/libomp.dylib"
    export DYLD_LIBRARY_PATH="$PWD/.runtime/openmp${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
  fi
  if ! "$PY" -s -c 'import xgboost'; then
    echo "Check the error above. If libomp.dylib is missing, install libomp with Homebrew and relaunch." >&2
    exit 1
  fi
fi
exec "$PY" -s app.py
