#!/bin/sh
# Build the project's Python environment, self-contained: a uv-managed CPython in .python/ (it brings its own
# headers, which Triton needs to compile its launcher stub) and a venv with exactly the packages of
# requirements.lock. Needs only `uv` on the PATH; nothing from the system Python.
#   ./setup_env.sh [venv-dir]      (default .venv)
set -eu
cd "$(dirname "$0")"
venv="${1:-.venv}"
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
uv python install 3.14.8
uv venv --python 3.14.8 --managed-python "$venv"
uv pip install --python "$venv/bin/python" --index-strategy unsafe-best-match -r requirements.lock
