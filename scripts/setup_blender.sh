#!/usr/bin/env bash
# Installs Blender 5.3.1 as a Python module (official Blender Foundation build on PyPI).
# download.blender.org is not reachable from the build container; PyPI is.
set -euo pipefail
VENV="${1:-/home/user/bvenv}"
python3.13 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q bpy==5.3.1 numpy pillow scipy matplotlib
"$VENV/bin/python" -c "import bpy; print('Blender', bpy.app.version_string, bpy.app.build_hash.decode())"
