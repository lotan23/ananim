#!/usr/bin/env bash
# ============================================================================
# Cloud Okta Estimation Pipeline — Full Installation Script
# ============================================================================
# Creates a virtual environment, installs all Python dependencies, and
# pre-downloads the SAM 2.1 + GroundingDINO model weights so that the
# first pipeline run does not stall on network I/O.
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# Requirements:
#   - Python 3.10+ (tested with 3.12)
#   - ~4 GB disk space for model weights
#   - Internet connection (first run only)
# ============================================================================
set -euo pipefail

VENV_DIR=".venv"
PYTHON="${PYTHON:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"

echo "=============================================="
echo " Cloud Okta Estimation Pipeline — Installer"
echo "=============================================="

# ------------------------------------------------------------------
# 1. Check Python version
# ------------------------------------------------------------------
echo ""
echo "[1/5] Checking Python..."
if ! command -v "$PYTHON" &>/dev/null; then
    echo "ERROR: $PYTHON not found. Install Python 3.10+ and retry."
    exit 1
fi

PY_VERSION=$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MAJOR=$("$PYTHON" -c 'import sys; print(sys.version_info.major)')
PY_MINOR=$("$PYTHON" -c 'import sys; print(sys.version_info.minor)')

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    echo "ERROR: Python 3.10+ required (found $PY_VERSION)."
    exit 1
fi
echo "  Found Python $PY_VERSION ✓"

# ------------------------------------------------------------------
# 2. Check system-level GDAL (optional — rasterio wheels often bundle it)
# ------------------------------------------------------------------
echo ""
echo "[2/5] Checking system dependencies..."
if command -v gdalinfo &>/dev/null; then
    GDAL_VER=$(gdalinfo --version 2>/dev/null | head -1)
    echo "  GDAL found: $GDAL_VER ✓"
else
    echo "  GDAL not found on PATH. Install it if rasterio fails:"
    echo "    macOS:   brew install gdal"
    echo "    Ubuntu:  sudo apt-get install -y gdal-bin libgdal-dev"
    echo "    Conda:   conda install -c conda-forge gdal"
    echo "  (Proceeding — pip rasterio wheels usually include GDAL.)"
fi

# ------------------------------------------------------------------
# 3. Create virtual environment
# ------------------------------------------------------------------
echo ""
echo "[3/5] Setting up virtual environment..."
if [ -d "$VENV_DIR" ]; then
    echo "  Virtual environment already exists at $VENV_DIR — reusing."
else
    "$PYTHON" -m venv "$VENV_DIR"
    echo "  Created virtual environment at $VENV_DIR ✓"
fi

# Activate
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
echo "  Activated $VENV_DIR ($(python --version))"

# ------------------------------------------------------------------
# 4. Install Python packages
# ------------------------------------------------------------------
echo ""
echo "[4/5] Installing Python dependencies..."
pip install --upgrade pip setuptools wheel -q
pip install -r requirements.txt
echo "  All packages installed ✓"

echo ""
echo "  Installed versions:"
python -c "
import importlib, sys
pkgs = [
    ('torch',              'torch'),
    ('torchgeo',           'torchgeo'),
    ('segment-geospatial', 'samgeo'),
    ('sam2',               'sam2'),
    ('groundingdino-py',   'groundingdino'),
    ('transformers',       'transformers'),
    ('rasterio',           'rasterio'),
    ('numpy',              'numpy'),
    ('Pillow',             'PIL'),
]
for name, mod in pkgs:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, '__version__', 'installed')
        print(f'    {name:24s} {ver}')
    except ImportError:
        print(f'    {name:24s} NOT FOUND', file=sys.stderr)
"

# ------------------------------------------------------------------
# 5. Pre-download model weights
# ------------------------------------------------------------------
echo ""
echo "[5/5] Pre-downloading model weights (SAM 2.1 + GroundingDINO + BERT)..."
echo "  This may take several minutes on the first run (~2 GB download)."
python -c "
from samgeo.text_sam import LangSAM
print('  Loading SAM 2.1 (sam2-hiera-large) + GroundingDINO SwinB...')
sam = LangSAM(model_type='sam2-hiera-large')
print('  All model weights downloaded and cached ✓')
"

# ------------------------------------------------------------------
# Done
# ------------------------------------------------------------------
echo ""
echo "=============================================="
echo " Installation complete!"
echo "=============================================="
echo ""
echo " To activate the environment in a new shell:"
echo "   source $VENV_DIR/bin/activate"
echo ""
echo " Quick test:"
echo "   python calculate_oktas.py <image.tif>"
echo ""
echo " Full usage:"
echo "   python calculate_oktas.py <image.tif> \\"
echo "       --grid-size 0.01 \\"
echo "       --output-mask cloud_mask.tif \\"
echo "       --output-json results.json"
echo ""
