#!/bin/bash
# TerraWatch — Environment Setup

echo "🌍 Setting up TerraWatch environment..."

# Load conda into bash
source "$(conda info --base)/etc/profile.d/conda.sh"

# Create conda environment
conda create -n terrawatch python=3.10 -y

# Activate environment
conda activate terrawatch

# Python dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.or    g/whl/cu118
pip install earthengine-api geemap
pip install rasterio gdal numpy opencv-python
pip install fastapi uvicorn python-multipart
pip install matplotlib tqdm jupyter ipykernel
pip install scikit-learn scikit-image

# Register kernel for Jupyter
python -m ipykernel install --user --name terrawatch --display-name "Python 3 (terrawatch)"

echo ""
echo "✅ Python environment ready"
echo ""

# GEE Authentication (first time only)
echo "🔐 Authenticating with Google Earth Engine..."
echo "   This will open a browser. Sign in with your Google account."
earthengine authenticate

echo ""
echo "✅ Setup complete! Next steps:"
echo "   1. cd terrawatch/notebooks"
echo "   2. jupyter notebook phase1_data_pipeline.ipynb"
echo "   3. Replace YOUR_GEE_PROJECT_ID with your actual project ID"
echo "   4. Run all cells top to bottom"
