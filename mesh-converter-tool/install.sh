#!/bin/bash
# Quick installation script for mesh-converter

set -e

echo "Installing mesh-converter CLI tool..."
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Install in editable mode
echo ""
echo "Installing dependencies and mesh-converter..."
pip install -e .

echo ""
echo "✓ Installation complete!"
echo ""
echo "You can now use the command:"
echo "  convert2mesh <input.geojson> -o <output.geojson>"
echo ""
echo "For help, run:"
echo "  convert2mesh --help"
