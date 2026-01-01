#!/bin/bash
# Download QMSum dataset
# Official repository: https://github.com/Yale-LILY/QMSum

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RAW_DIR="$PROJECT_ROOT/data/raw/qmsum"

echo "=================================================================================="
echo "QMSum Dataset - Download Script"
echo "=================================================================================="
echo ""
echo "Official repository: https://github.com/Yale-LILY/QMSum"
echo "License: MIT"
echo "Target directory: $RAW_DIR"
echo ""

# Create directory if needed
mkdir -p "$RAW_DIR"

# Check if data already exists
if [ -d "$RAW_DIR/QMSum" ] || [ -f "$RAW_DIR/train.jsonl" ]; then
    echo "⚠️  QMSum data appears to already exist in $RAW_DIR"
    echo ""
    read -p "Re-download? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Skipping download."
        exit 0
    fi
fi

echo "Downloading QMSum from GitHub..."

cd "$RAW_DIR"

# Clone repository
if ! command -v git &> /dev/null; then
    echo "Error: git is required but not installed."
    exit 1
fi

git clone https://github.com/Yale-LILY/QMSum.git

echo ""
echo "✓ Download complete!"
echo ""
echo "Dataset contents:"
ls -lh "$RAW_DIR/QMSum/data/"

echo ""
echo "=================================================================================="
echo "Next steps:"
echo "  python -m src.data.prepare --dataset qmsum"
echo "=================================================================================="
