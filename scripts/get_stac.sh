#!/bin/bash
# Validate and extract STAC Corpus
# Paper: https://aclanthology.org/L16-1432/
# Distribution: Obtained from authors/project page

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RAW_DIR="$PROJECT_ROOT/data/raw/stac"

echo "=================================================================================="
echo "STAC Corpus - Validation & Extraction Script"
echo "=================================================================================="
echo ""
echo "Paper: https://aclanthology.org/L16-1432/"
echo "Target directory: $RAW_DIR"
echo ""
echo "=================================================================================="
echo "ACQUISITION INSTRUCTIONS"
echo "=================================================================================="
echo ""
echo "STAC is a research distribution. To obtain:"
echo ""
echo "1. Read the paper:"
echo "   Asher et al. (2016) - Discourse structure and dialogue acts in multiparty"
echo "   dialogue: the STAC corpus"
echo "   https://aclanthology.org/L16-1432/"
echo ""
echo "2. Download the linguistic release:"
echo "   - Typically named: stac-linguistic-2018-05-04.zip (or similar)"
echo "   - Check: https://www.irit.fr/STAC/ or contact authors"
echo ""
echo "3. Place the zip file in: $RAW_DIR"
echo ""
echo "4. Run this script to validate and extract"
echo ""
echo "=================================================================================="

# Create directory if needed
mkdir -p "$RAW_DIR"

# Check for STAC zip
echo ""
echo "Checking for STAC data in $RAW_DIR..."
echo ""

STAC_ZIP=$(find "$RAW_DIR" -maxdepth 1 -name "stac-*.zip" | head -n 1)

if [ -z "$STAC_ZIP" ]; then
    echo "❌ STAC zip file not found"
    echo ""
    echo "Expected: stac-linguistic-*.zip in $RAW_DIR"
    echo ""
    echo "Note: STAC is OPTIONAL. If unavailable, the system will use heuristic"
    echo "      EDU segmentation (already implemented)."
    echo ""
    echo "Opening STAC paper in browser..."
    open "https://aclanthology.org/L16-1432/" 2>/dev/null || \
    xdg-open "https://aclanthology.org/L16-1432/" 2>/dev/null || \
    echo "Please visit: https://aclanthology.org/L16-1432/"
    exit 1
fi

echo "✓ Found STAC zip: $(basename "$STAC_ZIP")"
echo ""

# Check if already extracted
if [ -d "$RAW_DIR/STAC" ] || [ -d "$RAW_DIR/stac-linguistic" ]; then
    echo "⚠️  STAC appears to already be extracted"
    read -p "Re-extract? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Skipping extraction."
        exit 0
    fi
fi

# Extract
echo "Extracting STAC corpus..."
cd "$RAW_DIR"
unzip -q "$STAC_ZIP"

echo "✓ Extraction complete"
echo ""

# Validate structure
echo "Validating structure..."
if [ -d "$RAW_DIR/data" ] || [ -d "$RAW_DIR/STAC" ]; then
    echo "✓ STAC data structure found"
    echo ""
    echo "Contents:"
    ls -lh "$RAW_DIR/"
    echo ""
    echo "=================================================================================="
    echo "Next steps:"
    echo "  python -m src.data.prepare --dataset stac"
    echo "=================================================================================="
else
    echo "⚠️  Unexpected directory structure"
    echo "Please verify the extracted contents in: $RAW_DIR"
fi
