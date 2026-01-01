#!/bin/bash
# Validate ICSI Meeting Corpus
# ⚠️  GATED DATASET - Requires LDC membership
# Transcripts: https://catalog.ldc.upenn.edu/LDC2004T04
# Speech: https://catalog.ldc.upenn.edu/LDC2004S02

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RAW_DIR="$PROJECT_ROOT/data/raw/icsi"

echo "=================================================================================="
echo "ICSI Meeting Corpus - Validation Script"
echo "=================================================================================="
echo ""
echo "⚠️  ICSI is a GATED dataset requiring LDC membership"
echo ""
echo "LDC Catalog:"
echo "  - Transcripts: https://catalog.ldc.upenn.edu/LDC2004T04"
echo "  - Speech: https://catalog.ldc.upenn.edu/LDC2004S02"
echo ""
echo "=================================================================================="
echo "ACQUISITION INSTRUCTIONS"
echo "=================================================================================="
echo ""
echo "1. Obtain LDC Access:"
echo "   - Visit: https://www.ldc.upenn.edu/"
echo "   - Sign up for membership (academic institutions often have group licenses)"
echo "   - Or purchase individual access to ICSI datasets"
echo ""
echo "2. Download from LDC:"
echo "   - Log in to LDC catalog"
echo "   - Download LDC2004T04 (ICSI Meeting Transcripts)"
echo "   - Optionally download LDC2004S02 (ICSI Meeting Speech)"
echo ""
echo "3. Place files in: $RAW_DIR"
echo "   Expected structure:"
echo "     $RAW_DIR/"
echo "       ├── transcripts/"
echo "       │   ├── Bmr001.mrt"
echo "       │   ├── Bmr002.mrt"
echo "       │   └── ..."
echo "       └── metadata/"
echo ""
echo "4. Run this script again to validate"
echo ""
echo "=================================================================================="

# Create directory if needed
mkdir -p "$RAW_DIR"

# Check for required files
echo ""
echo "Checking for ICSI data in $RAW_DIR..."
echo ""

if [ ! -d "$RAW_DIR/transcripts" ] && [ ! -f "$RAW_DIR/LDC2004T04.tgz" ]; then
    echo "❌ ICSI data not found"
    echo ""
    echo "Please download ICSI transcripts from LDC and place them in:"
    echo "  $RAW_DIR"
    echo ""
    echo "Alternative: Skip ICSI and train on AMI + QMSum only"
    exit 1
fi

if [ -f "$RAW_DIR/LDC2004T04.tgz" ]; then
    echo "Found ICSI tarball: LDC2004T04.tgz"
    read -p "Extract now? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        cd "$RAW_DIR"
        tar -xzf LDC2004T04.tgz
        echo "✓ Extracted"
    fi
fi

if [ -d "$RAW_DIR/transcripts" ]; then
    NUM_FILES=$(find "$RAW_DIR/transcripts" -name "*.mrt" | wc -l | tr -d ' ')
    echo "✓ Found ICSI transcripts: $NUM_FILES .mrt files"
    echo ""
    echo "=================================================================================="
    echo "Next steps:"
    echo "  python -m src.data.prepare --dataset icsi"
    echo "=================================================================================="
else
    echo "⚠️  Transcripts directory not found"
    echo "After downloading from LDC, extract to: $RAW_DIR/transcripts/"
fi
