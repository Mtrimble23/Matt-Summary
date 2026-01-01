#!/bin/bash
# Download AMI Meeting Corpus
# Official site: https://groups.inf.ed.ac.uk/ami/download/
# OpenSLR mirror: https://www.openslr.org/16/

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RAW_DIR="$PROJECT_ROOT/data/raw/ami"

echo "=================================================================================="
echo "AMI Meeting Corpus - Download Script"
echo "=================================================================================="
echo ""
echo "Official sources:"
echo "  - AMI Project: https://groups.inf.ed.ac.uk/ami/download/"
echo "  - OpenSLR: https://www.openslr.org/16/"
echo "  - Hugging Face: https://huggingface.co/datasets/edinburghcstr/ami"
echo ""
echo "Target directory: $RAW_DIR"
echo ""

# Create directory if needed
mkdir -p "$RAW_DIR"

# Check if data already exists
if [ -d "$RAW_DIR/annotations" ] || [ -d "$RAW_DIR/transcripts" ]; then
    echo "⚠️  AMI data appears to already exist in $RAW_DIR"
    echo ""
    read -p "Re-download? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Skipping download."
        exit 0
    fi
fi

echo "=================================================================================="
echo "DOWNLOAD OPTIONS"
echo "=================================================================================="
echo ""
echo "1) Automated download from OpenSLR (transcripts only, ~50MB)"
echo "2) Manual download from official AMI site (full corpus, requires registration)"
echo "3) Use Hugging Face datasets (Python API, requires pip install datasets)"
echo ""
read -p "Select option (1-3): " -n 1 -r
echo

case $REPLY in
    1)
        echo ""
        echo "Downloading AMI transcripts from OpenSLR..."
        cd "$RAW_DIR"
        
        # Download manual transcripts
        if ! command -v wget &> /dev/null; then
            echo "Error: wget is required but not installed."
            echo "Install with: brew install wget"
            exit 1
        fi
        
        echo "Downloading manual transcripts..."
        wget -c https://www.openslr.org/resources/16/ami_public_manual_1.6.2.zip
        
        echo "Extracting..."
        unzip -q ami_public_manual_1.6.2.zip
        
        echo "✓ Download complete!"
        echo ""
        echo "Next steps:"
        echo "  python -m src.data.prepare --dataset ami"
        ;;
    2)
        echo ""
        echo "Manual Download Instructions:"
        echo "=================================================================================="
        echo "1. Visit: https://groups.inf.ed.ac.uk/ami/download/"
        echo "2. Register for access (free, academic/research use)"
        echo "3. Download the following:"
        echo "   - AMI Corpus Annotations"
        echo "   - Manual Transcripts (words.xml files)"
        echo "   - Abstractive Summaries"
        echo "   - Extractive Summaries"
        echo "4. Extract all files to: $RAW_DIR"
        echo "5. Expected structure:"
        echo "   $RAW_DIR/"
        echo "     ├── annotations/"
        echo "     ├── transcripts/"
        echo "     └── summaries/"
        echo ""
        echo "Opening AMI download page in browser..."
        open "https://groups.inf.ed.ac.uk/ami/download/" 2>/dev/null || \
        xdg-open "https://groups.inf.ed.ac.uk/ami/download/" 2>/dev/null || \
        echo "Please visit: https://groups.inf.ed.ac.uk/ami/download/"
        ;;
    3)
        echo ""
        echo "Hugging Face Datasets Instructions:"
        echo "=================================================================================="
        echo "Install the datasets library:"
        echo "  pip install datasets"
        echo ""
        echo "Use in Python:"
        echo "  from datasets import load_dataset"
        echo "  ami = load_dataset('edinburghcstr/ami', 'headset-single')"
        echo ""
        echo "Note: This provides audio + transcripts but may need additional processing"
        echo "for our pipeline format. The adapter will handle HF format."
        echo ""
        echo "Opening Hugging Face dataset page..."
        open "https://huggingface.co/datasets/edinburghcstr/ami" 2>/dev/null || \
        xdg-open "https://huggingface.co/datasets/edinburghcstr/ami" 2>/dev/null || \
        echo "Please visit: https://huggingface.co/datasets/edinburghcstr/ami"
        ;;
    *)
        echo "Invalid option. Exiting."
        exit 1
        ;;
esac

echo ""
echo "=================================================================================="
echo "After downloading, run:"
echo "  python -m src.data.prepare --dataset ami"
echo "=================================================================================="
