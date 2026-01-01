"""
Data preparation module.
Orchestrates dataset conversion and labeling.
"""

import sys
import logging
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.adapters import convert_ami, convert_icsi, convert_qmsum, convert_stac
from src.data.training_format import read_jsonl, write_jsonl
from src.data.labeling import label_with_both

logger = logging.getLogger(__name__)


def prepare_dataset(
    dataset: str,
    raw_dir: str,
    processed_dir: str,
    apply_labels: bool = True
):
    """
    Prepare a dataset: convert to unified format and optionally apply labels.
    
    Args:
        dataset: Dataset name ('ami', 'icsi', 'qmsum', 'stac')
        raw_dir: Path to raw dataset directory
        processed_dir: Path to output processed directory
        apply_labels: Whether to apply salience/action labels
    """
    logger.info(f"Preparing {dataset} dataset...")
    logger.info(f"  Raw: {raw_dir}")
    logger.info(f"  Processed: {processed_dir}")
    
    # Convert dataset
    if dataset == 'ami':
        convert_ami(raw_dir, processed_dir)
    elif dataset == 'icsi':
        convert_icsi(raw_dir, processed_dir)
    elif dataset == 'qmsum':
        convert_qmsum(raw_dir, processed_dir)
    elif dataset == 'stac':
        convert_stac(raw_dir, processed_dir)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    # Apply labels if requested
    if apply_labels:
        logger.info("Applying salience and action labels...")
        
        processed_path = Path(processed_dir)
        
        # Process each split
        for split_file in processed_path.glob('*.jsonl'):
            logger.info(f"Labeling {split_file.name}...")
            
            # Read meetings
            meetings = read_jsonl(str(split_file))
            
            # Apply labels
            meetings = label_with_both(meetings)
            
            # Write back
            write_jsonl(meetings, str(split_file))
            
            logger.info(f"✓ Labeled {split_file.name}")
    
    logger.info(f"✓ {dataset} preparation complete")


def main():
    """CLI entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Prepare training datasets for Meeting Summary + Tasks system'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['ami', 'icsi', 'qmsum', 'stac', 'all'],
        help='Dataset to prepare'
    )
    parser.add_argument(
        '--raw-dir',
        type=str,
        default=None,
        help='Raw dataset directory (default: data/raw/<dataset>)'
    )
    parser.add_argument(
        '--processed-dir',
        type=str,
        default=None,
        help='Processed output directory (default: data/processed/<dataset>)'
    )
    parser.add_argument(
        '--no-labels',
        action='store_true',
        help='Skip label generation (only convert format)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose logging'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Determine project root
    project_root = Path(__file__).parent.parent.parent
    
    # Prepare dataset(s)
    datasets = ['ami', 'icsi', 'qmsum', 'stac'] if args.dataset == 'all' else [args.dataset]
    
    for dataset in datasets:
        raw_dir = args.raw_dir or str(project_root / 'data' / 'raw' / dataset)
        processed_dir = args.processed_dir or str(project_root / 'data' / 'processed' / dataset)
        
        try:
            prepare_dataset(
                dataset=dataset,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                apply_labels=not args.no_labels
            )
        except Exception as e:
            logger.error(f"Error preparing {dataset}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()


if __name__ == '__main__':
    main()
