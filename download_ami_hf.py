"""
Quick script to download and prepare AMI dataset using Hugging Face datasets.
This is easier than manual download for getting started.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from datasets import load_dataset
import json
from tqdm import tqdm
import logging

from data.training_format import TrainingMeeting, TrainingUtterance, write_jsonl
from data.labeling import label_with_both

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_and_prepare_ami():
    """Download AMI from HuggingFace and prepare for training"""
    
    output_dir = Path('data/processed/ami')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Downloading AMI dataset from Hugging Face...")
    logger.info("This may take a few minutes on first run...")
    
    # Load AMI dataset - use 'ihm' (individual headset mic) config
    # This has better quality transcripts than 'sdm' (single distant mic)
    dataset = load_dataset('edinburghcstr/ami', 'ihm', trust_remote_code=True)
    
    # AMI HF dataset has 'train', 'validation', 'test' splits
    logger.info(f"Downloaded: {len(dataset['train'])} train, {len(dataset['validation'])} dev, {len(dataset['test'])} test")
    
    # Convert each split
    for split_name, hf_split in [('train', 'train'), ('dev', 'validation'), ('test', 'test')]:
        logger.info(f"\nProcessing {split_name} split...")
        
        meetings = []
        
        for example in tqdm(dataset[hf_split], desc=f"Converting {split_name}"):
            # AMI HF format has 'meeting_id', 'words' (with times), 'text' (full transcript)
            meeting_id = example['meeting_id']
            
            # Build utterances from word-level annotations
            # Group words into utterances by speaker
            words = example.get('words', [])
            
            utterances = []
            if words:
                current_speaker = None
                current_words = []
                current_start = None
                utt_counter = 0
                
                for word_info in words:
                    speaker = word_info.get('speaker', 'Unknown')
                    word_text = word_info.get('word', '')
                    start_time = word_info.get('start_time', 0.0)
                    end_time = word_info.get('end_time', 0.0)
                    
                    # Start new utterance if speaker changes or long pause
                    if current_speaker != speaker or (current_start and start_time - current_start > 3.0):
                        if current_words:
                            utterances.append(TrainingUtterance(
                                utt_id=f"{meeting_id}_{utt_counter:04d}",
                                speaker=current_speaker,
                                text=' '.join(current_words),
                                start=current_start,
                                end=end_time
                            ))
                            utt_counter += 1
                            current_words = []
                    
                    if not current_words:
                        current_start = start_time
                        current_speaker = speaker
                    
                    current_words.append(word_text)
                
                # Add final utterance
                if current_words:
                    utterances.append(TrainingUtterance(
                        utt_id=f"{meeting_id}_{utt_counter:04d}",
                        speaker=current_speaker,
                        text=' '.join(current_words),
                        start=current_start,
                        end=end_time
                    ))
            
            # If no word-level data, use full text as one utterance
            if not utterances:
                full_text = example.get('text', '')
                if full_text:
                    utterances.append(TrainingUtterance(
                        utt_id=f"{meeting_id}_0000",
                        speaker='Unknown',
                        text=full_text,
                        start=0.0,
                        end=0.0
                    ))
            
            # Get summary if available
            summary = example.get('summary', None)
            summary_sentences = []
            if summary:
                # Split into sentences
                import re
                summary_sentences = re.split(r'[.!?]+', summary)
                summary_sentences = [s.strip() for s in summary_sentences if s.strip()]
            
            # Create meeting
            metadata = {
                'num_speakers': len(set(u.speaker for u in utterances)),
                'num_utterances': len(utterances)
            }
            
            meeting = TrainingMeeting(
                dataset='ami',
                meeting_id=meeting_id,
                utterances=utterances,
                metadata=metadata,
                reference_summary=summary,
                reference_summary_sentences=summary_sentences
            )
            
            meetings.append(meeting)
        
        logger.info(f"Converted {len(meetings)} meetings for {split_name}")
        
        # Apply labels
        logger.info(f"Applying salience and action labels to {split_name}...")
        meetings = label_with_both(meetings)
        
        # Save
        output_file = output_dir / f'{split_name}.jsonl'
        write_jsonl(meetings, str(output_file))
        logger.info(f"✓ Saved {split_name} to {output_file}")
    
    logger.info("\n" + "="*80)
    logger.info("✓ AMI dataset ready for training!")
    logger.info("="*80)
    logger.info("\nNext steps:")
    logger.info("  python train_gnn.py --dataset ami --epochs 50")


if __name__ == '__main__':
    download_and_prepare_ami()
