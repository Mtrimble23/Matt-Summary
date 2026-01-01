#!/usr/bin/env python3
"""
Download AMI dataset directly from HuggingFace using load_dataset with trust_remote_code.
The deprecated loading script issue can be bypassed.
"""

from datasets import load_dataset
import json
from pathlib import Path

def download_ami():
    """Download AMI dataset from HuggingFace"""
    
    output_dir = Path("data/raw/ami")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Downloading AMI dataset from HuggingFace...")
    print("This may take several minutes...")
    
    try:
        # Try loading with trust_remote_code (new approach)
        dataset = load_dataset("edinburghcstr/ami", "headset-single", trust_remote_code=True)
        
        print(f"\nDataset splits: {list(dataset.keys())}")
        
        # Save each split
        for split_name, split_data in dataset.items():
            print(f"\nProcessing {split_name} split ({len(split_data)} examples)...")
            
            output_file = output_dir / f"{split_name}.jsonl"
            
            with open(output_file, 'w') as f:
                for example in split_data:
                    f.write(json.dumps(example) + '\n')
            
            print(f"Saved {split_name} to {output_file}")
        
        print("\n✓ AMI dataset downloaded successfully!")
        print(f"Data saved to: {output_dir}")
        
        # Print sample
        print("\nSample from training set:")
        train_sample = dataset['train'][0]
        print(f"Meeting ID: {train_sample.get('meeting_id', 'N/A')}")
        print(f"Keys: {list(train_sample.keys())}")
        
    except Exception as e:
        print(f"\n✗ Error downloading AMI dataset: {e}")
        print("\nAlternative: Download manually from https://groups.inf.ed.ac.uk/ami/download/")
        return False
    
    return True

if __name__ == "__main__":
    download_ami()
