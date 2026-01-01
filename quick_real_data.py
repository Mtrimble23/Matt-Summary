#!/usr/bin/env python3
"""
Quick script to get real meeting data from QMSum which is on HF and doesn't use deprecated scripts.
"""

from datasets import load_dataset
import json
from pathlib import Path

def download_qmsum():
    """Download QMSum - it's in Parquet format and works with HF datasets"""
    
    output_dir = Path("data/processed/qmsum")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Downloading QMSum dataset (real meeting data)...")
    
    try:
        # QMSum is available and doesn't use deprecated loading scripts
        # Try multiple possible names
        for dataset_name in ["Yale-LILY/QMSum", "qmsum", "allenai/qmsum"]:
            try:
                print(f"Trying {dataset_name}...")
                dataset = load_dataset(dataset_name, trust_remote_code=False)
                print(f"✓ Found dataset: {dataset_name}")
                break
            except:
                continue
        else:
            raise Exception("Could not find QMSum on HuggingFace")
        
        print(f"\nDataset splits: {list(dataset.keys())}")
        
        # Process and save
        for split_name in ['train', 'validation', 'test']:
            if split_name not in dataset:
                continue
                
            split_data = dataset[split_name]
            print(f"\nProcessing {split_name}: {len(split_data)} meetings")
            
            meetings = []
            for idx, example in enumerate(split_data):
                # Convert to our training format
                meeting = {
                    "dataset": "qmsum",
                    "meeting_id": f"qmsum_{split_name}_{idx:04d}",
                    "metadata": {
                        "topic": example.get('topic', 'unknown'),
                        "num_speakers": len(set(t.get('speaker', 'unknown') for t in example.get('meeting', []))),
                        "num_utterances": len(example.get('meeting', [])),
                    },
                    "utterances": [
                        {
                            "utt_id": f"qmsum_{split_name}_{idx:04d}_{i:03d}",
                            "speaker": turn.get('speaker', 'unknown'),
                            "text": turn.get('content', ''),
                            "start": i * 5.0,  # Fake timing
                            "end": (i + 1) * 5.0
                        }
                        for i, turn in enumerate(example.get('meeting', []))
                    ],
                    "summary": {
                        "general_summary": example.get('general_query', {}).get('answer', ''),
                        "summary_sentences": []
                    },
                    "queries": [
                        {
                            "query_id": f"q{j}",
                            "question": q.get('query', ''),
                            "answer": q.get('answer', ''),
                            "relevant_text": q.get('relevant_text_ids', [])
                        }
                        for j, q in enumerate(example.get('specific_query', []))
                    ] if example.get('specific_query') else [],
                    "node_labels": {}  # Will be added by labeling
                }
                
                meetings.append(meeting)
            
            # Save to JSONL
            output_file = output_dir / f"{split_name}.jsonl"
            with open(output_file, 'w') as f:
                for meeting in meetings:
                    f.write(json.dumps(meeting) + '\n')
            
            print(f"✓ Saved {len(meetings)} meetings to {output_file}")
        
        print(f"\n✓ Real meeting data ready at: {output_dir}")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

if __name__ == "__main__":
    success = download_qmsum()
    if success:
        print("\nNow run: python train_gnn.py --dataset qmsum --epochs 10 --batch-size 4")
    else:
        print("\nFailed to download data")
