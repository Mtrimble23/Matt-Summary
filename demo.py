"""
Demo script showing how to use the Meeting Summary + Tasks system.
"""

import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from pipeline import MeetingPipeline
from preprocess import load_transcript_from_json


def main():
    print("=" * 80)
    print("Meeting Summary + Tasks System - Demo")
    print("=" * 80)
    print()
    
    # Initialize pipeline
    print("1. Initializing pipeline...")
    config_path = "config.yaml"
    pipeline = MeetingPipeline(config_path=config_path)
    print(f"   ✓ Pipeline initialized with config: {config_path}")
    print()
    
    # Load sample meeting
    print("2. Loading sample meeting transcript...")
    sample_path = "examples/sample_meeting.json"
    
    with open(sample_path, 'r') as f:
        data = json.load(f)
    
    transcript = load_transcript_from_json(data)
    print(f"   ✓ Loaded meeting: {transcript.meeting_id}")
    print(f"   ✓ Utterances: {len(transcript.utterances)}")
    print(f"   ✓ Speakers: {len(set(u.speaker for u in transcript.utterances))}")
    print()
    
    # Process transcript
    print("3. Processing transcript through pipeline...")
    print("   (This may take a minute on first run - downloading models)")
    print()
    
    output = pipeline.process(transcript)
    
    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print()
    
    # Display summary
    print("📄 MEETING SUMMARY")
    print("-" * 80)
    print(output.final_summary)
    print()
    
    # Display decisions
    if output.decisions:
        print("✅ KEY DECISIONS")
        print("-" * 80)
        for i, decision in enumerate(output.decisions, 1):
            print(f"{i}. {decision}")
        print()
    
    # Display action items
    print("📋 ACTION ITEMS")
    print("-" * 80)
    for i, task in enumerate(output.structured_tasks, 1):
        print(f"\n{i}. {task.task_text_canonical}")
        print(f"   Owner: {task.owner or 'Unassigned'}")
        print(f"   Due Date: {task.due_date or 'Not specified'}")
        print(f"   Status: {task.status.value}")
        print(f"   Confidence: {task.confidence:.2f}")
    print()
    
    # Display open questions
    if output.open_questions:
        print("❓ OPEN QUESTIONS / ISSUES")
        print("-" * 80)
        for i, issue in enumerate(output.open_questions, 1):
            print(f"{i}. {issue}")
        print()
    
    # Save outputs
    print("4. Saving outputs...")
    output_dir = "output"
    pipeline.save_output(output, output_dir)
    print(f"   ✓ JSON output: {output_dir}/{output.meeting_id}_output.json")
    print(f"   ✓ Markdown report: {output_dir}/{output.meeting_id}_output.md")
    print()
    
    # Display debug stats
    if output.debug:
        print("📊 PIPELINE STATISTICS")
        print("-" * 80)
        print(f"Chunks created: {output.debug.get('num_chunks', 0)}")
        print(f"EDUs segmented: {output.debug.get('num_edus', 0)}")
        print(f"Graph nodes: {output.debug.get('num_nodes', 0)}")
        print(f"Coreference clusters: {output.debug.get('num_coref_clusters', 0)}")
        print(f"Raw tasks extracted: {output.debug.get('num_raw_tasks', 0)}")
        print(f"After consolidation: {output.debug.get('num_consolidated_tasks', 0)}")
        print(f"Final tasks (after budget): {output.debug.get('num_final_tasks', 0)}")
        print(f"Final summary length: {output.debug.get('final_summary_length', 0)} words")
        print()
    
    print("=" * 80)
    print("Demo complete! Check the output directory for full results.")
    print("=" * 80)


if __name__ == '__main__':
    main()
