#!/usr/bin/env python3
"""
Test the complete pipeline end-to-end: 
- Load a meeting
- Run through all stages
- Generate summary with task extraction
- Show results
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import yaml
from models import PipelineConfig, MeetingTranscript, Utterance
from preprocess import Preprocessor
from chunking import ConceptChunker
from edu import EDUSegmenter
from encoding import encode_all_chunks
from coref import resolve_all_chunks
from graph_build import build_all_graphs
from gnn_model import GNNPredictor
from summarization import ChunkSummarizer
from action_extract import ActionExtractor

def create_test_meeting():
    """Create a realistic test meeting"""
    return MeetingTranscript(
        meeting_id="test_001",
        utterances=[
            Utterance("u1", "Alice", "Good morning everyone. Let's discuss the Q1 roadmap.", 0.0, 5.0),
            Utterance("u2", "Bob", "Thanks Alice. I think we need to prioritize the mobile app redesign.", 5.5, 10.0),
            Utterance("u3", "Alice", "Agreed. Bob, can you create a design document by Friday?", 10.5, 15.0),
            Utterance("u4", "Bob", "Yes, I'll have the initial mockups ready by end of week.", 15.5, 20.0),
            Utterance("u5", "Carol", "We also need to address the API performance issues.", 20.5, 25.0),
            Utterance("u6", "Alice", "Good point. Carol, please investigate the bottlenecks and report back.", 25.5, 30.0),
            Utterance("u7", "Carol", "I'll run profiling tests tomorrow and share results.", 30.5, 35.0),
            Utterance("u8", "Bob", "Should we schedule a follow-up meeting next week?", 35.5, 40.0),
            Utterance("u9", "Alice", "Yes, let's meet on Tuesday at 2pm to review progress.", 40.5, 45.0),
            Utterance("u10", "Carol", "Sounds good. I'll send calendar invites.", 45.5, 50.0),
        ]
    )

def main():
    print("=" * 80)
    print("PIPELINE TEST: Task Extraction & Summary Quality")
    print("=" * 80)
    
    # Load config
    with open('config.yaml') as f:
        config_dict = yaml.safe_load(f)
    config = PipelineConfig(config_dict)
    
    # Create test meeting
    print("\n📝 Test Meeting Created")
    meeting = create_test_meeting()
    print(f"Meeting ID: {meeting.meeting_id}")
    print(f"Utterances: {len(meeting.utterances)}")
    for u in meeting.utterances[:3]:
        print(f"  {u.speaker}: {u.text[:50]}...")
    
    # Stage 1: Preprocessing
    print("\n" + "="*80)
    print("STAGE 1: Preprocessing")
    print("="*80)
    preprocessor = Preprocessor(config)
    meeting = preprocessor.preprocess(meeting)
    print(f"✓ Cleaned {len(meeting.utterances)} utterances")
    
    # Stage 2: Chunking
    print("\n" + "="*80)
    print("STAGE 2: Concept-Based Chunking")
    print("="*80)
    chunker = ConceptChunker(config)
    chunks = chunker.chunk(meeting)
    print(f"✓ Created {len(chunks)} chunks")
    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i+1}: {chunk.num_utterances()} utterances")
    
    # Stage 3: EDU Segmentation
    print("\n" + "="*80)
    print("STAGE 3: EDU Segmentation")
    print("="*80)
    edu_segmenter = EDUSegmenter(config)
    chunk_edus = {chunk.chunk_id: edu_segmenter.segment_chunk(chunk) for chunk in chunks}
    total_edus = sum(len(edus) for edus in chunk_edus.values())
    print(f"✓ Segmented into {total_edus} EDUs")
    
    # Stage 4: Encoding
    print("\n" + "="*80)
    print("STAGE 4: Node Encoding")
    print("="*80)
    chunk_nodes = encode_all_chunks(chunks, chunk_edus, config)
    total_nodes = sum(len(nodes) for nodes in chunk_nodes.values())
    print(f"✓ Encoded {total_nodes} nodes")
    
    # Stage 5: Coreference Resolution
    print("\n" + "="*80)
    print("STAGE 5: Coreference Resolution")
    print("="*80)
    chunk_coref = resolve_all_chunks(chunks, chunk_nodes, config)
    total_clusters = sum(len(clusters) for clusters in chunk_coref.values())
    print(f"✓ Resolved {total_clusters} coreference clusters")
    
    # Stage 6: Graph Building
    print("\n" + "="*80)
    print("STAGE 6: Graph Construction")
    print("="*80)
    chunk_graphs = build_all_graphs(chunks, chunk_nodes, chunk_coref, config)
    total_edges = sum(len(graph.edges) for graph in chunk_graphs.values())
    print(f"✓ Built {len(chunk_graphs)} graphs with {total_edges} edges")
    for chunk_id, graph in chunk_graphs.items():
        print(f"  {chunk_id}: {len(graph.nodes)} nodes, {len(graph.edges)} edges")
    
    # Stage 7: GNN Prediction (use heuristic fallback since we just trained)
    print("\n" + "="*80)
    print("STAGE 7: Salience & Action Prediction")
    print("="*80)
    predictor = GNNPredictor(config)
    
    # Predict for each graph
    for chunk_id in chunk_graphs:
        chunk_graphs[chunk_id] = predictor.predict_graph(chunk_graphs[chunk_id])
    
    salient_count = 0
    action_count = 0
    for graph in chunk_graphs.values():
        for node in graph.nodes:
            if node.salience_score and node.salience_score > 0.5:
                salient_count += 1
            if node.action_score and node.action_score > 0.5:
                action_count += 1
    
    print(f"✓ Predicted salience for {total_nodes} nodes")
    print(f"  Salient nodes: {salient_count}")
    print(f"  Action nodes: {action_count}")
    
    # Stage 8: Summarization
    print("\n" + "="*80)
    print("STAGE 8: Summary Generation")
    print("="*80)
    summarizer = ChunkSummarizer(config)
    
    # Generate summaries for each chunk
    chunk_summaries = []
    for chunk_id, graph in chunk_graphs.items():
        chunk_summary = summarizer.summarize_chunk(graph)
        chunk_summaries.append(chunk_summary)
    
    # Combine into final summary
    full_summary = "\n\n".join(cs.summary_text for cs in chunk_summaries)
    
    print(f"\n📋 GENERATED SUMMARY:")
    print("-" * 80)
    print(full_summary)
    print("-" * 80)
    
    # Stage 9: Task Extraction
    print("\n" + "="*80)
    print("STAGE 9: Action Item Extraction")
    print("="*80)
    action_extractor = ActionExtractor(config)
    
    # Extract actions from each chunk
    all_actions = []
    for chunk_id, graph in chunk_graphs.items():
        actions = action_extractor.extract_from_chunk(graph)
        all_actions.extend(actions)
    
    print(f"\n✓ Extracted {len(all_actions)} action items:\n")
    for i, action in enumerate(all_actions, 1):
        print(f"{i}. {action.task_text_canonical}")
        print(f"   Owner: {action.owner or 'Unassigned'}")
        print(f"   Due: {action.due_date or 'None specified'}")
        print(f"   Confidence: {action.confidence:.2f}")
        print()
    
    # Summary Quality Check
    print("\n" + "="*80)
    print("SUMMARY QUALITY ASSESSMENT")
    print("="*80)
    
    # Check if key topics are mentioned
    key_topics = ["mobile app", "design", "API", "performance", "meeting"]
    summary_lower = full_summary.lower()
    
    print("\n✓ Coverage of key topics:")
    for topic in key_topics:
        present = topic.lower() in summary_lower
        print(f"  {'✓' if present else '✗'} {topic}: {'Present' if present else 'Missing'}")
    
    print(f"\n✓ Summary length: {len(full_summary.split())} words")
    print(f"✓ Original utterances: {len(meeting.utterances)}")
    compression_ratio = len(full_summary.split()) / sum(len(u.text.split()) for u in meeting.utterances)
    print(f"✓ Compression ratio: {compression_ratio:.2%}")
    
    # Task Extraction Quality
    print("\n" + "="*80)
    print("ACTION ITEM EXTRACTION QUALITY ASSESSMENT")
    print("="*80)
    
    expected_tasks = [
        "design document",
        "mockups",
        "profiling tests",
        "calendar invites"
    ]
    
    print("\n✓ Expected action coverage:")
    for expected in expected_tasks:
        found = any(expected.lower() in action.task_text_canonical.lower() for action in all_actions)
        print(f"  {'✓' if found else '✗'} {expected}: {'Found' if found else 'Missing'}")
    
    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
