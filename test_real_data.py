#!/usr/bin/env python3
"""
Test script to process real meeting transcript through the complete pipeline.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import re
from datetime import datetime, timedelta
from typing import List, Dict
import torch
import numpy as np
import yaml
import json

try:
    from torch_geometric.data import Data
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    print("PyTorch Geometric not available")

from models import MeetingTranscript, Utterance, PipelineConfig
from preprocess import Preprocessor
from chunking import ConceptChunker
from edu import EDUSegmenter
from encoding import encode_all_chunks
from coref import resolve_all_chunks
from graph_build import build_all_graphs
from gnn_model import MeetingGNN
from summarization import summarize_all_chunks
from action_extract import extract_all_actions


def refine_with_llm(raw_actions: List, raw_summaries: Dict, meeting_transcript: str) -> tuple:
    """
    Use a lightweight LLM to refine action items and summary.
    Uses Ollama with llama3.2 for local, free inference.
    """
    try:
        import requests
        ollama_url = "http://localhost:11434/api/generate"
    except ImportError:
        print("⚠️  requests not installed. Run: pip install requests")
        return [], []
    
    # Extract action text and context
    action_items_text = []
    for i, action in enumerate(raw_actions, 1):
        task_text = ""
        if hasattr(action, 'task_text_canonical'):
            task_text = action.task_text_canonical
        elif hasattr(action, 'text'):
            task_text = action.text
        else:
            task_text = str(action)
        
        owner = None
        if hasattr(action, 'owner') and action.owner:
            owner = action.owner
        elif hasattr(action, 'source') and isinstance(action.source, dict):
            owner = action.source.get('speaker')
        
        action_items_text.append(f"{i}. {task_text} (Speaker: {owner})")
    
    # Extract summary text
    summary_chunks = []
    for chunk_id, summary in raw_summaries.items():
        summary_text = ""
        if hasattr(summary, 'summary_text'):
            summary_text = summary.summary_text
        elif hasattr(summary, 'text'):
            summary_text = summary.text
        else:
            summary_text = str(summary)
        summary_chunks.append(summary_text)
    
    # Prompt for action items refinement
    action_prompt = f"""You are analyzing a meeting transcript. Below are {len(action_items_text)} raw action items extracted from the meeting. 

Your task: Refine these into clear, concise, actionable bullet points. For each action:
- Write a clear task description (what needs to be done)
- Identify the person responsible (if mentioned)
- Extract any deadlines mentioned (if any)
- Remove duplicates and merge similar items
- Keep only REAL action items (commitments, requests, obligations with clear tasks)
- Exclude casual remarks like "See you" or vague statements

Raw action items:
{chr(10).join(action_items_text)}

Output ONLY a JSON array with this format:
[
  {{
    "task": "Clear task description",
    "assignee": "Person name or null",
    "deadline": "Deadline if mentioned or null"
  }}
]

JSON output:"""

    # Prompt for summary refinement
    summary_prompt = f"""You are summarizing a meeting. Below are chunk-level summaries from different parts of the meeting.

Your task: Create 5-7 concise bullet points that capture the KEY topics and decisions discussed in the meeting. Focus on:
- Main topics discussed
- Important decisions made
- Key updates or progress mentioned
- Critical concerns or blockers

Chunk summaries:
{chr(10).join(f"- {s}" for s in summary_chunks)}

Output ONLY 5-7 bullet points, one per line, starting with •"""

    try:
        # Refine action items
        print("  🤖 Refining action items with Ollama (llama3.2)...")
        action_payload = {
            "model": "llama3.2",
            "prompt": action_prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 2000
            }
        }
        
        action_response = requests.post(ollama_url, json=action_payload, timeout=60)
        action_response.raise_for_status()
        action_text = action_response.json()['response'].strip()
        
        # Extract JSON from response (may have markdown code blocks)
        if "```json" in action_text:
            action_text = action_text.split("```json")[1].split("```")[0].strip()
        elif "```" in action_text:
            action_text = action_text.split("```")[1].split("```")[0].strip()
        
        refined_actions = json.loads(action_text)
        
        # Refine summary
        print("  🤖 Refining summary with Ollama (llama3.2)...")
        summary_payload = {
            "model": "llama3.2",
            "prompt": summary_prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 500
            }
        }
        
        summary_response = requests.post(ollama_url, json=summary_payload, timeout=30)
        summary_response.raise_for_status()
        summary_text = summary_response.json()['response'].strip()
        summary_bullets = [line.strip().lstrip('•').strip() for line in summary_text.split('\n') if line.strip()]
        
        return refined_actions, summary_bullets
        
    except Exception as e:
        print(f"⚠️  LLM refinement failed: {e}")
        return [], []


def parse_transcript(file_path: str) -> MeetingTranscript:
    """Parse the WTM meeting transcript format."""
    utterances = []
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Pattern to match utterances with two possible formats:
    # Format 1: [MM:SS.ms - MM:SS.ms] SPEAKER: text
    # Format 2: [MM:SS.ms - MM:SS.ms] Name (SPEAKER_ID): text
    pattern = r'\[(\d{2}:\d{2}\.\d{2}) - (\d{2}:\d{2}\.\d{2})\] (?:([A-Z_]+(?:\d+)?)|(?:\w+\s+)?\(([A-Z_]+_\d+)\)): (.+?)(?=\n\[|\Z)'
    
    matches = re.finditer(pattern, content, re.DOTALL)
    
    utt_idx = 0
    for match in matches:
        start_str, end_str, speaker1, speaker2, text = match.groups()
        speaker = speaker1 if speaker1 else speaker2
        
        # Skip AMBIGUOUS speakers and too_short markers
        if not speaker or speaker == "AMBIGUOUS" or speaker == "Unknown":
            continue
        if "[too_short]" in text or "[AMBIGUOUS" in text or "[EXEMPLAR" in text:
            # Clean the text if it has markers
            text = text.split("[")[0].strip()
            if not text:
                continue
        
        # Parse timestamps (MM:SS.ms format)
        start_parts = start_str.split(':')
        start_min, start_sec = int(start_parts[0]), float(start_parts[1])
        start_time = start_min * 60 + start_sec
        
        end_parts = end_str.split(':')
        end_min, end_sec = int(end_parts[0]), float(end_parts[1])
        end_time = end_min * 60 + end_sec
        
        # Clean up text
        text = text.strip()
        
        utterances.append(Utterance(
            utt_id=f"utt_{utt_idx}",
            speaker=speaker,
            text=text,
            start_time=start_time,
            end_time=end_time
        ))
        utt_idx += 1
    
    return MeetingTranscript(
        meeting_id="wtm_meeting2",
        utterances=utterances
    )


def main():
    print("=" * 70)
    print("TESTING PIPELINE ON REAL MEETING DATA")
    print("=" * 70)
    
    # Load config
    with open('config.yaml', 'r') as f:
        config_dict = yaml.safe_load(f)
    config = PipelineConfig(config_dict=config_dict)
    
    # 1. Parse transcript
    print("\n[1/9] Parsing transcript...")
    transcript = parse_transcript("tests/wtm_meeting2_plda_transcript.txt")
    print(f"  ✓ Parsed {len(transcript.utterances)} utterances")
    speakers = set(u.speaker for u in transcript.utterances)
    print(f"  ✓ Participants: {', '.join(speakers)}")
    duration = transcript.utterances[-1].end_time - transcript.utterances[0].start_time
    print(f"  ✓ Duration: {duration/60:.1f} minutes")
    
    # 2. Preprocessing
    print("\n[2/9] Preprocessing utterances...")
    preprocessor = Preprocessor(config)
    processed = preprocessor.preprocess(transcript)
    print(f"  ✓ Processed {len(processed.utterances)} utterances")
    
    # 3. Chunking
    print("\n[3/9] Chunking meeting...")
    chunker = ConceptChunker(config)
    chunks = chunker.chunk(processed)
    print(f"  ✓ Created {len(chunks)} chunks")
    
    # 4. EDU segmentation
    print("\n[4/9] Segmenting EDUs...")
    edu_segmenter = EDUSegmenter(config)
    chunk_edus = {chunk.chunk_id: edu_segmenter.segment_chunk(chunk) for chunk in chunks}
    total_edus = sum(len(edus) for edus in chunk_edus.values())
    print(f"  ✓ Segmented into {total_edus} EDUs")
    
    # 5. Encoding
    print("\n[5/9] Encoding utterances...")
    chunk_nodes = encode_all_chunks(chunks, chunk_edus, config)
    total_nodes = sum(len(nodes) for nodes in chunk_nodes.values())
    print(f"  ✓ Encoded {total_nodes} nodes")
    
    # 6. Coreference resolution
    print("\n[6/9] Resolving coreferences...")
    chunk_coref = resolve_all_chunks(chunks, chunk_nodes, config)
    print(f"  ✓ Resolved coreferences")
    
    # 7. Graph building
    print("\n[7/9] Building graphs...")
    chunk_graphs = build_all_graphs(chunks, chunk_nodes, chunk_coref, config)
    total_edges = sum(len(g.edges) for g in chunk_graphs.values())
    print(f"  ✓ Built {len(chunk_graphs)} graphs with {total_edges} edges")
    
    # 8. GNN prediction
    print("\n[8/9] Running GNN predictions...")
    model = MeetingGNN(
        input_dim=392,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3
    )
    
    # Load trained model if available
    checkpoint_path = "checkpoints/gnn/best_model.pt"
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  ✓ Loaded model from {checkpoint_path}")
    except FileNotFoundError:
        print(f"  ⚠ No trained model found, using random initialization")
    
    model.eval()
    
    # Run predictions
    with torch.no_grad():
        for chunk_id, graph in chunk_graphs.items():
            nodes = chunk_nodes[chunk_id]
            
            # Prepare features
            features = []
            for node in nodes:
                # Concatenate embedding + metadata features
                if hasattr(node, 'embedding') and hasattr(node, 'metadata_features'):
                    emb = node.embedding if isinstance(node.embedding, np.ndarray) else np.array(node.embedding)
                    meta_features = np.array(list(node.metadata_features.values()))
                    node_features = np.concatenate([emb, meta_features])
                    features.append(node_features)
            
            if not features:
                continue
            
            x = torch.tensor(np.array(features), dtype=torch.float32)
            
            # Create edge index - map node IDs to indices
            node_id_to_idx = {node.node_id: i for i, node in enumerate(nodes)}
            edge_list = []
            for edge in graph.edges:
                if edge.source_id in node_id_to_idx and edge.target_id in node_id_to_idx:
                    src_idx = node_id_to_idx[edge.source_id]
                    tgt_idx = node_id_to_idx[edge.target_id]
                    edge_list.append([src_idx, tgt_idx])
                    # Add reverse edge for undirected graph
                    edge_list.append([tgt_idx, src_idx])
            
            if edge_list:
                edge_index = torch.tensor(edge_list, dtype=torch.long).t()
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long)
            
            # Get predictions
            batch_data = Data(x=x, edge_index=edge_index)
            salience_logits, action_logits = model(batch_data)
            salience_scores = torch.sigmoid(salience_logits).squeeze()
            action_scores = torch.sigmoid(action_logits).squeeze()
            
            # Assign scores to nodes
            if salience_scores.dim() == 0:
                salience_scores = salience_scores.unsqueeze(0)
            if action_scores.dim() == 0:
                action_scores = action_scores.unsqueeze(0)
            
            for i, node in enumerate(nodes):
                node.salience_score = float(salience_scores[i])
                node.action_score = float(action_scores[i])
    
    print(f"  ✓ Predicted scores for all nodes")
    
    # 9. Summarization and action extraction
    print("\n[9/9] Generating summaries and extracting actions...")
    summaries = summarize_all_chunks(chunk_graphs, config)
    chunk_actions = extract_all_actions(chunk_graphs, config)
    all_actions = [action for actions in chunk_actions.values() for action in actions]
    print(f"  ✓ Generated {len(summaries)} summaries, extracted {len(all_actions)} actions")
    
    # Refine with LLM
    print("\n[10/10] Refining outputs with LLM...")
    refined_actions, refined_summary = refine_with_llm(all_actions, summaries, "meeting transcript")
    
    # Display results
    print("\n" + "=" * 70)
    print("MEETING SUMMARY")
    print("=" * 70)
    print()
    
    if refined_summary:
        for bullet in refined_summary:
            print(f"  • {bullet}")
    else:
        # Fallback to basic summary
        summary_bullets = []
        for chunk_id, summary in summaries.items():
            summary_text = ""
            if hasattr(summary, 'summary_text'):
                summary_text = summary.summary_text
            elif hasattr(summary, 'text'):
                summary_text = summary.text
            else:
                summary_text = str(summary)
            
            sentences = [s.strip() for s in re.split(r'[.!?]+', summary_text) if s.strip()]
            summary_bullets.extend(sentences[:2])
        
        summary_bullets = summary_bullets[:7]
        for bullet in summary_bullets:
            print(f"  • {bullet}.")
    
    # Save detailed summaries to file
    with open('meeting_summary_detailed.txt', 'w') as f:
        f.write("DETAILED CHUNK SUMMARIES\n")
        f.write("=" * 70 + "\n\n")
        for chunk_id, summary in summaries.items():
            summary_text = ""
            if hasattr(summary, 'summary_text'):
                summary_text = summary.summary_text
            elif hasattr(summary, 'text'):
                summary_text = summary.text
            else:
                summary_text = str(summary)
            
            f.write(f"{chunk_id}:\n{summary_text}\n\n")
    
    print("\n" + "=" * 70)
    print("ACTION ITEMS")
    print("=" * 70)
    print()
    
    if refined_actions and len(refined_actions) > 0:
        # Use LLM-refined actions (these are dicts)
        for i, action in enumerate(refined_actions, 1):
            task = action.get('task', 'No task description')
            assignee = action.get('assignee') or 'Unassigned'
            deadline = action.get('deadline')
            
            print(f"  {i}. {task}")
            print(f"     👤 Assigned to: {assignee}")
            if deadline:
                print(f"     📅 Due: {deadline}")
    elif all_actions:
        # Fallback to original actions
        for i, action in enumerate(all_actions, 1):
            task_text = ""
            if hasattr(action, 'task_text_canonical'):
                task_text = action.task_text_canonical
            elif hasattr(action, 'task_text'):
                task_text = action.task_text
            elif hasattr(action, 'text'):
                task_text = action.text
            else:
                task_text = str(action)
            
            task_text = task_text.strip()
            if not task_text.endswith('.'):
                task_text += '.'
            
            owner = None
            if hasattr(action, 'owner') and action.owner:
                owner = action.owner
            elif hasattr(action, 'assignee') and action.assignee:
                owner = action.assignee
            elif hasattr(action, 'source') and isinstance(action.source, dict):
                owner = action.source.get('speaker')
            
            deadline = None
            if hasattr(action, 'due_date') and action.due_date:
                deadline = action.due_date
            elif hasattr(action, 'deadline') and action.deadline:
                deadline = action.deadline
            
            print(f"  {i}. {task_text}")
            if owner:
                print(f"     👤 Assigned to: {owner}")
            else:
                print(f"     👤 Assigned to: Unassigned")
            if deadline:
                print(f"     📅 Due: {deadline}")
    else:
        print("\n  No action items detected.")
    
    # Statistics
    print("\n" + "=" * 70)
    print("STATISTICS")
    print("=" * 70)
    print(f"Total utterances: {len(transcript.utterances)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Total nodes: {total_nodes}")
    print(f"Total edges: {total_edges}")
    print(f"Action items found: {len(all_actions)}")
    
    # Score distributions
    all_salience = []
    all_action = []
    for nodes in chunk_nodes.values():
        for node in nodes:
            if hasattr(node, 'salience_score'):
                all_salience.append(node.salience_score)
            if hasattr(node, 'action_score'):
                all_action.append(node.action_score)
    
    if all_salience:
        print(f"\nSalience scores: min={min(all_salience):.3f}, max={max(all_salience):.3f}, mean={sum(all_salience)/len(all_salience):.3f}")
    if all_action:
        print(f"Action scores: min={min(all_action):.3f}, max={max(all_action):.3f}, mean={sum(all_action)/len(all_action):.3f}")


if __name__ == "__main__":
    main()
