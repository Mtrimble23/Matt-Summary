"""
GNN Training Script - Train salience and action prediction models.

Trains on processed datasets from data/processed/.
Supports AMI, ICSI, QMSum, and STAC datasets.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
try:
    from torch_geometric.data import Data
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False
    print("PyTorch Geometric not available. GNN model will not be usable.")
import numpy as np
import logging
from typing import List, Dict, Tuple
import yaml
import json
from tqdm import tqdm
import argparse

from models import (
    PipelineConfig, MeetingTranscript, Utterance, Chunk, 
    EncodedNode, MeetingGraph, GraphEdge
)
from gnn_model import MeetingGNN
from data.training_format import read_jsonl, TrainingMeeting
from preprocess import Preprocessor
from chunking import ConceptChunker
from edu import EDUSegmenter
from encoding import encode_all_chunks
from coref import resolve_all_chunks
from graph_build import build_all_graphs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def convert_training_meeting_to_transcript(meeting: TrainingMeeting) -> MeetingTranscript:
    """Convert TrainingMeeting to MeetingTranscript for pipeline"""
    utterances = [
        Utterance(
            utt_id=u.utt_id,
            speaker=u.speaker,
            text=u.text,
            start_time=u.start,
            end_time=u.end
        )
        for u in meeting.utterances
    ]
    return MeetingTranscript(meeting_id=meeting.meeting_id, utterances=utterances)


def process_meeting_to_graphs(
    meeting: TrainingMeeting,
    config: PipelineConfig
) -> Tuple[Dict[str, MeetingGraph], Dict[str, List[int]], Dict[str, List[int]]]:
    """
    Process a training meeting through the pipeline to generate graphs.
    Returns graphs, salience labels, and action labels per chunk.
    """
    # Convert to transcript
    transcript = convert_training_meeting_to_transcript(meeting)
    
    # Run pipeline stages
    preprocessor = Preprocessor(config)
    transcript = preprocessor.preprocess(transcript)
    
    # Initialize pipeline components
    chunker = ConceptChunker(config)
    edu_segmenter = EDUSegmenter(config)
    
    # Process through pipeline
    chunks = chunker.chunk(transcript)
    chunk_edus = {chunk.chunk_id: edu_segmenter.segment_chunk(chunk) for chunk in chunks}
    chunk_nodes = encode_all_chunks(chunks, chunk_edus, config)
    chunk_coref = resolve_all_chunks(chunks, chunk_nodes, config)
    chunk_graphs = build_all_graphs(chunks, chunk_nodes, chunk_coref, config)
    
    # Map labels to nodes
    # For simplicity, we use utterance-level labels
    # Each node corresponds to an utterance (if node_type='utterance')
    chunk_salience_labels = {}
    chunk_action_labels = {}
    
    for chunk in chunks:
        # Get utterance IDs in this chunk
        chunk_utt_ids = [u.utt_id for u in chunk.utterances]
        
        # Map utterance IDs to label indices
        salience_labels = []
        action_labels = []
        
        for utt_id in chunk_utt_ids:
            # Find label index for this utterance
            try:
                utt_idx = [u.utt_id for u in meeting.utterances].index(utt_id)
                if meeting.node_labels:
                    salience_labels.append(meeting.node_labels.salience[utt_idx])
                    action_labels.append(meeting.node_labels.action[utt_idx])
                else:
                    salience_labels.append(0)
                    action_labels.append(0)
            except (ValueError, IndexError):
                salience_labels.append(0)
                action_labels.append(0)
        
        chunk_salience_labels[chunk.chunk_id] = salience_labels
        chunk_action_labels[chunk.chunk_id] = action_labels
    
    return chunk_graphs, chunk_salience_labels, chunk_action_labels


def prepare_batch(
    graphs: List[MeetingGraph],
    salience_labels: List[List[int]],
    action_labels: List[List[int]],
    device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, List[int], torch.Tensor, torch.Tensor]:
    """
    Prepare a batch of graphs for training.
    
    Returns:
        node_features: [total_nodes, feature_dim]
        edge_index: [2, total_edges]
        graph_sizes: List of node counts per graph
        salience_targets: [total_nodes]
        action_targets: [total_nodes]
    """
    all_features = []
    all_edges = []
    all_salience = []
    all_action = []
    graph_sizes = []
    node_offset = 0
    
    for graph, sal_labels, act_labels in zip(graphs, salience_labels, action_labels):
        # Node features: concatenate embedding with metadata features
        node_feature_list = []
        for node in graph.nodes:
            # Embedding is numpy array
            emb = node.embedding if isinstance(node.embedding, np.ndarray) else np.array(node.embedding)
            # Metadata features as array (already includes position_in_chunk)
            meta_features = np.array(list(node.metadata_features.values()))
            # Concatenate
            features_concat = np.concatenate([emb, meta_features])
            node_feature_list.append(features_concat)
        
        features = torch.tensor(np.array(node_feature_list), dtype=torch.float32)
        all_features.append(features)
        
        # Edge indices (offset by current node count)
        node_id_to_idx = {node.node_id: i for i, node in enumerate(graph.nodes)}
        edges = []
        for edge in graph.edges:
            if edge.source_id in node_id_to_idx and edge.target_id in node_id_to_idx:
                src_idx = node_id_to_idx[edge.source_id] + node_offset
                tgt_idx = node_id_to_idx[edge.target_id] + node_offset
                edges.append([src_idx, tgt_idx])
                # Add reverse edge for undirected graph
                edges.append([tgt_idx, src_idx])
        
        if edges:
            edge_tensor = torch.tensor(edges, dtype=torch.long).t()
            all_edges.append(edge_tensor)
        
        # Labels
        all_salience.extend(sal_labels)
        all_action.extend(act_labels)
        
        graph_sizes.append(len(graph.nodes))
        node_offset += len(graph.nodes)
    
    # Concatenate everything
    node_features = torch.cat(all_features, dim=0).to(device)
    edge_index = torch.cat(all_edges, dim=1).to(device) if all_edges else torch.zeros((2, 0), dtype=torch.long).to(device)
    salience_targets = torch.tensor(all_salience, dtype=torch.float32).to(device)
    action_targets = torch.tensor(all_action, dtype=torch.float32).to(device)
    
    return node_features, edge_index, graph_sizes, salience_targets, action_targets


def train_one_epoch(
    model: MeetingGNN,
    train_data: List[Tuple[MeetingGraph, List[int], List[int]]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int = 16,
    salience_pos_weight: float = 1.0,
    action_pos_weight: float = 1.0
) -> Tuple[float, Dict[str, float]]:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    total_salience_correct = 0
    total_action_correct = 0
    total_nodes = 0
    
    # Shuffle data
    indices = torch.randperm(len(train_data))
    
    for i in range(0, len(train_data), batch_size):
        batch_indices = indices[i:i+batch_size]
        batch = [train_data[idx] for idx in batch_indices]
        
        graphs, salience_labels, action_labels = zip(*batch)
        
        # Prepare batch
        node_features, edge_index, graph_sizes, sal_targets, act_targets = prepare_batch(
            list(graphs), list(salience_labels), list(action_labels), device
        )
        
        # Create PyG Data object
        batch_data = Data(x=node_features, edge_index=edge_index)
        
        # Forward pass
        optimizer.zero_grad()
        sal_pred, act_pred = model(batch_data)
        
        # Squeeze predictions to match target shape
        sal_pred = sal_pred.squeeze()
        act_pred = act_pred.squeeze()
        
        # Compute loss with class weighting (pos_weight handles imbalanced labels)
        # pos_weight upweights positive examples (salience/action items)
        # Typical values: 10-20 for imbalanced datasets (92-95% negative)
        sal_pos_weight_tensor = torch.tensor([salience_pos_weight], device=device)
        act_pos_weight_tensor = torch.tensor([action_pos_weight], device=device)
        
        loss_sal = F.binary_cross_entropy_with_logits(
            sal_pred, sal_targets, pos_weight=sal_pos_weight_tensor
        )
        loss_act = F.binary_cross_entropy_with_logits(
            act_pred, act_targets, pos_weight=act_pos_weight_tensor
        )
        loss = loss_sal + loss_act
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Compute accuracy (apply sigmoid since we used logits)
        sal_pred_labels = (torch.sigmoid(sal_pred) > 0.5).float()
        act_pred_labels = (torch.sigmoid(act_pred) > 0.5).float()
        total_salience_correct += (sal_pred_labels == sal_targets).sum().item()
        total_action_correct += (act_pred_labels == act_targets).sum().item()
        total_nodes += len(sal_targets)
    
    avg_loss = total_loss / (len(train_data) / batch_size)
    sal_acc = total_salience_correct / total_nodes
    act_acc = total_action_correct / total_nodes
    
    return avg_loss, {'salience_acc': sal_acc, 'action_acc': act_acc}


def evaluate(
    model: MeetingGNN,
    eval_data: List[Tuple[MeetingGraph, List[int], List[int]]],
    device: torch.device,
    batch_size: int = 16
) -> Tuple[float, Dict[str, float]]:
    """Evaluate model"""
    model.eval()
    total_loss = 0.0
    total_salience_correct = 0
    total_action_correct = 0
    total_nodes = 0
    
    # For F1 calculation
    sal_tp, sal_fp, sal_fn = 0, 0, 0
    act_tp, act_fp, act_fn = 0, 0, 0
    
    with torch.no_grad():
        for i in range(0, len(eval_data), batch_size):
            batch = eval_data[i:i+batch_size]
            graphs, salience_labels, action_labels = zip(*batch)
            
            node_features, edge_index, graph_sizes, sal_targets, act_targets = prepare_batch(
                list(graphs), list(salience_labels), list(action_labels), device
            )
            
            # Create PyG Data object
            batch_data = Data(x=node_features, edge_index=edge_index)
            
            sal_pred, act_pred = model(batch_data)
            
            # Squeeze predictions
            sal_pred = sal_pred.squeeze()
            act_pred = act_pred.squeeze()
            
            loss_sal = F.binary_cross_entropy_with_logits(sal_pred, sal_targets)
            loss_act = F.binary_cross_entropy_with_logits(act_pred, act_targets)
            loss = loss_sal + loss_act
            
            total_loss += loss.item()
            
            # Predictions (apply sigmoid since we used logits)
            sal_pred_labels = (torch.sigmoid(sal_pred) > 0.5).float()
            act_pred_labels = (torch.sigmoid(act_pred) > 0.5).float()
            
            total_salience_correct += (sal_pred_labels == sal_targets).sum().item()
            total_action_correct += (act_pred_labels == act_targets).sum().item()
            total_nodes += len(sal_targets)
            
            # F1 components
            sal_tp += ((sal_pred_labels == 1) & (sal_targets == 1)).sum().item()
            sal_fp += ((sal_pred_labels == 1) & (sal_targets == 0)).sum().item()
            sal_fn += ((sal_pred_labels == 0) & (sal_targets == 1)).sum().item()
            
            act_tp += ((act_pred_labels == 1) & (act_targets == 1)).sum().item()
            act_fp += ((act_pred_labels == 1) & (act_targets == 0)).sum().item()
            act_fn += ((act_pred_labels == 0) & (act_targets == 1)).sum().item()
    
    avg_loss = total_loss / (len(eval_data) / batch_size)
    
    # Calculate metrics
    sal_precision = sal_tp / (sal_tp + sal_fp) if (sal_tp + sal_fp) > 0 else 0
    sal_recall = sal_tp / (sal_tp + sal_fn) if (sal_tp + sal_fn) > 0 else 0
    sal_f1 = 2 * sal_precision * sal_recall / (sal_precision + sal_recall) if (sal_precision + sal_recall) > 0 else 0
    
    act_precision = act_tp / (act_tp + act_fp) if (act_tp + act_fp) > 0 else 0
    act_recall = act_tp / (act_tp + act_fn) if (act_tp + act_fn) > 0 else 0
    act_f1 = 2 * act_precision * act_recall / (act_precision + act_recall) if (act_precision + act_recall) > 0 else 0
    
    metrics = {
        'salience_acc': total_salience_correct / total_nodes,
        'action_acc': total_action_correct / total_nodes,
        'salience_f1': sal_f1,
        'action_f1': act_f1,
        'salience_precision': sal_precision,
        'salience_recall': sal_recall,
        'action_precision': act_precision,
        'action_recall': act_recall,
    }
    
    return avg_loss, metrics


def main():
    parser = argparse.ArgumentParser(description='Train GNN model on meeting datasets')
    parser.add_argument('--dataset', type=str, default='ami', 
                       choices=['ami', 'icsi', 'qmsum', 'synthetic', 'all'],
                       help='Dataset(s) to train on')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to config file')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints/gnn',
                       help='Directory to save checkpoints')
    parser.add_argument('--no-cuda', action='store_true',
                       help='Disable CUDA')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config_dict = yaml.safe_load(f)
    config = PipelineConfig(config_dict=config_dict)
    
    # Device
    device = torch.device('cpu' if args.no_cuda or not torch.cuda.is_available() else 'cuda')
    logger.info(f"Using device: {device}")
    
    # Load datasets
    project_root = Path(__file__).parent
    datasets_to_load = ['ami', 'icsi', 'qmsum'] if args.dataset == 'all' else [args.dataset]
    
    train_meetings = []
    dev_meetings = []
    
    for dataset_name in datasets_to_load:
        processed_dir = project_root / 'data' / 'processed' / dataset_name
        
        train_file = processed_dir / 'train.jsonl'
        dev_file = processed_dir / 'dev.jsonl'
        
        if train_file.exists():
            logger.info(f"Loading {dataset_name} training data...")
            train_meetings.extend(read_jsonl(str(train_file)))
        
        if dev_file.exists():
            logger.info(f"Loading {dataset_name} dev data...")
            dev_meetings.extend(read_jsonl(str(dev_file)))
    
    if not train_meetings:
        logger.error("No training data found! Run data preparation first:")
        logger.error("  python -m src.data.prepare --dataset ami")
        return
    
    logger.info(f"Loaded {len(train_meetings)} training meetings, {len(dev_meetings)} dev meetings")
    
    # Process meetings to graphs
    logger.info("Processing meetings to graphs...")
    train_data = []
    for meeting in tqdm(train_meetings, desc="Processing training data"):
        try:
            graphs, sal_labels, act_labels = process_meeting_to_graphs(meeting, config)
            for chunk_id, graph in graphs.items():
                train_data.append((graph, sal_labels[chunk_id], act_labels[chunk_id]))
        except Exception as e:
            logger.warning(f"Failed to process {meeting.meeting_id}: {e}")
    
    dev_data = []
    for meeting in tqdm(dev_meetings, desc="Processing dev data"):
        try:
            graphs, sal_labels, act_labels = process_meeting_to_graphs(meeting, config)
            for chunk_id, graph in graphs.items():
                dev_data.append((graph, sal_labels[chunk_id], act_labels[chunk_id]))
        except Exception as e:
            logger.warning(f"Failed to process {meeting.meeting_id}: {e}")
    
    logger.info(f"Prepared {len(train_data)} training graphs, {len(dev_data)} dev graphs")
    
    # Compute class weights from training data
    # pos_weight = (num_negative / num_positive)
    total_sal_pos = sum(sum(labels) for _, labels, _ in train_data)
    total_sal_neg = sum(len(labels) - sum(labels) for _, labels, _ in train_data)
    total_act_pos = sum(sum(labels) for _, _, labels in train_data)
    total_act_neg = sum(len(labels) - sum(labels) for _, _, labels in train_data)
    
    salience_pos_weight = total_sal_neg / max(total_sal_pos, 1)
    action_pos_weight = total_act_neg / max(total_act_pos, 1)
    
    logger.info(f"Label distribution:")
    logger.info(f"  Salience: {total_sal_pos} pos / {total_sal_neg} neg (pos_weight: {salience_pos_weight:.2f})")
    logger.info(f"  Action: {total_act_pos} pos / {total_act_neg} neg (pos_weight: {action_pos_weight:.2f})")
    
    # Initialize model
    input_dim = config.get('encoding.embedding_dim', 384) + 8  # embedding + metadata
    hidden_dim = config.get('gnn.hidden_dim', 128)
    num_layers = config.get('gnn.num_layers', 2)
    dropout = config.get('gnn.dropout', 0.1)
    num_heads = config.get('gnn.num_heads', 4)
    architecture = config.get('gnn.architecture', 'gat')
    
    model = MeetingGNN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        num_heads=num_heads,
        architecture=architecture
    ).to(device)
    
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    # Training loop
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    best_dev_loss = float('inf')
    patience = 0
    max_patience = 5
    
    logger.info("Starting training...")
    for epoch in range(args.epochs):
        train_loss, train_metrics = train_one_epoch(
            model, train_data, optimizer, device, args.batch_size,
            salience_pos_weight=salience_pos_weight,
            action_pos_weight=action_pos_weight
        )
        dev_loss, dev_metrics = evaluate(model, dev_data, device, args.batch_size)
        
        scheduler.step(dev_loss)
        
        logger.info(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f} | "
            f"Dev Sal F1: {dev_metrics['salience_f1']:.3f} | "
            f"Dev Act F1: {dev_metrics['action_f1']:.3f}"
        )
        
        # Save best model
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            patience = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'dev_loss': dev_loss,
                'dev_metrics': dev_metrics,
            }, checkpoint_dir / 'best_model.pt')
            logger.info("✓ Saved best model")
        else:
            patience += 1
            if patience >= max_patience:
                logger.info(f"Early stopping after {epoch+1} epochs")
                break
    
    logger.info("Training complete!")
    logger.info(f"Best dev loss: {best_dev_loss:.4f}")
    logger.info(f"Checkpoints saved to: {checkpoint_dir}")


if __name__ == '__main__':
    main()
