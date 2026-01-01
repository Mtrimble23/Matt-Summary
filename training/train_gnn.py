"""
Training script for GNN salience and action prediction.
Trains on processed datasets (AMI, ICSI, QMSum, STAC).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np
import logging
from typing import List, Dict, Tuple
import yaml
import json
from tqdm import tqdm

from models import PipelineConfig, EncodedNode, MeetingGraph, GraphEdge
from gnn_model import MeetingGNN
from data.training_format import read_jsonl, TrainingMeeting
from preprocess import Preprocessor
from chunking import chunk_by_concept
from edu import segment_edus_all_chunks
from encoding import encode_nodes
from coref import resolve_coreferences
from graph_build import build_all_graphs

logger = logging.getLogger(__name__)


class GNNTrainer:
    """
    Trainer for GNN model with dual heads (salience + action).
    """
    
    def __init__(self, config_path: str):
        # Load config
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        self.config = PipelineConfig(config_dict=config_dict)
        
        # Training hyperparameters
        self.batch_size = self.config.get('training.gnn.batch_size', 16)
        self.learning_rate = self.config.get('training.gnn.learning_rate', 0.001)
        self.epochs = self.config.get('training.gnn.epochs', 50)
        self.early_stopping_patience = self.config.get('training.gnn.early_stopping_patience', 5)
        
        # Model parameters
        self.input_dim = self.config.get('encoding.embedding_dim', 384) + 8  # embedding + metadata
        self.hidden_dim = self.config.get('gnn.hidden_dim', 128)
        self.num_layers = self.config.get('gnn.num_layers', 2)
        self.dropout = self.config.get('gnn.dropout', 0.1)
        self.num_heads = self.config.get('gnn.num_heads', 4)
        self.architecture = self.config.get('gnn.architecture', 'gat')
        
        # Loss weights
        self.loss_weight_salience = self.config.get('training.gnn.loss_weights.salience', 1.0)
        self.loss_weight_action = self.config.get('training.gnn.loss_weights.action', 1.0)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Training on device: {self.device}")
        
        # Initialize model
        self.model = MeetingGNN(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            num_heads=self.num_heads,
            architecture=self.architecture
        ).to(self.device)
        
        self.optimizer = Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Loss functions (Binary Cross Entropy)
        self.criterion_salience = nn.BCELoss()
        self.criterion_action = nn.BCELoss()
    
    def train(
        self,
        train_examples: List[TrainingExample],
        val_examples: List[TrainingExample],
        save_dir: str = 'checkpoints'
    ):
        """
        Train the GNN model.
        
        Args:
            train_examples: List of TrainingExample objects
            val_examples: List of validation examples
            save_dir: Directory to save checkpoints
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Training phase
            train_loss, train_metrics = self._train_epoch(train_examples)
            
            # Validation phase
            val_loss, val_metrics = self._validate(val_examples)
            
            logger.info(
                f"Epoch {epoch+1}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Salience F1: {val_metrics['salience_f1']:.3f} | "
                f"Val Action F1: {val_metrics['action_f1']:.3f}"
            )
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self._save_checkpoint(save_path / 'best_model.pt', epoch, val_loss)
                logger.info(f"Saved best model (val_loss: {val_loss:.4f})")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        logger.info("Training complete!")
    
    def _train_epoch(self, examples: List[TrainingExample]) -> Tuple[float, Dict]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        all_salience_preds = []
        all_salience_labels = []
        all_action_preds = []
        all_action_labels = []
        
        # Process in batches (simplified - not using DataLoader for now)
        for example in examples:
            # Convert to PyG Data
            data = self._example_to_data(example)
            
            # Forward pass
            salience_pred, action_pred = self.model(data)
            
            # Get labels
            salience_labels = self._get_labels(example.salience_labels, data.num_nodes)
            action_labels = self._get_labels(example.action_labels, data.num_nodes)
            
            # Compute losses
            loss_salience = self.criterion_salience(salience_pred, salience_labels)
            loss_action = self.criterion_action(action_pred, action_labels)
            
            loss = (self.loss_weight_salience * loss_salience + 
                   self.loss_weight_action * loss_action)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Collect predictions for metrics
            all_salience_preds.extend(salience_pred.detach().cpu().numpy())
            all_salience_labels.extend(salience_labels.detach().cpu().numpy())
            all_action_preds.extend(action_pred.detach().cpu().numpy())
            all_action_labels.extend(action_labels.detach().cpu().numpy())
        
        avg_loss = total_loss / len(examples)
        
        # Compute metrics
        metrics = self._compute_metrics(
            all_salience_preds, all_salience_labels,
            all_action_preds, all_action_labels
        )
        
        return avg_loss, metrics
    
    def _validate(self, examples: List[TrainingExample]) -> Tuple[float, Dict]:
        """Validate on validation set"""
        self.model.eval()
        
        total_loss = 0.0
        all_salience_preds = []
        all_salience_labels = []
        all_action_preds = []
        all_action_labels = []
        
        with torch.no_grad():
            for example in examples:
                data = self._example_to_data(example)
                
                salience_pred, action_pred = self.model(data)
                
                salience_labels = self._get_labels(example.salience_labels, data.num_nodes)
                action_labels = self._get_labels(example.action_labels, data.num_nodes)
                
                loss_salience = self.criterion_salience(salience_pred, salience_labels)
                loss_action = self.criterion_action(action_pred, action_labels)
                
                loss = (self.loss_weight_salience * loss_salience + 
                       self.loss_weight_action * loss_action)
                
                total_loss += loss.item()
                
                all_salience_preds.extend(salience_pred.cpu().numpy())
                all_salience_labels.extend(salience_labels.cpu().numpy())
                all_action_preds.extend(action_pred.cpu().numpy())
                all_action_labels.extend(action_labels.cpu().numpy())
        
        avg_loss = total_loss / len(examples)
        
        metrics = self._compute_metrics(
            all_salience_preds, all_salience_labels,
            all_action_preds, all_action_labels
        )
        
        return avg_loss, metrics
    
    def _example_to_data(self, example: TrainingExample):
        """Convert TrainingExample to PyTorch Geometric Data"""
        from torch_geometric.data import Data
        
        graph = example.graph
        
        # Build node features
        node_features = []
        node_id_to_idx = {node.node_id: i for i, node in enumerate(graph.nodes)}
        
        for node in graph.nodes:
            emb = node.embedding
            metadata = np.array([node.metadata_features.get(k, 0.0) 
                               for k in sorted(node.metadata_features.keys())])
            features = np.concatenate([emb, metadata])
            node_features.append(features)
        
        x = torch.tensor(node_features, dtype=torch.float32).to(self.device)
        
        # Build edge index
        edge_list = []
        for edge in graph.edges:
            src_idx = node_id_to_idx.get(edge.source_id)
            tgt_idx = node_id_to_idx.get(edge.target_id)
            if src_idx is not None and tgt_idx is not None:
                edge_list.append([src_idx, tgt_idx])
                edge_list.append([tgt_idx, src_idx])  # Undirected
        
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous().to(self.device)
        else:
            edge_index = torch.tensor([[i, i] for i in range(len(graph.nodes))], 
                                     dtype=torch.long).t().contiguous().to(self.device)
        
        return Data(x=x, edge_index=edge_index, num_nodes=len(graph.nodes))
    
    def _get_labels(self, label_dict: Dict[str, float], num_nodes: int) -> torch.Tensor:
        """Convert label dictionary to tensor"""
        # Match labels to nodes by index
        labels = []
        for i in range(num_nodes):
            # Placeholder: would need proper node_id to index mapping
            label = 0.0  # Default negative
            labels.append(label)
        
        return torch.tensor(labels, dtype=torch.float32).view(-1, 1).to(self.device)
    
    def _compute_metrics(self, salience_preds, salience_labels, action_preds, action_labels) -> Dict:
        """Compute precision, recall, F1"""
        salience_preds_binary = (np.array(salience_preds) > 0.5).astype(int)
        salience_labels_binary = (np.array(salience_labels) > 0.5).astype(int)
        action_preds_binary = (np.array(action_preds) > 0.5).astype(int)
        action_labels_binary = (np.array(action_labels) > 0.5).astype(int)
        
        # Salience metrics
        sal_tp = np.sum((salience_preds_binary == 1) & (salience_labels_binary == 1))
        sal_fp = np.sum((salience_preds_binary == 1) & (salience_labels_binary == 0))
        sal_fn = np.sum((salience_preds_binary == 0) & (salience_labels_binary == 1))
        
        sal_precision = sal_tp / (sal_tp + sal_fp + 1e-10)
        sal_recall = sal_tp / (sal_tp + sal_fn + 1e-10)
        sal_f1 = 2 * sal_precision * sal_recall / (sal_precision + sal_recall + 1e-10)
        
        # Action metrics
        act_tp = np.sum((action_preds_binary == 1) & (action_labels_binary == 1))
        act_fp = np.sum((action_preds_binary == 1) & (action_labels_binary == 0))
        act_fn = np.sum((action_preds_binary == 0) & (action_labels_binary == 1))
        
        act_precision = act_tp / (act_tp + act_fp + 1e-10)
        act_recall = act_tp / (act_tp + act_fn + 1e-10)
        act_f1 = 2 * act_precision * act_recall / (act_precision + act_recall + 1e-10)
        
        return {
            'salience_precision': sal_precision,
            'salience_recall': sal_recall,
            'salience_f1': sal_f1,
            'action_precision': act_precision,
            'action_recall': act_recall,
            'action_f1': act_f1
        }
    
    def _save_checkpoint(self, path: Path, epoch: int, val_loss: float):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'input_dim': self.input_dim,
            'config': self.config.config_dict
        }, path)


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python train_gnn.py <config_path>")
        sys.exit(1)
    
    config_path = sys.argv[1]
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Initialize trainer
    trainer = GNNTrainer(config_path)
    
    # TODO: Load training data from AMI/ICSI/etc.
    # For now, this is a template
    print("GNN training script ready. Add data loading logic for AMI/ICSI datasets.")
    print("See documentation for label generation from reference summaries.")
