"""
GNN model for node classification: salience + action prediction.
Uses PyTorch Geometric with dual output heads.
Includes heuristic fallback when model is not available.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from models import MeetingGraph, EncodedNode, PipelineConfig

logger = logging.getLogger(__name__)

# Optional: import PyTorch Geometric (graceful degradation if not available)
try:
    from torch_geometric.nn import GATConv, GCNConv
    from torch_geometric.data import Data, Batch
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    logger.warning("PyTorch Geometric not available. GNN model will not be usable.")
    TORCH_GEOMETRIC_AVAILABLE = False


class MeetingGNN(nn.Module):
    """
    Graph Neural Network for meeting analysis.
    Dual-head architecture: salience score + action score.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        num_heads: int = 4,
        architecture: str = 'gat'
    ):
        super().__init__()
        
        if not TORCH_GEOMETRIC_AVAILABLE:
            raise ImportError("PyTorch Geometric is required for GNN model")
        
        self.architecture = architecture
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Build graph convolution layers
        self.convs = nn.ModuleList()
        
        if architecture == 'gat':
            # GAT layers
            for i in range(num_layers):
                in_channels = input_dim if i == 0 else hidden_dim
                self.convs.append(GATConv(
                    in_channels,
                    hidden_dim // num_heads,
                    heads=num_heads,
                    dropout=dropout,
                    concat=True
                ))
        elif architecture == 'gcn':
            # GCN layers
            for i in range(num_layers):
                in_channels = input_dim if i == 0 else hidden_dim
                self.convs.append(GCNConv(in_channels, hidden_dim))
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Output heads
        self.head_salience = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.head_action = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, data: 'Data') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            data: PyTorch Geometric Data object with x (node features) and edge_index
            
        Returns:
            (salience_scores, action_scores): Both tensors of shape [num_nodes, 1]
        """
        x, edge_index = data.x, data.edge_index
        
        # Graph convolution layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:  # No activation after last layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Output heads
        salience_scores = self.head_salience(x)
        action_scores = self.head_action(x)
        
        return salience_scores, action_scores


class GNNPredictor:
    """
    Wrapper for GNN model with training and inference capabilities.
    Includes heuristic fallback.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.enabled = config.get('gnn.enabled', True)
        self.model_path = config.get('gnn.model_path')
        self.architecture = config.get('gnn.architecture', 'gat')
        self.hidden_dim = config.get('gnn.hidden_dim', 128)
        self.num_layers = config.get('gnn.num_layers', 2)
        self.dropout = config.get('gnn.dropout', 0.1)
        self.num_heads = config.get('gnn.num_heads', 4)
        self.salience_threshold = config.get('gnn.salience_threshold', 0.5)
        self.action_threshold = config.get('gnn.action_threshold', 0.6)
        
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model if path provided
        if self.enabled and TORCH_GEOMETRIC_AVAILABLE:
            self._load_model()
    
    def _load_model(self):
        """Load trained model from checkpoint"""
        if self.model_path:
            try:
                checkpoint = torch.load(self.model_path, map_location=self.device)
                input_dim = checkpoint.get('input_dim', 384 + 8)  # embedding + metadata
                self.model = MeetingGNN(
                    input_dim=input_dim,
                    hidden_dim=self.hidden_dim,
                    num_layers=self.num_layers,
                    dropout=self.dropout,
                    num_heads=self.num_heads,
                    architecture=self.architecture
                )
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.to(self.device)
                self.model.eval()
                logger.info(f"Loaded GNN model from {self.model_path}")
            except Exception as e:
                logger.warning(f"Failed to load GNN model: {e}. Using heuristic fallback.")
                self.model = None
    
    def predict_graph(self, graph: MeetingGraph) -> MeetingGraph:
        """
        Predict salience and action scores for all nodes in graph.
        Updates node.salience_score and node.action_score in place.
        
        Args:
            graph: MeetingGraph object
            
        Returns:
            Updated MeetingGraph with scores
        """
        if self.model is not None and TORCH_GEOMETRIC_AVAILABLE:
            return self._predict_with_model(graph)
        else:
            return self._predict_with_heuristics(graph)
    
    def _predict_with_model(self, graph: MeetingGraph) -> MeetingGraph:
        """Predict using trained GNN model"""
        # Convert graph to PyTorch Geometric format
        pyg_data = self._graph_to_pyg(graph)
        
        with torch.no_grad():
            salience_scores, action_scores = self.model(pyg_data)
        
        # Update nodes with scores
        salience_scores = salience_scores.cpu().numpy().squeeze()
        action_scores = action_scores.cpu().numpy().squeeze()
        
        for i, node in enumerate(graph.nodes):
            node.salience_score = float(salience_scores[i])
            node.action_score = float(action_scores[i])
        
        logger.debug(f"GNN prediction for {graph.chunk_id}: avg salience={salience_scores.mean():.3f}, avg action={action_scores.mean():.3f}")
        
        return graph
    
    def _predict_with_heuristics(self, graph: MeetingGraph) -> MeetingGraph:
        """
        Heuristic-based scoring (fallback when model not available).
        
        Salience heuristics:
        - Questions get boost
        - Decision keywords get boost
        - Speaker diversity within context gets boost
        - Position in chunk (middle nodes often more important)
        
        Action heuristics:
        - Commitment patterns get high score
        - Request patterns get medium-high score
        - Deadline mentions get boost
        """
        logger.debug(f"Using heuristic scoring for {graph.chunk_id}")
        
        # Get config for heuristic weights
        boost_questions = self.config.get('gnn.heuristic_salience.boost_questions', 0.2)
        boost_decisions = self.config.get('gnn.heuristic_salience.boost_decisions', 0.3)
        boost_diversity = self.config.get('gnn.heuristic_salience.boost_speaker_diversity', 0.1)
        
        commitment_weight = self.config.get('gnn.heuristic_action.commitment_weight', 0.8)
        request_weight = self.config.get('gnn.heuristic_action.request_weight', 0.7)
        deadline_weight = self.config.get('gnn.heuristic_action.deadline_weight', 0.9)
        
        # Decision keywords
        decision_keywords = ['decide', 'decided', 'agree', 'agreed', 'conclusion', 'final', 'approved']
        
        for node in graph.nodes:
            # Salience score
            salience = 0.3  # Base score
            
            # Boost for questions
            if node.metadata_features.get('is_question', 0.0) > 0.5:
                salience += boost_questions
            
            # Boost for decision keywords
            text_lower = node.text.lower()
            if any(kw in text_lower for kw in decision_keywords):
                salience += boost_decisions
            
            # Boost for middle position (U-shaped curve, peak at 0.4-0.6)
            pos = node.position_in_chunk
            if 0.3 <= pos <= 0.7:
                salience += boost_diversity * (1.0 - abs(pos - 0.5) * 2)
            
            # Normalize
            salience = min(salience, 1.0)
            node.salience_score = salience
            
            # Action score
            action = 0.1  # Base score
            
            # Commitment patterns
            if node.metadata_features.get('has_commitment', 0.0) > 0.5:
                action = max(action, commitment_weight)
            
            # Request patterns
            if node.metadata_features.get('has_request', 0.0) > 0.5:
                action = max(action, request_weight)
            
            # Deadline mentions
            if node.metadata_features.get('has_deadline', 0.0) > 0.5:
                action += 0.2
            
            # Modal verbs
            if node.metadata_features.get('has_modal_verbs', 0.0) > 0.5:
                action += 0.1
            
            # Normalize
            action = min(action, 1.0)
            node.action_score = action
        
        return graph
    
    def _graph_to_pyg(self, graph: MeetingGraph) -> 'Data':
        """Convert MeetingGraph to PyTorch Geometric Data object"""
        # Build node feature matrix
        node_features = []
        node_id_to_idx = {node.node_id: i for i, node in enumerate(graph.nodes)}
        
        for node in graph.nodes:
            # Concatenate embedding and metadata features
            emb = node.embedding
            metadata = np.array([node.metadata_features.get(k, 0.0) for k in sorted(node.metadata_features.keys())])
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
                # Add reverse edge for undirected graph
                edge_list.append([tgt_idx, src_idx])
        
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous().to(self.device)
        else:
            # Empty graph - create self loops
            edge_index = torch.tensor([[i, i] for i in range(len(graph.nodes))], dtype=torch.long).t().contiguous().to(self.device)
        
        return Data(x=x, edge_index=edge_index)


def predict_all_graphs(
    chunk_graphs: Dict[str, MeetingGraph],
    config: PipelineConfig
) -> Dict[str, MeetingGraph]:
    """
    Predict salience and action scores for all graphs.
    
    Args:
        chunk_graphs: Dictionary mapping chunk_id to MeetingGraph
        config: Pipeline configuration
        
    Returns:
        Updated dictionary with scored graphs
    """
    predictor = GNNPredictor(config)
    
    for chunk_id, graph in chunk_graphs.items():
        predictor.predict_graph(graph)
    
    logger.info(f"Predicted scores for {len(chunk_graphs)} graphs")
    
    return chunk_graphs
