"""
Graph construction module.
Builds meeting graphs with multiple edge types: adjacency, speaker, semantic, coreference.
"""

import numpy as np
import logging
from typing import List, Dict, Set
from models import (
    Chunk, EncodedNode, GraphEdge, MeetingGraph, PipelineConfig
)

logger = logging.getLogger(__name__)


class GraphBuilder:
    """
    Constructs meeting graphs from encoded nodes.
    Supports multiple edge types for rich relational structure.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.add_adjacency = config.get('graph.add_adjacency_edges', True)
        self.add_speaker = config.get('graph.add_speaker_edges', True)
        self.add_semantic = config.get('graph.add_semantic_edges', True)
        self.semantic_top_k = config.get('graph.semantic_top_k', 5)
        self.semantic_threshold = config.get('graph.semantic_threshold', 0.65)
        self.add_coref = config.get('graph.add_coref_edges', True)
        self.edge_weights = config.get('graph.edge_weights', True)
        
    def build_graph(
        self,
        chunk: Chunk,
        nodes: List[EncodedNode],
        coref_clusters: List[List[str]]
    ) -> MeetingGraph:
        """
        Build graph for a chunk.
        
        Args:
            chunk: Chunk object
            nodes: List of EncodedNode objects
            coref_clusters: List of coreference clusters (lists of node_ids)
            
        Returns:
            MeetingGraph object
        """
        edges = []
        
        # Create node_id index for quick lookup
        node_map = {node.node_id: i for i, node in enumerate(nodes)}
        
        # Add adjacency edges (sequential connections)
        if self.add_adjacency:
            adjacency_edges = self._create_adjacency_edges(nodes)
            edges.extend(adjacency_edges)
            logger.debug(f"Added {len(adjacency_edges)} adjacency edges")
        
        # Add speaker edges (same speaker connections)
        if self.add_speaker:
            speaker_edges = self._create_speaker_edges(nodes)
            edges.extend(speaker_edges)
            logger.debug(f"Added {len(speaker_edges)} speaker edges")
        
        # Add semantic similarity edges
        if self.add_semantic:
            semantic_edges = self._create_semantic_edges(nodes)
            edges.extend(semantic_edges)
            logger.debug(f"Added {len(semantic_edges)} semantic edges")
        
        # Add coreference edges
        if self.add_coref and coref_clusters:
            coref_edges = self._create_coref_edges(coref_clusters)
            edges.extend(coref_edges)
            logger.debug(f"Added {len(coref_edges)} coreference edges")
        
        graph = MeetingGraph(
            chunk_id=chunk.chunk_id,
            nodes=nodes,
            edges=edges,
            coref_clusters=coref_clusters,
            metadata={
                'num_nodes': len(nodes),
                'num_edges': len(edges),
                'edge_types': self._count_edge_types(edges)
            }
        )
        
        logger.debug(f"Built graph for {chunk.chunk_id}: {len(nodes)} nodes, {len(edges)} edges")
        return graph
    
    def _create_adjacency_edges(self, nodes: List[EncodedNode]) -> List[GraphEdge]:
        """Create edges between consecutive nodes"""
        edges = []
        for i in range(len(nodes) - 1):
            edges.append(GraphEdge(
                source_id=nodes[i].node_id,
                target_id=nodes[i+1].node_id,
                edge_type='adjacency',
                weight=1.0
            ))
        return edges
    
    def _create_speaker_edges(self, nodes: List[EncodedNode]) -> List[GraphEdge]:
        """Create edges between nodes from the same speaker"""
        edges = []
        
        # Group nodes by speaker
        speaker_nodes = {}
        for node in nodes:
            if node.speaker not in speaker_nodes:
                speaker_nodes[node.speaker] = []
            speaker_nodes[node.speaker].append(node)
        
        # Connect nodes by same speaker (within reasonable distance)
        max_distance = 10  # Don't connect nodes too far apart
        for speaker, speaker_node_list in speaker_nodes.items():
            for i in range(len(speaker_node_list)):
                for j in range(i + 1, min(i + max_distance, len(speaker_node_list))):
                    edges.append(GraphEdge(
                        source_id=speaker_node_list[i].node_id,
                        target_id=speaker_node_list[j].node_id,
                        edge_type='speaker',
                        weight=1.0
                    ))
        
        return edges
    
    def _create_semantic_edges(self, nodes: List[EncodedNode]) -> List[GraphEdge]:
        """Create edges based on semantic similarity (KNN graph)"""
        if len(nodes) <= 1:
            return []
        
        edges = []
        
        # Extract embeddings
        embeddings = np.array([node.embedding for node in nodes])
        
        # Compute pairwise similarities
        # Using cosine similarity: sim = dot(a, b) / (||a|| * ||b||)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embs = embeddings / (norms + 1e-10)
        similarity_matrix = np.dot(normalized_embs, normalized_embs.T)
        
        # For each node, connect to top-K most similar nodes (excluding self)
        for i, node in enumerate(nodes):
            # Get similarities for this node
            sims = similarity_matrix[i]
            
            # Mask out self and already-adjacent nodes (to avoid redundancy)
            sims[i] = -1  # Exclude self
            
            # Find top-K
            top_k_indices = np.argsort(sims)[::-1][:self.semantic_top_k]
            
            for j in top_k_indices:
                if sims[j] >= self.semantic_threshold:
                    weight = float(sims[j]) if self.edge_weights else 1.0
                    edges.append(GraphEdge(
                        source_id=nodes[i].node_id,
                        target_id=nodes[j].node_id,
                        edge_type='semantic',
                        weight=weight
                    ))
        
        return edges
    
    def _create_coref_edges(self, coref_clusters: List[List[str]]) -> List[GraphEdge]:
        """Create edges between nodes in the same coreference cluster"""
        edges = []
        
        for cluster in coref_clusters:
            # Create edges between all pairs in cluster
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    edges.append(GraphEdge(
                        source_id=cluster[i],
                        target_id=cluster[j],
                        edge_type='coref',
                        weight=1.0
                    ))
        
        return edges
    
    def _count_edge_types(self, edges: List[GraphEdge]) -> Dict[str, int]:
        """Count edges by type"""
        counts = {}
        for edge in edges:
            counts[edge.edge_type] = counts.get(edge.edge_type, 0) + 1
        return counts


def build_all_graphs(
    chunks: List[Chunk],
    chunk_nodes: Dict[str, List[EncodedNode]],
    chunk_coref: Dict[str, List[List[str]]],
    config: PipelineConfig
) -> Dict[str, MeetingGraph]:
    """
    Build graphs for all chunks.
    
    Args:
        chunks: List of Chunk objects
        chunk_nodes: Dictionary mapping chunk_id to node lists
        chunk_coref: Dictionary mapping chunk_id to coref clusters
        config: Pipeline configuration
        
    Returns:
        Dictionary mapping chunk_id to MeetingGraph objects
    """
    builder = GraphBuilder(config)
    chunk_graphs = {}
    
    for chunk in chunks:
        nodes = chunk_nodes.get(chunk.chunk_id, [])
        coref = chunk_coref.get(chunk.chunk_id, [])
        
        if not nodes:
            logger.warning(f"No nodes for chunk {chunk.chunk_id}, skipping graph construction")
            continue
        
        graph = builder.build_graph(chunk, nodes, coref)
        chunk_graphs[chunk.chunk_id] = graph
    
    total_nodes = sum(len(g.nodes) for g in chunk_graphs.values())
    total_edges = sum(len(g.edges) for g in chunk_graphs.values())
    logger.info(f"Built {len(chunk_graphs)} graphs: {total_nodes} total nodes, {total_edges} total edges")
    
    return chunk_graphs
