"""
Encoding module for computing embeddings and metadata features for nodes.
Supports both utterance-level and EDU-level nodes.
"""

import numpy as np
import logging
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from models import (
    Chunk, EDU, EncodedNode, NodeType, Utterance, PipelineConfig
)

logger = logging.getLogger(__name__)


class NodeEncoder:
    """
    Encodes nodes (utterances or EDUs) with embeddings and metadata features.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.node_type = NodeType(config.get('chunking.node_type', 'utterance'))
        
        # Load embedding model
        model_name = config.get('encoding.embedding_model', 'sentence-transformers/all-MiniLM-L6-v2')
        logger.info(f"Loading encoding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = config.get('encoding.embedding_dim', 384)
        
        # Feature extraction config
        self.modal_verbs = set(config.get('encoding.modal_verbs', []))
        self.commitment_patterns = config.get('encoding.commitment_patterns', [])
        self.request_patterns = config.get('encoding.request_patterns', [])
        self.deadline_patterns = config.get('encoding.deadline_patterns', [])
        
    def encode_chunk(self, chunk: Chunk, edus: List[EDU]) -> List[EncodedNode]:
        """
        Encode all nodes in a chunk.
        
        Args:
            chunk: Chunk object
            edus: List of EDUs in this chunk (may be empty if node_type is utterance)
            
        Returns:
            List of EncodedNode objects
        """
        if self.node_type == NodeType.UTTERANCE:
            return self._encode_utterances(chunk, edus)
        else:
            return self._encode_edus(chunk, edus)
    
    def _encode_utterances(self, chunk: Chunk, edus: List[EDU]) -> List[EncodedNode]:
        """Encode chunk as utterance-level nodes"""
        nodes = []
        
        # Get texts
        texts = [u.text for u in chunk.utterances]
        
        # Compute embeddings
        logger.debug(f"Computing embeddings for {len(texts)} utterances in {chunk.chunk_id}")
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        
        # If EDUs available, aggregate their embeddings for better representation
        if edus:
            embeddings = self._aggregate_edu_embeddings(chunk, edus, embeddings)
        
        # Encode each utterance
        for i, (utt, emb) in enumerate(zip(chunk.utterances, embeddings)):
            position = i / max(len(chunk.utterances) - 1, 1)
            
            metadata_features = self._extract_metadata_features(utt.text, len(utt.text.split()), position)
            
            node = EncodedNode(
                node_id=f"{chunk.chunk_id}_{utt.utt_id}",
                node_type=NodeType.UTTERANCE,
                text=utt.text,
                embedding=emb,
                metadata_features=metadata_features,
                chunk_id=chunk.chunk_id,
                utt_ids=[utt.utt_id],
                speaker=utt.speaker,
                position_in_chunk=position
            )
            nodes.append(node)
        
        return nodes
    
    def _encode_edus(self, chunk: Chunk, edus: List[EDU]) -> List[EncodedNode]:
        """Encode chunk as EDU-level nodes"""
        if not edus:
            logger.warning(f"No EDUs provided for chunk {chunk.chunk_id}, cannot encode")
            return []
        
        nodes = []
        
        # Get texts
        texts = [edu.text for edu in edus]
        
        # Compute embeddings
        logger.debug(f"Computing embeddings for {len(texts)} EDUs in {chunk.chunk_id}")
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        
        # Encode each EDU
        for i, (edu, emb) in enumerate(zip(edus, embeddings)):
            position = i / max(len(edus) - 1, 1)
            
            metadata_features = self._extract_metadata_features(edu.text, len(edu.text.split()), position)
            
            node = EncodedNode(
                node_id=edu.edu_id,
                node_type=NodeType.EDU,
                text=edu.text,
                embedding=emb,
                metadata_features=metadata_features,
                chunk_id=chunk.chunk_id,
                utt_ids=[edu.utt_id],
                speaker=edu.speaker,
                position_in_chunk=position
            )
            nodes.append(node)
        
        return nodes
    
    def _aggregate_edu_embeddings(
        self,
        chunk: Chunk,
        edus: List[EDU],
        utterance_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Aggregate EDU embeddings within each utterance for richer utterance representation.
        Uses mean pooling of EDU embeddings.
        """
        # Build mapping from utt_id to EDUs
        utt_to_edus = {}
        for edu in edus:
            if edu.utt_id not in utt_to_edus:
                utt_to_edus[edu.utt_id] = []
            utt_to_edus[edu.utt_id].append(edu)
        
        # Get EDU texts and compute embeddings
        edu_texts = [edu.text for edu in edus]
        edu_embeddings = self.embedding_model.encode(edu_texts, convert_to_numpy=True, show_progress_bar=False)
        
        # Map EDU embeddings back
        edu_idx = 0
        edu_emb_map = {}
        for edu in edus:
            edu_emb_map[edu.edu_id] = edu_embeddings[edu_idx]
            edu_idx += 1
        
        # Aggregate for each utterance
        aggregated = []
        for utt in chunk.utterances:
            if utt.utt_id in utt_to_edus:
                # Mean pool EDU embeddings
                utt_edu_embs = [edu_emb_map[edu.edu_id] for edu in utt_to_edus[utt.utt_id]]
                agg_emb = np.mean(utt_edu_embs, axis=0)
                aggregated.append(agg_emb)
            else:
                # Fall back to utterance embedding
                idx = chunk.utterances.index(utt)
                aggregated.append(utterance_embeddings[idx])
        
        return np.array(aggregated)
    
    def _extract_metadata_features(self, text: str, length: int, position: float) -> Dict[str, float]:
        """
        Extract metadata features from text.
        
        Returns:
            Dictionary of normalized feature values (0-1 range)
        """
        text_lower = text.lower()
        
        features = {
            'position_in_chunk': position,
            'length_normalized': min(length / 100.0, 1.0),  # Normalize to ~100 tokens max
            'has_modal_verbs': float(any(modal in text_lower for modal in self.modal_verbs)),
            'has_commitment': float(any(pattern.lower() in text_lower for pattern in self.commitment_patterns)),
            'has_request': float(any(pattern.lower() in text_lower for pattern in self.request_patterns)),
            'has_deadline': float(any(pattern.lower() in text_lower for pattern in self.deadline_patterns)),
            'is_question': float(text.strip().endswith('?')),
            'starts_with_capital': float(text and text[0].isupper()),
        }
        
        return features


def encode_all_chunks(
    chunks: List[Chunk],
    chunk_edus: Dict[str, List[EDU]],
    config: PipelineConfig
) -> Dict[str, List[EncodedNode]]:
    """
    Encode all chunks into node representations.
    
    Args:
        chunks: List of Chunk objects
        chunk_edus: Dictionary mapping chunk_id to EDU lists
        config: Pipeline configuration
        
    Returns:
        Dictionary mapping chunk_id to list of EncodedNode objects
    """
    encoder = NodeEncoder(config)
    chunk_nodes = {}
    
    for chunk in chunks:
        edus = chunk_edus.get(chunk.chunk_id, [])
        nodes = encoder.encode_chunk(chunk, edus)
        chunk_nodes[chunk.chunk_id] = nodes
    
    total_nodes = sum(len(nodes) for nodes in chunk_nodes.values())
    logger.info(f"Encoded {len(chunks)} chunks into {total_nodes} total nodes")
    
    return chunk_nodes
