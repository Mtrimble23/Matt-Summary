"""
Coreference resolution module.
Identifies entity mentions and clusters them for task slot filling and graph edges.
"""

import re
import logging
from typing import List, Dict, Set, Tuple
from collections import defaultdict
from models import Chunk, EncodedNode, PipelineConfig

logger = logging.getLogger(__name__)


class CorefResolver:
    """
    Coreference resolution for meeting transcripts.
    MVP uses heuristic approach; can be replaced with neural coref model.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.enabled = config.get('coreference.enabled', True)
        self.method = config.get('coreference.method', 'heuristic')
        self.chunk_scope = config.get('coreference.chunk_scope', True)
        
        # Pronouns to resolve
        self.pronouns = {
            'he', 'him', 'his', 'she', 'her', 'hers',
            'it', 'its', 'they', 'them', 'their', 'theirs',
            'this', 'that', 'these', 'those'
        }
        
    def resolve_chunk(self, chunk: Chunk, nodes: List[EncodedNode]) -> List[List[str]]:
        """
        Resolve coreferences within a chunk.
        
        Args:
            chunk: Chunk object
            nodes: List of EncodedNode objects in this chunk
            
        Returns:
            List of coreference clusters, where each cluster is a list of node_ids
        """
        if not self.enabled:
            return []
        
        if self.method == 'model':
            return self._resolve_with_model(chunk, nodes)
        else:
            return self._resolve_with_heuristics(chunk, nodes)
    
    def _resolve_with_heuristics(self, chunk: Chunk, nodes: List[EncodedNode]) -> List[List[str]]:
        """
        Heuristic coreference resolution.
        
        Strategy:
        1. Extract named entities (simple capitalized phrases)
        2. Track last mentioned entity per speaker
        3. Resolve pronouns to recent entity mentions
        4. Create clusters based on string matching + proximity
        """
        # Extract mentions
        mentions = self._extract_mentions(nodes)
        
        # Build clusters
        clusters = self._build_clusters(mentions, nodes)
        
        logger.debug(f"Chunk {chunk.chunk_id}: found {len(clusters)} coreference clusters")
        return clusters
    
    def _extract_mentions(self, nodes: List[EncodedNode]) -> List[Dict]:
        """
        Extract entity mentions from nodes.
        
        Returns:
            List of mention dicts with keys: node_id, text, type (entity/pronoun), span
        """
        mentions = []
        
        for node in nodes:
            # Extract named entities (capitalized sequences)
            entity_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
            entities = re.findall(entity_pattern, node.text)
            
            for entity in entities:
                mentions.append({
                    'node_id': node.node_id,
                    'text': entity,
                    'type': 'entity',
                    'speaker': node.speaker,
                    'position': node.position_in_chunk
                })
            
            # Extract pronouns
            words = node.text.lower().split()
            for i, word in enumerate(words):
                # Remove punctuation
                word_clean = re.sub(r'[^\w]', '', word)
                if word_clean in self.pronouns:
                    mentions.append({
                        'node_id': node.node_id,
                        'text': word_clean,
                        'type': 'pronoun',
                        'speaker': node.speaker,
                        'position': node.position_in_chunk,
                        'word_idx': i
                    })
        
        return mentions
    
    def _build_clusters(self, mentions: List[Dict], nodes: List[EncodedNode]) -> List[List[str]]:
        """
        Build coreference clusters from mentions.
        
        Strategy:
        - Group entity mentions by exact string match
        - Resolve pronouns to nearest preceding entity of same speaker
        - Return clusters as lists of node_ids
        """
        # Group entities by normalized text
        entity_clusters = defaultdict(list)
        pronouns = []
        
        for mention in mentions:
            if mention['type'] == 'entity':
                normalized = mention['text'].lower()
                entity_clusters[normalized].append(mention)
            else:
                pronouns.append(mention)
        
        # Resolve pronouns
        for pronoun in pronouns:
            # Find nearest preceding entity mention by same speaker
            resolved_entity = self._resolve_pronoun(pronoun, mentions)
            if resolved_entity:
                # Add pronoun node to entity cluster
                normalized = resolved_entity['text'].lower()
                entity_clusters[normalized].append(pronoun)
        
        # Convert to node_id clusters (deduplicate)
        clusters = []
        for entity_text, cluster_mentions in entity_clusters.items():
            node_ids = list(set(m['node_id'] for m in cluster_mentions))
            if len(node_ids) > 1:  # Only keep clusters with multiple nodes
                clusters.append(node_ids)
        
        return clusters
    
    def _resolve_pronoun(self, pronoun: Dict, all_mentions: List[Dict]) -> Dict:
        """
        Resolve a pronoun to nearest preceding entity mention.
        
        Simple heuristic: look for entity mentioned by same speaker before this pronoun.
        """
        # Filter to entities only
        entities = [m for m in all_mentions if m['type'] == 'entity']
        
        # Find entities before this pronoun by same speaker
        candidates = [
            m for m in entities
            if m['speaker'] == pronoun['speaker'] and m['position'] < pronoun['position']
        ]
        
        if not candidates:
            # Fallback: any entity before this pronoun
            candidates = [m for m in entities if m['position'] < pronoun['position']]
        
        if candidates:
            # Return most recent
            return max(candidates, key=lambda m: m['position'])
        
        return None
    
    def _resolve_with_model(self, chunk: Chunk, nodes: List[EncodedNode]) -> List[List[str]]:
        """
        Model-based coreference resolution.
        Placeholder for neural coref model (e.g., fastcoref, spacy experimental coref).
        """
        logger.warning("Model-based coref not implemented, falling back to heuristics")
        return self._resolve_with_heuristics(chunk, nodes)


def resolve_all_chunks(
    chunks: List[Chunk],
    chunk_nodes: Dict[str, List[EncodedNode]],
    config: PipelineConfig
) -> Dict[str, List[List[str]]]:
    """
    Resolve coreferences for all chunks.
    
    Args:
        chunks: List of Chunk objects
        chunk_nodes: Dictionary mapping chunk_id to node lists
        config: Pipeline configuration
        
    Returns:
        Dictionary mapping chunk_id to coreference clusters
    """
    resolver = CorefResolver(config)
    chunk_coref = {}
    
    for chunk in chunks:
        nodes = chunk_nodes.get(chunk.chunk_id, [])
        clusters = resolver.resolve_chunk(chunk, nodes)
        chunk_coref[chunk.chunk_id] = clusters
    
    total_clusters = sum(len(clusters) for clusters in chunk_coref.values())
    logger.info(f"Resolved coreferences: {total_clusters} clusters across {len(chunks)} chunks")
    
    return chunk_coref
