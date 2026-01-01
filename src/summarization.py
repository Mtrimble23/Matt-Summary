"""
Summarization module for generating chunk summaries using salience scores.
"""

import logging
from typing import List, Dict
import numpy as np
from models import MeetingGraph, ChunkSummary, PipelineConfig

logger = logging.getLogger(__name__)

# Optional transformers import
try:
    from transformers import pipeline, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    logger.warning("Transformers not available. Summarization will use extractive-only fallback.")
    TRANSFORMERS_AVAILABLE = False


class ChunkSummarizer:
    """
    Generates summaries for individual chunks using salience-scored nodes.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.summarizer_type = config.get('summarization.summarizer_type', 'transformers')
        self.model_name = config.get('summarization.model_name', 'facebook/bart-large-cnn')
        self.max_length = config.get('summarization.max_length', 150)
        self.min_length = config.get('summarization.min_length', 30)
        self.extract_top_p = config.get('summarization.extract_top_p', 0.3)
        self.extract_max_tokens = config.get('summarization.extract_max_tokens', 800)
        
        self.summarizer = None
        self.tokenizer = None
        
        if TRANSFORMERS_AVAILABLE and self.summarizer_type == 'transformers':
            self._load_summarizer()
    
    def _load_summarizer(self):
        """Load pretrained summarization model"""
        try:
            logger.info(f"Loading summarization model: {self.model_name}")
            self.summarizer = pipeline('summarization', model=self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            logger.info("Summarization model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load summarization model: {e}. Using extractive fallback.")
            self.summarizer = None
    
    def summarize_chunk(self, graph: MeetingGraph) -> ChunkSummary:
        """
        Generate summary for a chunk using salience scores.
        
        Args:
            graph: MeetingGraph with scored nodes
            
        Returns:
            ChunkSummary object
        """
        # Select salient nodes
        salient_nodes = self._select_salient_nodes(graph)
        
        # Extract text in order
        extractive_text = self._build_extractive_text(salient_nodes)
        
        # Generate abstractive summary if model available
        if self.summarizer is not None:
            summary_text = self._generate_abstractive(extractive_text)
        else:
            summary_text = self._generate_extractive_bullets(salient_nodes)
        
        # Extract key points, decisions, issues
        key_points = self._extract_key_points(salient_nodes)
        decisions = self._extract_decisions(salient_nodes)
        issues = self._extract_issues(salient_nodes)
        
        return ChunkSummary(
            chunk_id=graph.chunk_id,
            summary_text=summary_text,
            key_points=key_points,
            decisions=decisions,
            issues=issues,
            salient_node_ids=[n.node_id for n in salient_nodes]
        )
    
    def _select_salient_nodes(self, graph: MeetingGraph) -> List:
        """Select top salient nodes based on scores"""
        # Sort nodes by salience score
        scored_nodes = [(node, node.salience_score or 0.0) for node in graph.nodes]
        scored_nodes.sort(key=lambda x: x[1], reverse=True)
        
        # Select top-p or until token budget
        selected = []
        token_count = 0
        top_k = max(1, int(len(graph.nodes) * self.extract_top_p))
        
        for node, score in scored_nodes[:top_k]:
            node_tokens = len(node.text.split())
            if token_count + node_tokens > self.extract_max_tokens:
                break
            selected.append(node)
            token_count += node_tokens
        
        # Re-sort by position to maintain order
        selected.sort(key=lambda n: n.position_in_chunk)
        
        logger.debug(f"Selected {len(selected)} salient nodes ({token_count} tokens) from {len(graph.nodes)}")
        return selected
    
    def _build_extractive_text(self, nodes: List) -> str:
        """Build extractive text from selected nodes"""
        texts = []
        for node in nodes:
            texts.append(node.text)
        return " ".join(texts)
    
    def _generate_abstractive(self, text: str) -> str:
        """Generate abstractive summary using transformer model"""
        if not text.strip():
            return "No salient content found."
        
        try:
            # Truncate if too long
            tokens = self.tokenizer(text, truncation=True, max_length=1024, return_tensors='pt')
            input_length = tokens['input_ids'].shape[1]
            
            if input_length < 50:  # Too short to summarize
                return text
            
            summary = self.summarizer(
                text,
                max_length=self.max_length,
                min_length=self.min_length,
                do_sample=False
            )
            return summary[0]['summary_text']
        except Exception as e:
            logger.warning(f"Abstractive summarization failed: {e}. Using extractive fallback.")
            return self._truncate_text(text, self.max_length * 5)  # Rough token estimate
    
    def _generate_extractive_bullets(self, nodes: List) -> str:
        """Generate bullet-point summary from nodes"""
        bullets = []
        for node in nodes[:5]:  # Top 5 salient nodes
            text = node.text.strip()
            if len(text) > 100:
                text = text[:97] + "..."
            bullets.append(f"• {text}")
        return "\n".join(bullets)
    
    def _extract_key_points(self, nodes: List) -> List[str]:
        """Extract key points as bullet list"""
        points = []
        for node in nodes[:5]:
            text = node.text.strip()
            if len(text) > 80:
                text = text[:77] + "..."
            points.append(text)
        return points
    
    def _extract_decisions(self, nodes: List) -> List[str]:
        """Extract decision-related nodes"""
        decision_keywords = ['decide', 'decided', 'agree', 'agreed', 'conclusion', 'final', 'approved', 'let\'s']
        decisions = []
        
        for node in nodes:
            text_lower = node.text.lower()
            if any(kw in text_lower for kw in decision_keywords):
                decisions.append(node.text.strip())
        
        return decisions[:3]  # Top 3
    
    def _extract_issues(self, nodes: List) -> List[str]:
        """Extract issue-related nodes"""
        issue_keywords = ['problem', 'issue', 'concern', 'risk', 'blocker', 'challenge', 'unclear', 'question']
        issues = []
        
        for node in nodes:
            text_lower = node.text.lower()
            if any(kw in text_lower for kw in issue_keywords):
                issues.append(node.text.strip())
        
        return issues[:3]  # Top 3
    
    def _truncate_text(self, text: str, max_words: int) -> str:
        """Truncate text to max words"""
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words]) + "..."


def summarize_all_chunks(
    chunk_graphs: Dict[str, MeetingGraph],
    config: PipelineConfig
) -> Dict[str, ChunkSummary]:
    """
    Generate summaries for all chunks.
    
    Args:
        chunk_graphs: Dictionary mapping chunk_id to MeetingGraph
        config: Pipeline configuration
        
    Returns:
        Dictionary mapping chunk_id to ChunkSummary
    """
    summarizer = ChunkSummarizer(config)
    chunk_summaries = {}
    
    for chunk_id, graph in chunk_graphs.items():
        summary = summarizer.summarize_chunk(graph)
        chunk_summaries[chunk_id] = summary
    
    logger.info(f"Generated summaries for {len(chunk_summaries)} chunks")
    
    return chunk_summaries
