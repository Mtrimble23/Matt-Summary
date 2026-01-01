"""
Action extraction module for extracting structured tasks from high action-score nodes.
"""

import re
import logging
from typing import List, Dict, Optional
from datetime import datetime
from models import MeetingGraph, ActionItem, TaskStatus, PipelineConfig

logger = logging.getLogger(__name__)

# Optional dateparser import
try:
    import dateparser
    DATEPARSER_AVAILABLE = True
except ImportError:
    logger.warning("dateparser not available. Due date extraction will be limited.")
    DATEPARSER_AVAILABLE = False


class ActionExtractor:
    """
    Extracts structured action items from meeting graphs using action scores.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.method = config.get('action_extraction.method', 'hybrid')
        self.confidence_threshold = config.get('action_extraction.confidence_threshold', 0.5)
        self.extract_owner = config.get('action_extraction.extract_owner', True)
        self.extract_due_date = config.get('action_extraction.extract_due_date', True)
        self.use_coref = config.get('action_extraction.use_coref_for_resolution', True)
        self.context_window = config.get('action_extraction.context_window', 2)
        
        # Patterns
        self.commitment_patterns = [
            r'\b(?:I will|I\'ll|we will|we\'ll|I can|let me|I\'m going to)\b',
            r'\b(?:I\'m|we\'re) (?:planning|preparing) to\b',
        ]
        
        self.request_patterns = [
            r'\b(?:can you|could you|would you|please|need you to|you should|you need to)\b',
        ]
        
        self.task_verbs = [
            'send', 'email', 'call', 'schedule', 'create', 'update', 'review',
            'prepare', 'draft', 'finalize', 'check', 'follow up', 'reach out',
            'coordinate', 'organize', 'set up', 'share', 'present'
        ]
        
    def extract_from_chunk(self, graph: MeetingGraph) -> List[ActionItem]:
        """
        Extract action items from a chunk graph.
        
        Args:
            graph: MeetingGraph with action scores
            
        Returns:
            List of ActionItem objects
        """
        # Select candidate nodes (high action score)
        candidates = self._select_action_candidates(graph)
        
        # Extract tasks from candidates with context
        tasks = []
        task_id_counter = 0
        
        for node_idx, node in candidates:
            # Get context (adjacent nodes)
            context_nodes = self._get_context_nodes(graph, node_idx)
            
            # Extract task from node + context
            extracted_tasks = self._extract_tasks_from_node(node, context_nodes, graph)
            
            for task_data in extracted_tasks:
                task_id = f"{graph.chunk_id}_task_{task_id_counter:03d}"
                task_id_counter += 1
                
                # Build ActionItem
                task = ActionItem(
                    task_id=task_id,
                    task_text_canonical=task_data['text'],
                    owner=task_data.get('owner'),
                    due_date=task_data.get('due_date'),
                    status=task_data.get('status', TaskStatus.PROPOSED),
                    confidence=task_data.get('confidence', 0.5),
                    source={
                        'chunk_id': graph.chunk_id,
                        'node_ids': [node.node_id],
                        'utt_ids': node.utt_ids,
                        'speaker': node.speaker
                    }
                )
                tasks.append(task)
        
        logger.debug(f"Extracted {len(tasks)} action items from {graph.chunk_id}")
        return tasks
    
    def _select_action_candidates(self, graph: MeetingGraph) -> List[tuple]:
        """
        Select nodes with high action scores.
        
        Returns:
            List of (node_index, node) tuples
        """
        candidates = []
        # Temporarily lowered from 0.6 to 0.45 to work with undertrained model
        # TODO: Retrain model with better data to get scores > 0.6
        action_threshold = self.config.get('gnn.action_threshold', 0.45)
        
        for i, node in enumerate(graph.nodes):
            action_score = node.action_score or 0.0
            if action_score >= action_threshold:
                candidates.append((i, node))
        
        return candidates
    
    def _get_context_nodes(self, graph: MeetingGraph, node_idx: int) -> List:
        """Get surrounding nodes for context"""
        start_idx = max(0, node_idx - self.context_window)
        end_idx = min(len(graph.nodes), node_idx + self.context_window + 1)
        return graph.nodes[start_idx:end_idx]
    
    def _extract_tasks_from_node(self, node, context_nodes: List, graph: MeetingGraph) -> List[Dict]:
        """
        Extract task information from node + context.
        
        Returns:
            List of task dictionaries with keys: text, owner, due_date, status, confidence
        """
        tasks = []
        text = node.text
        text_lower = text.lower()
        
        # Check for commitment or request pattern
        is_commitment = any(re.search(p, text, re.IGNORECASE) for p in self.commitment_patterns)
        is_request = any(re.search(p, text, re.IGNORECASE) for p in self.request_patterns)
        
        if not (is_commitment or is_request):
            # Check for task verbs
            has_task_verb = any(verb in text_lower for verb in self.task_verbs)
            if not has_task_verb:
                return tasks
        
        # Extract task text
        task_text = self._normalize_task_text(text)
        
        # Extract owner
        owner = None
        if self.extract_owner:
            if is_commitment:
                owner = node.speaker  # "I will..." means speaker is owner
            elif is_request:
                # "Can you..." - owner is likely someone mentioned or next speaker in context
                owner = self._extract_request_target(text, context_nodes)
        
        # Extract due date
        due_date = None
        if self.extract_due_date:
            # Check node and context for date mentions
            full_context = " ".join([n.text for n in context_nodes])
            due_date = self._extract_due_date(full_context)
        
        # Determine status
        status = TaskStatus.ASSIGNED if owner else TaskStatus.PROPOSED
        if is_commitment and owner == node.speaker:
            status = TaskStatus.CONFIRMED
        
        # Confidence based on patterns and metadata
        confidence = self._compute_confidence(node, is_commitment, is_request, owner, due_date)
        
        tasks.append({
            'text': task_text,
            'owner': owner,
            'due_date': due_date,
            'status': status,
            'confidence': confidence
        })
        
        return tasks
    
    def _normalize_task_text(self, text: str) -> str:
        """Normalize task text to canonical form"""
        # Remove filler words
        text = re.sub(r'\b(um|uh|like|you know)\b', '', text, flags=re.IGNORECASE)
        
        # Remove leading commitment patterns to get core task
        text = re.sub(r'^(I will|I\'ll|we will|we\'ll|can you|could you|please)\s+', '', text, flags=re.IGNORECASE)
        
        # Trim and capitalize
        text = text.strip()
        if text and not text[0].isupper():
            text = text[0].upper() + text[1:]
        
        return text
    
    def _extract_request_target(self, text: str, context_nodes: List) -> Optional[str]:
        """Extract who the request is directed to"""
        # Look for names after "can you" / "could you"
        match = re.search(r'(?:can|could|would)\s+(\w+)\s+', text, re.IGNORECASE)
        if match:
            target = match.group(1)
            if target.lower() not in ['you', 'someone', 'anybody']:
                return target.capitalize()
        
        # Check if next speaker in context responds (implies they're the target)
        if context_nodes and len(context_nodes) > 1:
            for node in context_nodes[1:]:
                if node.speaker != context_nodes[0].speaker:
                    return node.speaker
        
        return None
    
    def _extract_due_date(self, text: str) -> Optional[str]:
        """Extract due date from text"""
        # Common patterns
        patterns = [
            r'by\s+(\w+\s+\d+)',  # "by Friday"
            r'(?:by|before)\s+(?:end of|EOD|EOW|EOM)',
            r'(?:by|before)\s+(\d{1,2}/\d{1,2})',  # "by 12/25"
            r'deadline\s+(?:is\s+)?(\w+)',
            r'due\s+(\w+\s+\d+)?',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(0)
                
                # Try to parse with dateparser if available
                if DATEPARSER_AVAILABLE:
                    try:
                        parsed_date = dateparser.parse(date_str, settings={'PREFER_DATES_FROM': 'future'})
                        if parsed_date:
                            return parsed_date.strftime('%Y-%m-%d')
                    except:
                        pass
                
                # Return raw string if can't parse
                return date_str
        
        return None
    
    def _compute_confidence(
        self,
        node,
        is_commitment: bool,
        is_request: bool,
        owner: Optional[str],
        due_date: Optional[str]
    ) -> float:
        """Compute confidence score for extracted task"""
        confidence = node.action_score or 0.5
        
        # Boost for strong patterns
        if is_commitment:
            confidence += 0.2
        elif is_request:
            confidence += 0.1
        
        # Boost for having owner and due date
        if owner:
            confidence += 0.1
        if due_date:
            confidence += 0.1
        
        return min(confidence, 1.0)


def extract_all_actions(
    chunk_graphs: Dict[str, MeetingGraph],
    config: PipelineConfig
) -> Dict[str, List[ActionItem]]:
    """
    Extract action items from all chunks.
    
    Args:
        chunk_graphs: Dictionary mapping chunk_id to MeetingGraph
        config: Pipeline configuration
        
    Returns:
        Dictionary mapping chunk_id to list of ActionItem objects
    """
    extractor = ActionExtractor(config)
    chunk_actions = {}
    
    for chunk_id, graph in chunk_graphs.items():
        actions = extractor.extract_from_chunk(graph)
        chunk_actions[chunk_id] = actions
    
    total_actions = sum(len(actions) for actions in chunk_actions.values())
    logger.info(f"Extracted {total_actions} action items from {len(chunk_graphs)} chunks")
    
    return chunk_actions
