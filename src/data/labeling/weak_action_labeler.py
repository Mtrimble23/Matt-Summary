"""
Weak supervision for action item labeling.
Uses pattern-based rules to identify commitments, requests, and obligations.
"""

import re
from typing import List, Tuple
import logging

from ..training_format import TrainingMeeting, NodeLabels

logger = logging.getLogger(__name__)


class WeakActionLabeler:
    """
    Label utterances as action items using pattern-based weak supervision.
    Detects commitments, requests, obligations, and scheduling patterns.
    """
    
    # Pattern definitions
    COMMITMENT_PATTERNS = [
        r'\bI will\b',
        r'\bI\'ll\b',
        r'\bI can\b',
        r'\blet me\b',
        r'\bI\'ll make sure\b',
        r'\bI\'ll take care\b',
        r'\bI\'ll handle\b',
        r'\bI\'m going to\b',
        r'\bI\'ll get\b',
    ]
    
    REQUEST_PATTERNS = [
        r'\bcan you\b',
        r'\bcould you\b',
        r'\bwould you\b',
        r'\bplease\b.*\b(do|send|provide|give|prepare|review)\b',
        r'\bneed you to\b',
        r'\bwant you to\b',
        r'\bask you to\b',
    ]
    
    OBLIGATION_PATTERNS = [
        r'\bwe need to\b',
        r'\bwe should\b',
        r'\bwe must\b',
        r'\bwe have to\b',
        r'\bwe\'ll need to\b',
        r'\bneed to\b.*\b(do|complete|finish|prepare)\b',
        r'\bshould\b.*\b(do|complete|finish|prepare)\b',
    ]
    
    SCHEDULING_PATTERNS = [
        r'\blet\'s schedule\b',
        r'\bset up a\b.*\b(meeting|call|session)\b',
        r'\bbook\b.*\b(time|meeting|call)\b',
        r'\borganize\b.*\b(meeting|call|session)\b',
        r'\barrange\b.*\b(meeting|call)\b',
    ]
    
    DEADLINE_PATTERNS = [
        r'\bby\b\s+\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
        r'\bby\b\s+\b(january|february|march|april|may|june|july|august|september|october|november|december)\b',
        r'\bbefore\b\s+\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|the end)\b',
        r'\buntil\b\s+\b(today|tomorrow|next week|next month)\b',
        r'\bdeadline\b',
        r'\bdue\b\s+(date|by|on)',
        r'\bend of\b\s+\b(day|week|month|quarter)\b',
        r'\bEOD\b',
        r'\bEOW\b',
        r'\bnext week\b',
        r'\bnext month\b',
        r'\bthis week\b',
        r'\bthis friday\b',
    ]
    
    ACTION_VERBS = [
        r'\b(send|provide|prepare|review|check|update|create|write|draft|finish|complete|submit|deliver)\b',
    ]
    
    def __init__(
        self,
        commitment_weight: float = 1.0,
        request_weight: float = 0.8,
        obligation_weight: float = 0.9,
        scheduling_weight: float = 0.7,
        deadline_boost: float = 0.3,
        action_verb_boost: float = 0.2,
        threshold: float = 0.6
    ):
        """
        Args:
            commitment_weight: Weight for commitment patterns
            request_weight: Weight for request patterns
            obligation_weight: Weight for obligation patterns
            scheduling_weight: Weight for scheduling patterns
            deadline_boost: Boost when deadline is mentioned
            action_verb_boost: Boost when action verb is present
            threshold: Score threshold for positive label
        """
        self.commitment_weight = commitment_weight
        self.request_weight = request_weight
        self.obligation_weight = obligation_weight
        self.scheduling_weight = scheduling_weight
        self.deadline_boost = deadline_boost
        self.action_verb_boost = action_verb_boost
        self.threshold = threshold
        
        # Compile patterns
        self.commitment_re = [re.compile(p, re.IGNORECASE) for p in self.COMMITMENT_PATTERNS]
        self.request_re = [re.compile(p, re.IGNORECASE) for p in self.REQUEST_PATTERNS]
        self.obligation_re = [re.compile(p, re.IGNORECASE) for p in self.OBLIGATION_PATTERNS]
        self.scheduling_re = [re.compile(p, re.IGNORECASE) for p in self.SCHEDULING_PATTERNS]
        self.deadline_re = [re.compile(p, re.IGNORECASE) for p in self.DEADLINE_PATTERNS]
        self.action_verb_re = [re.compile(p, re.IGNORECASE) for p in self.ACTION_VERBS]
    
    def compute_action_score(self, text: str) -> float:
        """
        Compute action score for a single utterance.
        Returns score in [0, 1] range.
        """
        score = 0.0
        
        # Check commitment patterns
        if any(pattern.search(text) for pattern in self.commitment_re):
            score += self.commitment_weight
        
        # Check request patterns
        if any(pattern.search(text) for pattern in self.request_re):
            score += self.request_weight
        
        # Check obligation patterns
        if any(pattern.search(text) for pattern in self.obligation_re):
            score += self.obligation_weight
        
        # Check scheduling patterns
        if any(pattern.search(text) for pattern in self.scheduling_re):
            score += self.scheduling_weight
        
        # Boost if deadline mentioned
        if any(pattern.search(text) for pattern in self.deadline_re):
            score += self.deadline_boost
        
        # Boost if action verb present
        if any(pattern.search(text) for pattern in self.action_verb_re):
            score += self.action_verb_boost
        
        # Normalize to [0, 1]
        max_possible = (self.commitment_weight + self.request_weight + 
                       self.obligation_weight + self.scheduling_weight +
                       self.deadline_boost + self.action_verb_boost)
        score = min(score / max_possible, 1.0)
        
        return score
    
    def label_utterances(
        self,
        utterances: List[str]
    ) -> Tuple[List[int], List[float]]:
        """
        Label utterances for action items.
        
        Returns:
            labels: Binary labels (0/1)
            scores: Continuous scores [0, 1]
        """
        scores = [self.compute_action_score(utt) for utt in utterances]
        labels = [1 if score >= self.threshold else 0 for score in scores]
        
        return labels, scores
    
    def label_meeting(self, meeting: TrainingMeeting) -> NodeLabels:
        """
        Label a meeting's utterances for action items.
        
        Args:
            meeting: TrainingMeeting
        
        Returns:
            NodeLabels with action annotations
        """
        utterance_texts = [u.text for u in meeting.utterances]
        labels, scores = self.label_utterances(utterance_texts)
        
        logger.info(f"{meeting.meeting_id}: {sum(labels)}/{len(labels)} action items")
        
        # Preserve salience labels if they exist
        salience = meeting.node_labels.salience if meeting.node_labels else [0] * len(utterance_texts)
        salience_scores = meeting.node_labels.salience_scores if meeting.node_labels else None
        
        return NodeLabels(
            salience=salience,
            action=labels,
            salience_scores=salience_scores,
            action_scores=scores
        )
    
    def label_dataset(self, meetings: List[TrainingMeeting]) -> List[TrainingMeeting]:
        """
        Label all meetings in a dataset for action items.
        Updates meeting.node_labels in place.
        
        Returns:
            meetings with node_labels populated
        """
        logger.info(f"Labeling {len(meetings)} meetings for action items...")
        
        for meeting in meetings:
            if not meeting.node_labels:
                meeting.node_labels = self.label_meeting(meeting)
            else:
                # Update action labels only
                labels = self.label_meeting(meeting)
                meeting.node_labels.action = labels.action
                meeting.node_labels.action_scores = labels.action_scores
        
        # Statistics
        total_utts = sum(len(m.utterances) for m in meetings)
        total_actions = sum(sum(m.node_labels.action) for m in meetings)
        logger.info(f"Action labeling complete: {total_actions}/{total_utts} actions ({100*total_actions/total_utts:.1f}%)")
        
        return meetings


def label_with_both(meetings: List[TrainingMeeting]) -> List[TrainingMeeting]:
    """
    Convenience function to label meetings with both salience and action labels.
    
    Args:
        meetings: List of TrainingMeeting objects with reference_summary_sentences
    
    Returns:
        meetings with node_labels populated
    """
    from .salience_alignment import SalienceLabeler
    
    # Label salience
    salience_labeler = SalienceLabeler()
    meetings = salience_labeler.label_dataset(meetings)
    
    # Label actions
    action_labeler = WeakActionLabeler()
    meetings = action_labeler.label_dataset(meetings)
    
    return meetings
