"""
Salience labeling through alignment with reference summaries.
Derives binary labels for which utterances/EDUs are summary-worthy.
"""

import numpy as np
from typing import List, Tuple
import logging
from sentence_transformers import SentenceTransformer

from ..training_format import TrainingMeeting, NodeLabels

logger = logging.getLogger(__name__)


class SalienceLabeler:
    """
    Label utterances as salient (summary-worthy) by aligning with reference summary.
    Uses embedding similarity and/or ROUGE overlap.
    """
    
    def __init__(
        self,
        embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2',
        similarity_threshold: float = 0.7,
        rouge_threshold: float = 0.3,
        use_embeddings: bool = True,
        use_rouge: bool = True
    ):
        """
        Args:
            embedding_model: Model for computing embeddings
            similarity_threshold: Minimum cosine similarity to mark as salient
            rouge_threshold: Minimum ROUGE-L F1 to mark as salient
            use_embeddings: Use embedding-based matching
            use_rouge: Use ROUGE-based matching
        """
        self.similarity_threshold = similarity_threshold
        self.rouge_threshold = rouge_threshold
        self.use_embeddings = use_embeddings
        self.use_rouge = use_rouge
        
        if self.use_embeddings:
            logger.info(f"Loading embedding model: {embedding_model}")
            self.model = SentenceTransformer(embedding_model)
        else:
            self.model = None
    
    def compute_rouge_l(self, hypothesis: str, reference: str) -> float:
        """
        Compute ROUGE-L F1 score between two texts.
        Simple implementation using longest common subsequence.
        """
        def lcs_length(s1: List[str], s2: List[str]) -> int:
            """Longest common subsequence length"""
            m, n = len(s1), len(s2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if s1[i-1] == s2[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])
            
            return dp[m][n]
        
        # Tokenize
        hyp_tokens = hypothesis.lower().split()
        ref_tokens = reference.lower().split()
        
        if not hyp_tokens or not ref_tokens:
            return 0.0
        
        lcs_len = lcs_length(hyp_tokens, ref_tokens)
        
        # Compute precision, recall, F1
        precision = lcs_len / len(hyp_tokens) if hyp_tokens else 0
        recall = lcs_len / len(ref_tokens) if ref_tokens else 0
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    def label_by_embeddings(
        self,
        utterances: List[str],
        summary_sentences: List[str]
    ) -> Tuple[List[int], List[float]]:
        """
        Label utterances using embedding similarity.
        Returns binary labels and continuous scores.
        """
        if not self.model:
            return [0] * len(utterances), [0.0] * len(utterances)
        
        # Encode all texts
        utt_embeddings = self.model.encode(utterances, convert_to_numpy=True)
        summ_embeddings = self.model.encode(summary_sentences, convert_to_numpy=True)
        
        # Normalize embeddings
        utt_embeddings = utt_embeddings / (np.linalg.norm(utt_embeddings, axis=1, keepdims=True) + 1e-10)
        summ_embeddings = summ_embeddings / (np.linalg.norm(summ_embeddings, axis=1, keepdims=True) + 1e-10)
        
        # Compute similarity matrix: [num_utterances, num_summary_sentences]
        similarity = np.dot(utt_embeddings, summ_embeddings.T)
        
        # For each utterance, get max similarity to any summary sentence
        max_similarities = np.max(similarity, axis=1)
        
        # Binary labels
        labels = (max_similarities >= self.similarity_threshold).astype(int).tolist()
        scores = max_similarities.tolist()
        
        return labels, scores
    
    def label_by_rouge(
        self,
        utterances: List[str],
        summary_sentences: List[str]
    ) -> Tuple[List[int], List[float]]:
        """
        Label utterances using ROUGE-L overlap.
        Returns binary labels and continuous scores.
        """
        labels = []
        scores = []
        
        for utt in utterances:
            # Compute ROUGE-L with each summary sentence
            rouge_scores = [self.compute_rouge_l(utt, summ) for summ in summary_sentences]
            max_rouge = max(rouge_scores) if rouge_scores else 0.0
            
            labels.append(1 if max_rouge >= self.rouge_threshold else 0)
            scores.append(max_rouge)
        
        return labels, scores
    
    def label_meeting(self, meeting: TrainingMeeting) -> NodeLabels:
        """
        Label a meeting's utterances for salience.
        
        Args:
            meeting: TrainingMeeting with reference_summary_sentences
        
        Returns:
            NodeLabels with salience annotations
        """
        utterance_texts = [u.text for u in meeting.utterances]
        summary_sentences = meeting.reference_summary_sentences
        
        if not summary_sentences:
            # No reference summary - all zeros
            logger.warning(f"No reference summary for {meeting.meeting_id}")
            return NodeLabels(
                salience=[0] * len(utterance_texts),
                action=[0] * len(utterance_texts)
            )
        
        # Combine embedding and ROUGE approaches
        emb_labels, emb_scores = [], []
        rouge_labels, rouge_scores = [], []
        
        if self.use_embeddings:
            emb_labels, emb_scores = self.label_by_embeddings(utterance_texts, summary_sentences)
        
        if self.use_rouge:
            rouge_labels, rouge_scores = self.label_by_rouge(utterance_texts, summary_sentences)
        
        # Combine labels (OR logic: positive if either method marks it)
        if self.use_embeddings and self.use_rouge:
            labels = [max(e, r) for e, r in zip(emb_labels, rouge_labels)]
            scores = [max(e, r) for e, r in zip(emb_scores, rouge_scores)]
        elif self.use_embeddings:
            labels = emb_labels
            scores = emb_scores
        else:
            labels = rouge_labels
            scores = rouge_scores
        
        logger.info(f"{meeting.meeting_id}: {sum(labels)}/{len(labels)} salient utterances")
        
        return NodeLabels(
            salience=labels,
            action=[0] * len(utterance_texts),  # Will be filled by action labeler
            salience_scores=scores
        )
    
    def label_dataset(self, meetings: List[TrainingMeeting]) -> List[TrainingMeeting]:
        """
        Label all meetings in a dataset.
        Updates meeting.node_labels in place.
        
        Returns:
            meetings with node_labels populated
        """
        logger.info(f"Labeling {len(meetings)} meetings for salience...")
        
        for meeting in meetings:
            if not meeting.node_labels:
                meeting.node_labels = self.label_meeting(meeting)
            else:
                # Update salience labels only
                labels = self.label_meeting(meeting)
                meeting.node_labels.salience = labels.salience
                meeting.node_labels.salience_scores = labels.salience_scores
        
        # Statistics
        total_utts = sum(len(m.utterances) for m in meetings)
        total_salient = sum(sum(m.node_labels.salience) for m in meetings)
        logger.info(f"Salience labeling complete: {total_salient}/{total_utts} salient ({100*total_salient/total_utts:.1f}%)")
        
        return meetings
