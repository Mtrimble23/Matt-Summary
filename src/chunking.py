"""
Chunking module implementing linear concept-based segmentation.
Uses topical drift detection + pause detection + boundary cues.
"""

import numpy as np
import logging
from typing import List, Optional, Tuple
from sentence_transformers import SentenceTransformer
from models import Utterance, MeetingTranscript, Chunk, PipelineConfig

logger = logging.getLogger(__name__)


class ConceptChunker:
    """
    Linear concept chunking using unsupervised topical drift detection.
    Maintains running centroid and splits on similarity drops, pauses, or cues.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.chunk_max_tokens = config.get('chunking.chunk_max_tokens', 2000)
        self.chunk_min_utterances = config.get('chunking.chunk_min_utterances', 4)
        self.drift_threshold = config.get('chunking.drift_similarity_threshold', 0.75)
        self.smoothing_n = config.get('chunking.smoothing_n', 2)
        self.pause_threshold = config.get('chunking.pause_threshold_seconds', 10.0)
        self.boundary_cues = set(config.get('chunking.boundary_cues', []))
        
        # Load embedding model
        model_name = config.get('chunking.embedding_model', 'sentence-transformers/all-MiniLM-L6-v2')
        logger.info(f"Loading embedding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        
        self.low_similarity_streak = 0  # Track consecutive low-similarity utterances
        
    def chunk(self, transcript: MeetingTranscript) -> List[Chunk]:
        """
        Chunk the transcript into coherent concept segments.
        
        Args:
            transcript: Preprocessed MeetingTranscript
            
        Returns:
            List of Chunk objects
        """
        if not transcript.utterances:
            logger.warning(f"Empty transcript {transcript.meeting_id}, returning empty chunk list")
            return []
        
        logger.info(f"Chunking transcript {transcript.meeting_id} with {len(transcript.utterances)} utterances")
        
        # Compute embeddings for all utterances
        utterance_texts = [u.text for u in transcript.utterances]
        logger.info("Computing utterance embeddings...")
        embeddings = self.embedding_model.encode(utterance_texts, convert_to_numpy=True, show_progress_bar=False)
        
        chunks = []
        current_chunk_utts = []
        current_chunk_embeddings = []
        chunk_idx = 0
        
        for i, (utt, emb) in enumerate(zip(transcript.utterances, embeddings)):
            # Check boundary conditions
            should_split = self._should_split_chunk(
                current_chunk_utts,
                current_chunk_embeddings,
                utt,
                emb,
                i
            )
            
            if should_split and len(current_chunk_utts) >= self.chunk_min_utterances:
                # Finalize current chunk
                chunk = self._finalize_chunk(chunk_idx, current_chunk_utts, current_chunk_embeddings)
                chunks.append(chunk)
                logger.debug(f"Chunk {chunk.chunk_id} finalized: {chunk.num_utterances()} utterances, boundary at utt {i}")
                
                # Start new chunk
                chunk_idx += 1
                current_chunk_utts = []
                current_chunk_embeddings = []
                self.low_similarity_streak = 0
            
            # Add utterance to current chunk
            current_chunk_utts.append(utt)
            current_chunk_embeddings.append(emb)
            
            # Check if chunk exceeds max tokens - force split
            if self._count_tokens(current_chunk_utts) > self.chunk_max_tokens:
                # Split at best boundary point within chunk
                split_idx = self._find_best_split_point(current_chunk_utts, current_chunk_embeddings)
                
                # Create chunk with utterances up to split point
                chunk = self._finalize_chunk(chunk_idx, current_chunk_utts[:split_idx], current_chunk_embeddings[:split_idx])
                chunks.append(chunk)
                logger.debug(f"Chunk {chunk.chunk_id} finalized (token limit): {chunk.num_utterances()} utterances, split at {split_idx}")
                
                # Continue with remaining utterances
                chunk_idx += 1
                current_chunk_utts = current_chunk_utts[split_idx:]
                current_chunk_embeddings = current_chunk_embeddings[split_idx:]
                self.low_similarity_streak = 0
        
        # Finalize last chunk
        if current_chunk_utts:
            chunk = self._finalize_chunk(chunk_idx, current_chunk_utts, current_chunk_embeddings)
            chunks.append(chunk)
            logger.debug(f"Final chunk {chunk.chunk_id}: {chunk.num_utterances()} utterances")
        
        logger.info(f"Chunking complete: {len(chunks)} chunks created")
        return chunks
    
    def _should_split_chunk(
        self,
        current_utts: List[Utterance],
        current_embeddings: List[np.ndarray],
        new_utt: Utterance,
        new_emb: np.ndarray,
        utt_idx: int
    ) -> bool:
        """Determine if we should split before adding new_utt"""
        
        # Don't split if chunk too small
        if len(current_utts) < self.chunk_min_utterances:
            return False
        
        # Check for boundary cues
        if self._has_boundary_cue(new_utt.text):
            logger.debug(f"Boundary cue detected at utt {utt_idx}: {new_utt.text[:50]}")
            return True
        
        # Check for long pause
        if current_utts and new_utt.start_time is not None and current_utts[-1].end_time is not None:
            pause = new_utt.start_time - current_utts[-1].end_time
            if pause >= self.pause_threshold:
                logger.debug(f"Long pause ({pause:.1f}s) detected at utt {utt_idx}")
                return True
        
        # Check for topical drift
        if current_embeddings:
            # Compute centroid of current chunk
            centroid = np.mean(current_embeddings, axis=0)
            
            # Compute similarity to new utterance
            similarity = self._cosine_similarity(centroid, new_emb)
            
            if similarity < self.drift_threshold:
                self.low_similarity_streak += 1
                if self.low_similarity_streak >= self.smoothing_n:
                    logger.debug(f"Topical drift detected at utt {utt_idx}: similarity={similarity:.3f} (threshold={self.drift_threshold})")
                    return True
            else:
                self.low_similarity_streak = 0
        
        return False
    
    def _has_boundary_cue(self, text: str) -> bool:
        """Check if text contains boundary cue phrases"""
        text_lower = text.lower()
        for cue in self.boundary_cues:
            if cue in text_lower:
                return True
        return False
    
    def _count_tokens(self, utterances: List[Utterance]) -> int:
        """Rough token count (whitespace split approximation)"""
        total = sum(len(u.text.split()) for u in utterances)
        return total
    
    def _find_best_split_point(self, utterances: List[Utterance], embeddings: List[np.ndarray]) -> int:
        """
        Find best split point within chunk based on lowest local similarity.
        Returns index where to split (utterances[:idx] go to current chunk).
        """
        if len(utterances) <= self.chunk_min_utterances:
            return self.chunk_min_utterances
        
        # Compute pairwise similarities between consecutive utterances
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i+1])
            similarities.append(sim)
        
        # Find minimum similarity point (but respect min_utterances)
        min_idx = self.chunk_min_utterances - 1
        min_sim = float('inf')
        
        for i in range(self.chunk_min_utterances - 1, len(similarities)):
            if similarities[i] < min_sim:
                min_sim = similarities[i]
                min_idx = i
        
        # Split after min_idx (so utterances[0:min_idx+1] go to chunk)
        return min_idx + 1
    
    def _finalize_chunk(self, chunk_idx: int, utterances: List[Utterance], embeddings: List[np.ndarray]) -> Chunk:
        """Create Chunk object from utterances"""
        chunk_id = f"chunk_{chunk_idx:03d}"
        
        # Compute topic centroid
        centroid = np.mean(embeddings, axis=0) if embeddings else None
        
        # Extract time range
        start_time = utterances[0].start_time if utterances[0].start_time is not None else None
        end_time = utterances[-1].end_time if utterances[-1].end_time is not None else None
        
        return Chunk(
            chunk_id=chunk_id,
            utterances=utterances,
            start_time=start_time,
            end_time=end_time,
            topic_centroid=centroid,
            metadata={
                'num_utterances': len(utterances),
                'num_tokens': self._count_tokens(utterances),
                'speakers': list(set(u.speaker for u in utterances))
            }
        )
    
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
