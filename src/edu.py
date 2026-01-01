"""
EDU (Elementary Discourse Unit) Segmentation module.
Segments utterances into clause-like units for fine-grained analysis.
"""

import re
import logging
from typing import List
from models import Chunk, EDU, Utterance, PipelineConfig

logger = logging.getLogger(__name__)


class EDUSegmenter:
    """
    Segments utterances into EDUs (Elementary Discourse Units).
    MVP uses heuristic rules; can be replaced with trained model.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.method = config.get('edu.method', 'heuristic')
        self.min_edu_tokens = config.get('edu.min_edu_tokens', 3)
        self.conjunctions = set(config.get('edu.conjunctions', []))
        self.subordinators = set(config.get('edu.subordinators', []))
        
        # Regex patterns for clause boundaries
        self._build_patterns()
        
    def _build_patterns(self):
        """Build regex patterns for clause splitting"""
        # Coordinating conjunctions with comma
        coord_pattern = r',\s+(?:' + '|'.join(re.escape(c) for c in self.conjunctions) + r')\s+'
        self.coord_re = re.compile(coord_pattern, re.IGNORECASE)
        
        # Subordinating conjunctions
        subord_pattern = r'\s+(?:' + '|'.join(re.escape(s) for s in self.subordinators) + r')\s+'
        self.subord_re = re.compile(subord_pattern, re.IGNORECASE)
        
        # Semicolon/colon splits
        self.punctuation_re = re.compile(r'[;:]')
        
    def segment_chunk(self, chunk: Chunk) -> List[EDU]:
        """
        Segment all utterances in a chunk into EDUs.
        
        Args:
            chunk: Chunk object containing utterances
            
        Returns:
            List of EDU objects
        """
        edus = []
        edu_counter = 0
        
        for utt in chunk.utterances:
            utt_edus = self._segment_utterance(utt, chunk.chunk_id, edu_counter)
            edus.extend(utt_edus)
            edu_counter += len(utt_edus)
        
        logger.debug(f"Chunk {chunk.chunk_id}: segmented {len(chunk.utterances)} utterances into {len(edus)} EDUs")
        return edus
    
    def _segment_utterance(self, utterance: Utterance, chunk_id: str, start_edu_idx: int) -> List[EDU]:
        """Segment a single utterance into EDUs"""
        
        if self.method == 'model':
            return self._segment_with_model(utterance, chunk_id, start_edu_idx)
        else:
            return self._segment_with_heuristics(utterance, chunk_id, start_edu_idx)
    
    def _segment_with_heuristics(self, utterance: Utterance, chunk_id: str, start_edu_idx: int) -> List[EDU]:
        """
        Heuristic-based EDU segmentation.
        Split on:
        1. Sentence boundaries (periods, question marks, exclamation points)
        2. Coordinating conjunctions with commas
        3. Subordinating conjunctions
        4. Semicolons and colons
        """
        text = utterance.text
        
        # First split by sentences
        sentences = self._split_sentences(text)
        
        edus = []
        char_offset = 0
        
        for sent in sentences:
            # Find sentence position in original text
            sent_start = text.find(sent, char_offset)
            if sent_start == -1:
                sent_start = char_offset
            
            # Further split sentence into clauses
            clauses = self._split_into_clauses(sent)
            
            clause_offset = sent_start
            for clause in clauses:
                clause = clause.strip()
                if not clause or len(clause.split()) < self.min_edu_tokens:
                    clause_offset += len(clause)
                    continue
                
                # Find clause position
                clause_start = text.find(clause, clause_offset)
                if clause_start == -1:
                    clause_start = clause_offset
                clause_end = clause_start + len(clause)
                
                edu_id = f"{chunk_id}_{utterance.utt_id}_edu_{len(edus)}"
                edu = EDU(
                    edu_id=edu_id,
                    chunk_id=chunk_id,
                    utt_id=utterance.utt_id,
                    speaker=utterance.speaker,
                    text=clause,
                    start_char=clause_start,
                    end_char=clause_end,
                    position_in_utterance=len(edus)
                )
                edus.append(edu)
                
                clause_offset = clause_end
            
            char_offset = sent_start + len(sent)
        
        # Fallback: if no EDUs created, treat entire utterance as one EDU
        if not edus:
            edu_id = f"{chunk_id}_{utterance.utt_id}_edu_0"
            edus.append(EDU(
                edu_id=edu_id,
                chunk_id=chunk_id,
                utt_id=utterance.utt_id,
                speaker=utterance.speaker,
                text=text.strip(),
                start_char=0,
                end_char=len(text),
                position_in_utterance=0
            ))
        
        return edus
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitter (can use nltk.sent_tokenize for better results)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s for s in sentences if s.strip()]
    
    def _split_into_clauses(self, sentence: str) -> List[str]:
        """Split sentence into clauses based on conjunctions and punctuation"""
        # Try splitting on various boundaries
        clauses = [sentence]
        
        # Split on semicolons and colons
        clauses = self._split_by_pattern(clauses, self.punctuation_re)
        
        # Split on coordinating conjunctions with comma
        clauses = self._split_by_pattern(clauses, self.coord_re)
        
        # Split on subordinating conjunctions (keep conjunction with second clause)
        clauses = self._split_by_pattern(clauses, self.subord_re, keep_delimiter=True)
        
        return clauses
    
    def _split_by_pattern(self, texts: List[str], pattern: re.Pattern, keep_delimiter: bool = False) -> List[str]:
        """Split list of texts by regex pattern"""
        result = []
        for text in texts:
            parts = pattern.split(text)
            if keep_delimiter:
                # Re-attach delimiters
                matches = pattern.findall(text)
                new_parts = []
                for i, part in enumerate(parts):
                    if i > 0 and i - 1 < len(matches):
                        new_parts.append(matches[i-1] + part)
                    elif i == 0:
                        new_parts.append(part)
                result.extend(new_parts)
            else:
                result.extend(parts)
        return result
    
    def _segment_with_model(self, utterance: Utterance, chunk_id: str, start_edu_idx: int) -> List[EDU]:
        """
        Model-based EDU segmentation (placeholder for trained model).
        For production, integrate a trained discourse segmenter.
        """
        # Placeholder: would call a trained model here
        logger.warning("Model-based EDU segmentation not implemented, falling back to heuristics")
        return self._segment_with_heuristics(utterance, chunk_id, start_edu_idx)


def segment_all_chunks(chunks: List[Chunk], config: PipelineConfig) -> dict[str, List[EDU]]:
    """
    Segment all chunks into EDUs.
    
    Args:
        chunks: List of Chunk objects
        config: Pipeline configuration
        
    Returns:
        Dictionary mapping chunk_id to list of EDUs
    """
    segmenter = EDUSegmenter(config)
    chunk_edus = {}
    
    for chunk in chunks:
        edus = segmenter.segment_chunk(chunk)
        chunk_edus[chunk.chunk_id] = edus
    
    total_edus = sum(len(edus) for edus in chunk_edus.values())
    logger.info(f"Segmented {len(chunks)} chunks into {total_edus} total EDUs")
    
    return chunk_edus
