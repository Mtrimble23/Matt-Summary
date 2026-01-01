"""
Preprocessing module for meeting transcripts.
Normalizes, cleans, and prepares utterances for downstream processing.
"""

import re
import logging
from typing import List, Dict
from models import Utterance, MeetingTranscript, PipelineConfig

logger = logging.getLogger(__name__)


class Preprocessor:
    """Preprocesses meeting transcripts"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.normalize_whitespace = config.get('preprocessing.normalize_whitespace', True)
        self.remove_fillers = config.get('preprocessing.remove_fillers', False)
        self.fix_punctuation = config.get('preprocessing.fix_punctuation', False)
        self.standardize_speakers = config.get('preprocessing.standardize_speakers', True)
        
        # Filler words to remove
        self.fillers = {'um', 'uh', 'uhm', 'hmm', 'mm', 'mhm', 'er', 'ah'}
        
    def preprocess(self, transcript: MeetingTranscript) -> MeetingTranscript:
        """
        Preprocess the meeting transcript.
        
        Args:
            transcript: Input MeetingTranscript
            
        Returns:
            Cleaned MeetingTranscript with preserved utterance IDs
        """
        logger.info(f"Preprocessing transcript {transcript.meeting_id} with {len(transcript.utterances)} utterances")
        
        # Map unique speakers to standardized names
        speaker_map = self._create_speaker_map(transcript.utterances) if self.standardize_speakers else {}
        
        cleaned_utterances = []
        for utt in transcript.utterances:
            cleaned_utt = self._preprocess_utterance(utt, speaker_map)
            cleaned_utterances.append(cleaned_utt)
            
        logger.info(f"Preprocessing complete. {len(cleaned_utterances)} utterances cleaned.")
        
        return MeetingTranscript(
            meeting_id=transcript.meeting_id,
            utterances=cleaned_utterances,
            metadata=transcript.metadata
        )
    
    def _create_speaker_map(self, utterances: List[Utterance]) -> Dict[str, str]:
        """Create mapping from original speaker names to standardized names"""
        unique_speakers = sorted(set(u.speaker for u in utterances))
        speaker_map = {speaker: f"Speaker_{i+1}" for i, speaker in enumerate(unique_speakers)}
        logger.debug(f"Speaker mapping: {speaker_map}")
        return speaker_map
    
    def _preprocess_utterance(self, utterance: Utterance, speaker_map: Dict[str, str]) -> Utterance:
        """Preprocess a single utterance"""
        text = utterance.text
        
        # Normalize whitespace
        if self.normalize_whitespace:
            text = self._normalize_whitespace(text)
        
        # Remove filler words
        if self.remove_fillers:
            text = self._remove_fillers(text)
        
        # Fix punctuation (basic heuristic)
        if self.fix_punctuation:
            text = self._fix_punctuation(text)
        
        # Standardize speaker
        speaker = speaker_map.get(utterance.speaker, utterance.speaker) if speaker_map else utterance.speaker
        
        return Utterance(
            utt_id=utterance.utt_id,
            speaker=speaker,
            text=text.strip(),
            start_time=utterance.start_time,
            end_time=utterance.end_time
        )
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace: collapse multiple spaces, remove leading/trailing"""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _remove_fillers(self, text: str) -> str:
        """Remove common filler words"""
        words = text.split()
        filtered_words = [w for w in words if w.lower() not in self.fillers]
        return ' '.join(filtered_words)
    
    def _fix_punctuation(self, text: str) -> str:
        """
        Basic punctuation restoration heuristic.
        For production, consider using a dedicated model like punctuator2.
        """
        # Ensure sentence ends with punctuation
        if text and not text[-1] in '.!?':
            text = text + '.'
        
        # Capitalize first letter
        if text:
            text = text[0].upper() + text[1:]
        
        # Add periods after common patterns
        text = re.sub(r'\b(yes|no|okay|ok|sure|right)\s+', r'\1. ', text, flags=re.IGNORECASE)
        
        return text


def load_transcript_from_json(data: Dict) -> MeetingTranscript:
    """
    Load MeetingTranscript from JSON/dict format.
    
    Expected format:
    {
        "meeting_id": "...",
        "utterances": [
            {"utt_id": "...", "speaker": "...", "text": "...", "start_time": ..., "end_time": ...},
            ...
        ]
    }
    """
    utterances = []
    for utt_data in data.get('utterances', []):
        utterances.append(Utterance(
            utt_id=utt_data['utt_id'],
            speaker=utt_data['speaker'],
            text=utt_data['text'],
            start_time=utt_data.get('start_time'),
            end_time=utt_data.get('end_time')
        ))
    
    return MeetingTranscript(
        meeting_id=data['meeting_id'],
        utterances=utterances,
        metadata=data.get('metadata', {})
    )


def load_transcript_from_jsonl(file_path: str) -> MeetingTranscript:
    """
    Load MeetingTranscript from JSONL file.
    Each line is an utterance with meeting_id.
    """
    import json
    
    utterances = []
    meeting_id = None
    
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line.strip())
            if meeting_id is None:
                meeting_id = data.get('meeting_id', 'unknown')
            
            utterances.append(Utterance(
                utt_id=data['utt_id'],
                speaker=data['speaker'],
                text=data['text'],
                start_time=data.get('start_time'),
                end_time=data.get('end_time')
            ))
    
    return MeetingTranscript(
        meeting_id=meeting_id or 'unknown',
        utterances=utterances
    )
