"""
QMSum dataset adapter.
Converts QMSum to unified training format.

Official repository: https://github.com/Yale-LILY/QMSum
"""

import json
from pathlib import Path
from typing import List, Optional
import logging

from ..training_format import TrainingMeeting, TrainingUtterance, QuerySummary, write_jsonl

logger = logging.getLogger(__name__)


class QMSumAdapter:
    """Adapter for QMSum dataset"""
    
    def __init__(self, raw_dir: str):
        """
        Args:
            raw_dir: Path to QMSum repository (data/ subdirectory)
        """
        self.raw_dir = Path(raw_dir)
        # QMSum structure: QMSum/data/ALL/jsonl/
        self.data_dir = self._find_data_dir()
    
    def _find_data_dir(self) -> Optional[Path]:
        """Find QMSum data directory"""
        candidates = [
            self.raw_dir / 'QMSum' / 'data' / 'ALL' / 'jsonl',
            self.raw_dir / 'data' / 'ALL' / 'jsonl',
            self.raw_dir / 'ALL' / 'jsonl',
        ]
        for path in candidates:
            if path.exists():
                return path
        return None
    
    def parse_meeting(self, qmsum_data: dict) -> Optional[TrainingMeeting]:
        """
        Parse QMSum JSON entry to training format.
        
        QMSum format:
        {
            "topic_list": [...],
            "general_query_list": [...],
            "specific_query_list": [...],
            "meeting_transcripts": [
                {
                    "speaker": "...",
                    "content": "...",
                    ...
                }
            ]
        }
        """
        meeting_id = qmsum_data.get('filename', 'unknown')
        
        # Parse utterances
        utterances = []
        transcripts = qmsum_data.get('meeting_transcripts', [])
        
        for i, turn in enumerate(transcripts):
            speaker = turn.get('speaker', 'Unknown')
            text = turn.get('content', '')
            
            # QMSum doesn't have precise timestamps, use sequence order
            start = float(i)
            end = float(i + 1)
            
            utterances.append(TrainingUtterance(
                utt_id=f"{meeting_id}_{i:04d}",
                speaker=speaker,
                text=text,
                start=start,
                end=end
            ))
        
        # Parse queries and summaries
        queries = []
        
        # General queries
        general_queries = qmsum_data.get('general_query_list', [])
        for q_data in general_queries:
            query_text = q_data.get('query', '')
            answer = q_data.get('answer', '')
            if query_text and answer:
                queries.append(QuerySummary(
                    query=query_text,
                    summary=answer,
                    relevant_turns=q_data.get('relevant_text_span', [])
                ))
        
        # Specific queries
        specific_queries = qmsum_data.get('specific_query_list', [])
        for q_data in specific_queries:
            query_text = q_data.get('query', '')
            answer = q_data.get('answer', '')
            if query_text and answer:
                queries.append(QuerySummary(
                    query=query_text,
                    summary=answer,
                    relevant_turns=q_data.get('relevant_text_span', [])
                ))
        
        # Create generic summary from general queries if available
        generic_summary = None
        if general_queries:
            # Combine general query answers as overall summary
            answers = [q.get('answer', '') for q in general_queries if q.get('answer')]
            if answers:
                generic_summary = ' '.join(answers)
        
        metadata = {
            'num_speakers': len(set(u.speaker for u in utterances)),
            'num_utterances': len(utterances),
            'num_queries': len(queries),
            'domain': qmsum_data.get('domain', 'unknown')
        }
        
        return TrainingMeeting(
            dataset='qmsum',
            meeting_id=meeting_id,
            utterances=utterances,
            metadata=metadata,
            reference_summary=generic_summary,
            queries=queries
        )
    
    def convert_split(self, split_file: Path) -> List[TrainingMeeting]:
        """Convert a QMSum split file (train/val/test.jsonl)"""
        meetings = []
        
        if not split_file.exists():
            logger.warning(f"Split file not found: {split_file}")
            return meetings
        
        with open(split_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                    meeting = self.parse_meeting(data)
                    if meeting:
                        meetings.append(meeting)
                except Exception as e:
                    logger.error(f"Error parsing line {line_num} in {split_file}: {e}")
        
        return meetings
    
    def convert_all(self, output_dir: str):
        """Convert all QMSum splits and save to JSONL"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.data_dir:
            logger.error("QMSum data directory not found")
            logger.error(f"Expected structure: {self.raw_dir}/QMSum/data/ALL/jsonl/")
            return
        
        logger.info(f"Converting QMSum dataset from {self.data_dir}")
        
        # Convert each split
        splits = {
            'train': self.data_dir / 'train.jsonl',
            'dev': self.data_dir / 'val.jsonl',  # QMSum uses 'val' not 'dev'
            'test': self.data_dir / 'test.jsonl'
        }
        
        for split_name, split_file in splits.items():
            meetings = self.convert_split(split_file)
            
            if meetings:
                output_file = output_dir / f'{split_name}.jsonl'
                write_jsonl(meetings, str(output_file))
                logger.info(f"✓ {split_name}: {len(meetings)} meetings -> {output_file}")
            else:
                logger.warning(f"✗ {split_name}: No meetings found")
        
        logger.info(f"QMSum conversion complete. Output: {output_dir}")


def convert_qmsum(raw_dir: str, output_dir: str):
    """Convenience function to convert QMSum dataset"""
    adapter = QMSumAdapter(raw_dir)
    adapter.convert_all(output_dir)
