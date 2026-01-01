"""
ICSI Meeting Corpus adapter.
Converts ICSI transcripts to unified training format.

⚠️  GATED DATASET - Requires LDC membership
Transcripts: https://catalog.ldc.upenn.edu/LDC2004T04
"""

import re
from pathlib import Path
from typing import List, Optional, Dict
import logging

from ..training_format import TrainingMeeting, TrainingUtterance, write_jsonl

logger = logging.getLogger(__name__)


class ICSIAdapter:
    """Adapter for ICSI Meeting Corpus"""
    
    # ICSI test set (commonly used in literature)
    TEST_MEETINGS = [
        'Bmr001', 'Bmr003', 'Bmr005', 'Bmr009', 'Bmr013', 'Bmr016', 'Bmr018', 'Bmr019',
        'Bro003', 'Bro004', 'Bro005', 'Bro007', 'Bro008', 'Bro010', 'Bro011', 'Bro012'
    ]
    
    def __init__(self, raw_dir: str):
        """
        Args:
            raw_dir: Path to ICSI corpus directory
        """
        self.raw_dir = Path(raw_dir)
        self.transcripts_dir = self._find_transcripts_dir()
    
    def _find_transcripts_dir(self) -> Optional[Path]:
        """Find ICSI transcripts directory"""
        candidates = [
            self.raw_dir / 'transcripts',
            self.raw_dir / 'data' / 'transcripts',
            self.raw_dir,
        ]
        for path in candidates:
            if path.exists() and list(path.glob('*.mrt')):
                return path
        return None
    
    def parse_mrt_transcript(self, mrt_file: Path) -> List[TrainingUtterance]:
        """
        Parse ICSI .mrt (Meeting Recorder Transcription) file.
        
        ICSI MRT format (simplified):
        <Turn Speaker="me013" StartTime="0.00" EndTime="3.45">
            <Sync time="0.00"/>
            Some text here
            <Sync time="1.50"/>
            More text
        </Turn>
        """
        utterances = []
        
        try:
            content = mrt_file.read_text(encoding='utf-8', errors='ignore')
            
            # Extract turns using regex (XML parsing can fail on malformed ICSI files)
            turn_pattern = r'<Turn\s+Speaker="([^"]+)"\s+StartTime="([^"]+)"\s+EndTime="([^"]+)"[^>]*>(.*?)</Turn>'
            turns = re.finditer(turn_pattern, content, re.DOTALL | re.IGNORECASE)
            
            utt_counter = 0
            meeting_id = mrt_file.stem
            
            for turn_match in turns:
                speaker = turn_match.group(1)
                start_time = float(turn_match.group(2))
                end_time = float(turn_match.group(3))
                turn_content = turn_match.group(4)
                
                # Remove XML tags and clean text
                text = re.sub(r'<[^>]+>', '', turn_content)
                text = re.sub(r'\s+', ' ', text).strip()
                
                if text:
                    utterances.append(TrainingUtterance(
                        utt_id=f"{meeting_id}_{utt_counter:04d}",
                        speaker=speaker,
                        text=text,
                        start=start_time,
                        end=end_time
                    ))
                    utt_counter += 1
        
        except Exception as e:
            logger.error(f"Error parsing {mrt_file}: {e}")
        
        return utterances
    
    def convert_meeting(self, mrt_file: Path) -> Optional[TrainingMeeting]:
        """Convert single ICSI meeting to training format"""
        meeting_id = mrt_file.stem
        utterances = self.parse_mrt_transcript(mrt_file)
        
        if not utterances:
            return None
        
        metadata = {
            'duration_minutes': (utterances[-1].end - utterances[0].start) / 60.0,
            'num_speakers': len(set(u.speaker for u in utterances)),
            'num_utterances': len(utterances)
        }
        
        # Note: ICSI summaries are limited; we don't have abstractive summaries for all meetings
        # Some meetings have extractive summaries in separate files
        
        return TrainingMeeting(
            dataset='icsi',
            meeting_id=meeting_id,
            utterances=utterances,
            metadata=metadata
        )
    
    def convert_all(self, output_dir: str):
        """Convert all ICSI meetings and save to JSONL"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.transcripts_dir:
            logger.error("ICSI transcripts directory not found")
            logger.error(f"Expected .mrt files in {self.raw_dir}/transcripts/")
            logger.error("Download from: https://catalog.ldc.upenn.edu/LDC2004T04")
            return
        
        # Get all .mrt files
        mrt_files = list(self.transcripts_dir.glob('*.mrt'))
        
        if not mrt_files:
            logger.error("No .mrt transcript files found")
            return
        
        logger.info(f"Converting {len(mrt_files)} ICSI meetings...")
        
        train_meetings = []
        test_meetings = []
        
        for mrt_file in mrt_files:
            meeting = self.convert_meeting(mrt_file)
            if meeting:
                # Split into train/test
                if meeting.meeting_id in self.TEST_MEETINGS:
                    test_meetings.append(meeting)
                else:
                    train_meetings.append(meeting)
                logger.info(f"✓ Converted {meeting.meeting_id}")
            else:
                logger.warning(f"✗ Failed to convert {mrt_file.name}")
        
        # Write JSONL files
        write_jsonl(train_meetings, str(output_dir / 'train.jsonl'))
        write_jsonl(test_meetings, str(output_dir / 'test.jsonl'))
        
        logger.info(f"ICSI conversion complete:")
        logger.info(f"  Train: {len(train_meetings)} meetings")
        logger.info(f"  Test: {len(test_meetings)} meetings")
        logger.info(f"  Output: {output_dir}")


def convert_icsi(raw_dir: str, output_dir: str):
    """Convenience function to convert ICSI corpus"""
    adapter = ICSIAdapter(raw_dir)
    adapter.convert_all(output_dir)
