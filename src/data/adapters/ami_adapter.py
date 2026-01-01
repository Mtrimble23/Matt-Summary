"""
AMI Meeting Corpus adapter.
Converts AMI corpus to unified training format.

Official download: https://groups.inf.ed.ac.uk/ami/download/
OpenSLR mirror: https://www.openslr.org/16/
"""

import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Optional
import logging

from ..training_format import TrainingMeeting, TrainingUtterance, write_jsonl

logger = logging.getLogger(__name__)


class AMIAdapter:
    """Adapter for AMI Meeting Corpus"""
    
    # Official AMI train/dev/test splits
    # Based on AMI corpus documentation
    TRAIN_MEETINGS = [
        'ES2002', 'ES2005', 'ES2006', 'ES2007', 'ES2008', 'ES2009', 'ES2010',
        'ES2012', 'ES2013', 'ES2015', 'ES2016', 'IS1000', 'IS1001', 'IS1002',
        'IS1003', 'IS1004', 'IS1005', 'IS1006', 'IS1007', 'TS3005', 'TS3008',
        'TS3009', 'TS3010', 'TS3011', 'TS3012'
    ]
    
    DEV_MEETINGS = [
        'ES2003', 'ES2011', 'IS1008', 'TS3004', 'TS3006'
    ]
    
    TEST_MEETINGS = [
        'ES2004', 'ES2014', 'IS1009', 'TS3003', 'TS3007'
    ]
    
    def __init__(self, raw_dir: str):
        """
        Args:
            raw_dir: Path to raw AMI corpus directory
        """
        self.raw_dir = Path(raw_dir)
        self.transcripts_dir = self._find_transcripts_dir()
        self.summaries_dir = self._find_summaries_dir()
        
    def _find_transcripts_dir(self) -> Optional[Path]:
        """Find transcripts directory in AMI corpus"""
        candidates = [
            self.raw_dir / 'words',
            self.raw_dir / 'transcripts',
            self.raw_dir / 'ami_public_manual_1.6.2' / 'words',
        ]
        for path in candidates:
            if path.exists():
                return path
        return None
    
    def _find_summaries_dir(self) -> Optional[Path]:
        """Find summaries directory in AMI corpus"""
        candidates = [
            self.raw_dir / 'abstractive',
            self.raw_dir / 'summaries',
            self.raw_dir / 'ami_public_manual_1.6.2' / 'abstractive',
        ]
        for path in candidates:
            if path.exists():
                return path
        return None
    
    def parse_transcript(self, meeting_id: str) -> Optional[List[TrainingUtterance]]:
        """Parse AMI words.xml transcript file"""
        if not self.transcripts_dir:
            logger.warning("Transcripts directory not found")
            return None
        
        # AMI transcripts are named like: ES2002a.A.words.xml
        # We need to find all files for this meeting
        pattern = f"{meeting_id}*.words.xml"
        transcript_files = list(self.transcripts_dir.glob(pattern))
        
        if not transcript_files:
            logger.warning(f"No transcript files found for {meeting_id}")
            return None
        
        utterances = []
        for transcript_file in transcript_files:
            try:
                tree = ET.parse(transcript_file)
                root = tree.getroot()
                
                # AMI XML structure: <words><w>...</w></words>
                # Each word has starttime, endtime, and text
                # Group words into utterances by speaker and timing
                
                current_speaker = None
                current_start = None
                current_words = []
                utt_counter = 0
                
                for word_elem in root.findall('.//w'):
                    speaker = word_elem.get('speaker', 'Unknown')
                    starttime = float(word_elem.get('starttime', 0))
                    endtime = float(word_elem.get('endtime', 0))
                    text = word_elem.text or ''
                    
                    # Start new utterance if speaker changes or long pause
                    if current_speaker != speaker or (current_start and starttime - current_start > 3.0):
                        if current_words:
                            utt_id = f"{meeting_id}_{utt_counter:04d}"
                            utterances.append(TrainingUtterance(
                                utt_id=utt_id,
                                speaker=current_speaker,
                                text=' '.join(current_words),
                                start=current_start,
                                end=endtime
                            ))
                            utt_counter += 1
                            current_words = []
                    
                    if not current_words:
                        current_start = starttime
                        current_speaker = speaker
                    
                    current_words.append(text)
                
                # Add final utterance
                if current_words:
                    utt_id = f"{meeting_id}_{utt_counter:04d}"
                    utterances.append(TrainingUtterance(
                        utt_id=utt_id,
                        speaker=current_speaker,
                        text=' '.join(current_words),
                        start=current_start,
                        end=endtime
                    ))
            
            except Exception as e:
                logger.error(f"Error parsing {transcript_file}: {e}")
                continue
        
        # Sort by start time
        utterances.sort(key=lambda u: u.start)
        return utterances
    
    def parse_summary(self, meeting_id: str) -> Optional[str]:
        """Parse AMI abstractive summary"""
        if not self.summaries_dir:
            return None
        
        # AMI summaries are typically named: ES2002.abssumm.txt
        summary_file = self.summaries_dir / f"{meeting_id}.abssumm.txt"
        
        if not summary_file.exists():
            # Try alternative naming
            summary_file = self.summaries_dir / f"{meeting_id}.abstract.txt"
        
        if summary_file.exists():
            try:
                return summary_file.read_text(encoding='utf-8').strip()
            except Exception as e:
                logger.error(f"Error reading summary {summary_file}: {e}")
        
        return None
    
    def convert_meeting(self, meeting_id: str) -> Optional[TrainingMeeting]:
        """Convert single AMI meeting to training format"""
        utterances = self.parse_transcript(meeting_id)
        if not utterances:
            return None
        
        summary = self.parse_summary(meeting_id)
        summary_sentences = []
        if summary:
            # Split into sentences (simple approach)
            import re
            summary_sentences = re.split(r'[.!?]+', summary)
            summary_sentences = [s.strip() for s in summary_sentences if s.strip()]
        
        metadata = {
            'duration_minutes': (utterances[-1].end - utterances[0].start) / 60.0 if utterances else 0,
            'num_speakers': len(set(u.speaker for u in utterances)),
            'num_utterances': len(utterances)
        }
        
        return TrainingMeeting(
            dataset='ami',
            meeting_id=meeting_id,
            utterances=utterances,
            metadata=metadata,
            reference_summary=summary,
            reference_summary_sentences=summary_sentences
        )
    
    def convert_all(self, output_dir: str):
        """Convert all AMI meetings and save to JSONL"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        train_meetings = []
        dev_meetings = []
        test_meetings = []
        
        all_meeting_ids = self.TRAIN_MEETINGS + self.DEV_MEETINGS + self.TEST_MEETINGS
        
        logger.info(f"Converting {len(all_meeting_ids)} AMI meetings...")
        
        for meeting_id in all_meeting_ids:
            meeting = self.convert_meeting(meeting_id)
            if meeting:
                if meeting_id in self.TRAIN_MEETINGS:
                    train_meetings.append(meeting)
                elif meeting_id in self.DEV_MEETINGS:
                    dev_meetings.append(meeting)
                elif meeting_id in self.TEST_MEETINGS:
                    test_meetings.append(meeting)
                logger.info(f"✓ Converted {meeting_id}")
            else:
                logger.warning(f"✗ Failed to convert {meeting_id}")
        
        # Write JSONL files
        write_jsonl(train_meetings, str(output_dir / 'train.jsonl'))
        write_jsonl(dev_meetings, str(output_dir / 'dev.jsonl'))
        write_jsonl(test_meetings, str(output_dir / 'test.jsonl'))
        
        logger.info(f"AMI conversion complete:")
        logger.info(f"  Train: {len(train_meetings)} meetings")
        logger.info(f"  Dev: {len(dev_meetings)} meetings")
        logger.info(f"  Test: {len(test_meetings)} meetings")
        logger.info(f"  Output: {output_dir}")


def convert_ami(raw_dir: str, output_dir: str):
    """Convenience function to convert AMI corpus"""
    adapter = AMIAdapter(raw_dir)
    adapter.convert_all(output_dir)
