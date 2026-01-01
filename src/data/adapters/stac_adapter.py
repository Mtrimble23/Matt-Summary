"""
STAC Corpus adapter.
Converts STAC discourse-annotated dialogues to unified training format.

Paper: https://aclanthology.org/L16-1432/
"""

import json
from pathlib import Path
from typing import List, Optional, Dict
import logging

from ..training_format import (
    TrainingMeeting, TrainingUtterance, DiscourseAnnotation,
    DiscourseEDU, DiscourseRelation, write_jsonl
)

logger = logging.getLogger(__name__)


class STACAdapter:
    """Adapter for STAC corpus"""
    
    def __init__(self, raw_dir: str):
        """
        Args:
            raw_dir: Path to extracted STAC corpus directory
        """
        self.raw_dir = Path(raw_dir)
        self.data_dir = self._find_data_dir()
    
    def _find_data_dir(self) -> Optional[Path]:
        """Find STAC data directory"""
        candidates = [
            self.raw_dir / 'data',
            self.raw_dir / 'STAC' / 'data',
            self.raw_dir,
        ]
        for path in candidates:
            if path.exists():
                return path
        return None
    
    def parse_game(self, game_dir: Path) -> Optional[TrainingMeeting]:
        """
        Parse STAC game (dialogue) to training format.
        
        STAC structure:
        - Each game is a multi-party chat dialogue
        - EDUs are elementary discourse units
        - Relations connect EDUs (e.g., Question-Answer-Pair, Elaboration)
        """
        game_id = game_dir.name
        
        # Look for units file (EDUs/turns)
        units_file = game_dir / 'units.json'
        if not units_file.exists():
            # Try alternative naming
            json_files = list(game_dir.glob('*.json'))
            if json_files:
                units_file = json_files[0]
            else:
                return None
        
        try:
            with open(units_file, 'r') as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Error loading {units_file}: {e}")
            return None
        
        # Parse EDUs
        edus = []
        utterances = []
        edu_to_utt = {}  # Map EDU to utterance for graph construction
        
        units = data.get('units', [])
        utt_counter = 0
        
        for unit in units:
            edu_id = unit.get('id', f'edu_{utt_counter}')
            text = unit.get('text', '')
            speaker = unit.get('speaker', 'Unknown')
            
            # STAC doesn't have precise timestamps, use sequence
            start = float(utt_counter)
            end = float(utt_counter + 1)
            
            # Create utterance
            utt_id = f"{game_id}_{utt_counter:04d}"
            utterances.append(TrainingUtterance(
                utt_id=utt_id,
                speaker=speaker,
                text=text,
                start=start,
                end=end
            ))
            
            # Create EDU
            edus.append(DiscourseEDU(
                edu_id=edu_id,
                text=text,
                start_utt=utt_id,
                end_utt=utt_id,
                speaker=speaker
            ))
            
            edu_to_utt[edu_id] = utt_id
            utt_counter += 1
        
        # Parse discourse relations
        relations = []
        relations_data = data.get('relations', [])
        
        for rel in relations_data:
            source = rel.get('source')
            target = rel.get('target')
            rel_type = rel.get('type', 'Unknown')
            
            if source and target:
                relations.append(DiscourseRelation(
                    source_edu=source,
                    target_edu=target,
                    relation_type=rel_type
                ))
        
        discourse = DiscourseAnnotation(edus=edus, relations=relations)
        
        metadata = {
            'num_speakers': len(set(u.speaker for u in utterances)),
            'num_utterances': len(utterances),
            'num_edus': len(edus),
            'num_relations': len(relations),
            'domain': 'settlers_of_catan'
        }
        
        return TrainingMeeting(
            dataset='stac',
            meeting_id=game_id,
            utterances=utterances,
            metadata=metadata,
            discourse=discourse
        )
    
    def convert_all(self, output_dir: str):
        """Convert all STAC games and save to JSONL"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if not self.data_dir:
            logger.error("STAC data directory not found")
            logger.error(f"Expected structure: {self.raw_dir}/data/")
            logger.error("Download from STAC project (see: https://aclanthology.org/L16-1432/)")
            return
        
        logger.info(f"Converting STAC dataset from {self.data_dir}")
        
        # Find all game directories
        game_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        
        if not game_dirs:
            logger.error("No game directories found in STAC data")
            return
        
        meetings = []
        
        for game_dir in game_dirs:
            meeting = self.parse_game(game_dir)
            if meeting:
                meetings.append(meeting)
                logger.info(f"✓ Converted {meeting.meeting_id}")
            else:
                logger.warning(f"✗ Failed to convert {game_dir.name}")
        
        # STAC doesn't have official train/test splits for our use case
        # Save as single file; user can split later if needed
        write_jsonl(meetings, str(output_dir / 'full.jsonl'))
        
        logger.info(f"STAC conversion complete:")
        logger.info(f"  Total: {len(meetings)} dialogues")
        logger.info(f"  Output: {output_dir}")


def convert_stac(raw_dir: str, output_dir: str):
    """Convenience function to convert STAC corpus"""
    adapter = STACAdapter(raw_dir)
    adapter.convert_all(output_dir)
