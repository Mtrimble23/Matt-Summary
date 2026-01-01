"""
Unified data models for training data.
Defines canonical JSONL format for all datasets.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
import json


@dataclass
class TrainingUtterance:
    """Single utterance in training data"""
    utt_id: str
    speaker: str
    text: str
    start: float
    end: float


@dataclass
class QuerySummary:
    """Query-based summary (QMSum)"""
    query: str
    summary: str
    relevant_turns: List[str] = field(default_factory=list)


@dataclass
class DiscourseEDU:
    """Elementary Discourse Unit (STAC)"""
    edu_id: str
    text: str
    start_utt: str
    end_utt: str
    speaker: str


@dataclass
class DiscourseRelation:
    """Discourse relation (STAC)"""
    source_edu: str
    target_edu: str
    relation_type: str  # e.g., "Elaboration", "QAP", "Continuation"


@dataclass
class DiscourseAnnotation:
    """Discourse annotations (STAC)"""
    edus: List[DiscourseEDU] = field(default_factory=list)
    relations: List[DiscourseRelation] = field(default_factory=list)


@dataclass
class NodeLabels:
    """Derived training labels for graph nodes"""
    salience: List[int]  # Binary labels: 1 = salient (summary-worthy)
    action: List[int]  # Binary labels: 1 = action item / commitment
    
    # Optional continuous scores
    salience_scores: Optional[List[float]] = None
    action_scores: Optional[List[float]] = None


@dataclass
class TrainingMeeting:
    """
    Unified training data format for all datasets.
    This is the canonical format that all adapters output.
    """
    dataset: str  # "ami", "icsi", "qmsum", "stac"
    meeting_id: str
    utterances: List[TrainingUtterance]
    
    # Optional fields (depends on dataset)
    metadata: Dict[str, Any] = field(default_factory=dict)
    reference_summary: Optional[str] = None
    reference_summary_sentences: List[str] = field(default_factory=list)
    queries: List[QuerySummary] = field(default_factory=list)  # QMSum
    discourse: Optional[DiscourseAnnotation] = None  # STAC
    node_labels: Optional[NodeLabels] = None  # Derived labels
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        result = {
            'dataset': self.dataset,
            'meeting_id': self.meeting_id,
            'metadata': self.metadata,
            'utterances': [asdict(u) for u in self.utterances],
        }
        
        if self.reference_summary:
            result['reference_summary'] = self.reference_summary
        if self.reference_summary_sentences:
            result['reference_summary_sentences'] = self.reference_summary_sentences
        if self.queries:
            result['queries'] = [asdict(q) for q in self.queries]
        if self.discourse:
            result['discourse'] = {
                'edus': [asdict(e) for e in self.discourse.edus],
                'relations': [asdict(r) for r in self.discourse.relations]
            }
        if self.node_labels:
            result['node_labels'] = {
                'salience': self.node_labels.salience,
                'action': self.node_labels.action
            }
            if self.node_labels.salience_scores:
                result['node_labels']['salience_scores'] = self.node_labels.salience_scores
            if self.node_labels.action_scores:
                result['node_labels']['action_scores'] = self.node_labels.action_scores
        
        return result
    
    def to_jsonl_line(self) -> str:
        """Convert to JSONL line"""
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TrainingMeeting':
        """Load from dictionary"""
        utterances = [TrainingUtterance(**u) for u in data['utterances']]
        
        queries = []
        if 'queries' in data:
            queries = [QuerySummary(**q) for q in data['queries']]
        
        discourse = None
        if 'discourse' in data:
            edus = [DiscourseEDU(**e) for e in data['discourse']['edus']]
            relations = [DiscourseRelation(**r) for r in data['discourse']['relations']]
            discourse = DiscourseAnnotation(edus=edus, relations=relations)
        
        node_labels = None
        if 'node_labels' in data:
            node_labels = NodeLabels(
                salience=data['node_labels']['salience'],
                action=data['node_labels']['action'],
                salience_scores=data['node_labels'].get('salience_scores'),
                action_scores=data['node_labels'].get('action_scores')
            )
        
        return cls(
            dataset=data['dataset'],
            meeting_id=data['meeting_id'],
            utterances=utterances,
            metadata=data.get('metadata', {}),
            reference_summary=data.get('reference_summary'),
            reference_summary_sentences=data.get('reference_summary_sentences', []),
            queries=queries,
            discourse=discourse,
            node_labels=node_labels
        )
    
    @classmethod
    def from_jsonl_line(cls, line: str) -> 'TrainingMeeting':
        """Load from JSONL line"""
        return cls.from_dict(json.loads(line))


def write_jsonl(meetings: List[TrainingMeeting], path: str):
    """Write meetings to JSONL file"""
    with open(path, 'w') as f:
        for meeting in meetings:
            f.write(meeting.to_jsonl_line() + '\n')


def read_jsonl(path: str) -> List[TrainingMeeting]:
    """Read meetings from JSONL file"""
    meetings = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                meetings.append(TrainingMeeting.from_jsonl_line(line))
    return meetings
