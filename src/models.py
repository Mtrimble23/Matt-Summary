"""
Data models for the Meeting Summary + Tasks system.
All intermediate artifacts use these dataclasses for type safety and clean interfaces.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from enum import Enum


class NodeType(Enum):
    """Graph node granularity"""
    UTTERANCE = "utterance"
    EDU = "edu"


class TaskStatus(Enum):
    """Task assignment status"""
    PROPOSED = "proposed"
    ASSIGNED = "assigned"
    CONFIRMED = "confirmed"


@dataclass
class Utterance:
    """Single utterance in the transcript"""
    utt_id: str
    speaker: str
    text: str
    start_time: Optional[float] = None  # seconds
    end_time: Optional[float] = None
    
    def duration(self) -> Optional[float]:
        if self.start_time is not None and self.end_time is not None:
            return self.end_time - self.start_time
        return None


@dataclass
class MeetingTranscript:
    """Complete meeting transcript"""
    meeting_id: str
    utterances: List[Utterance]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """Coherent concept chunk (linear segment of utterances)"""
    chunk_id: str
    utterances: List[Utterance]
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    topic_centroid: Optional[Any] = None  # Embedding vector (numpy array)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def num_utterances(self) -> int:
        return len(self.utterances)
    
    def get_text(self) -> str:
        return " ".join(u.text for u in self.utterances)


@dataclass
class EDU:
    """Elementary Discourse Unit (clause-like unit)"""
    edu_id: str
    chunk_id: str
    utt_id: str
    speaker: str
    text: str
    start_char: int  # Character offset in utterance
    end_char: int
    position_in_utterance: int = 0  # 0-indexed position


@dataclass
class EncodedNode:
    """Encoded node for graph (utterance or EDU)"""
    node_id: str
    node_type: NodeType
    text: str
    embedding: Any  # numpy array [d]
    metadata_features: Dict[str, float]  # Normalized features
    
    # Provenance
    chunk_id: str
    utt_ids: List[str]  # Can span multiple utterances if EDU crosses boundary
    speaker: str
    position_in_chunk: float  # Normalized 0..1
    
    # GNN outputs (filled after GNN forward pass)
    salience_score: Optional[float] = None
    action_score: Optional[float] = None


@dataclass
class GraphEdge:
    """Edge in the meeting graph"""
    source_id: str
    target_id: str
    edge_type: str  # "adjacency", "speaker", "semantic", "coref"
    weight: float = 1.0


@dataclass
class MeetingGraph:
    """Graph representation of a chunk"""
    chunk_id: str
    nodes: List[EncodedNode]
    edges: List[GraphEdge]
    coref_clusters: List[List[str]] = field(default_factory=list)  # Lists of node_ids
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkSummary:
    """Summary of a single chunk"""
    chunk_id: str
    summary_text: str
    key_points: List[str] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)
    salient_node_ids: List[str] = field(default_factory=list)  # Provenance


@dataclass
class ActionItem:
    """Structured action item / task"""
    task_id: str
    task_text_canonical: str  # Normalized task description
    owner: Optional[str] = None
    due_date: Optional[str] = None  # ISO format or natural language
    status: TaskStatus = TaskStatus.PROPOSED
    dependencies: List[str] = field(default_factory=list)  # Other task_ids
    confidence: float = 0.0
    
    # Provenance
    source: Dict[str, Any] = field(default_factory=dict)  # chunk_id, node_ids, utt_ids, timestamps
    
    # Metadata for dedup/merging
    embedding: Optional[Any] = None  # For similarity-based dedup


@dataclass
class ConsolidatedTasks:
    """Deduplicated and consolidated task list"""
    tasks: List[ActionItem]
    duplicate_groups: List[List[str]] = field(default_factory=list)  # Groups of task_ids
    conflicts: List[Dict[str, Any]] = field(default_factory=list)  # Conflict metadata


@dataclass
class FinalOutput:
    """Final system output"""
    meeting_id: str
    final_summary: str
    structured_tasks: List[ActionItem]
    
    # Optional sections
    decisions: Optional[List[str]] = None
    open_questions: Optional[List[str]] = None
    
    # Debug artifacts
    debug: Optional[Dict[str, Any]] = None  # chunks, edus, graphs, scores, etc.


@dataclass
class PipelineConfig:
    """Runtime configuration for the pipeline"""
    config_dict: Dict[str, Any]
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """Get nested config value using dot notation (e.g., 'chunking.chunk_max_tokens')"""
        keys = key_path.split('.')
        value = self.config_dict
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return default
            if value is None:
                return default
        return value


@dataclass
class TrainingExample:
    """Training example for GNN"""
    graph: MeetingGraph
    salience_labels: Dict[str, float]  # node_id -> label (0 or 1, or soft)
    action_labels: Dict[str, float]  # node_id -> label
    metadata: Dict[str, Any] = field(default_factory=dict)
