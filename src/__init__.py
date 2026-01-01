"""
Meeting Summary + Tasks System
End-to-end pipeline for meeting summarization and action item extraction.
"""

__version__ = '1.0.0'
__author__ = 'AI Systems Team'

from .models import (
    Utterance,
    MeetingTranscript,
    Chunk,
    EDU,
    EncodedNode,
    MeetingGraph,
    ActionItem,
    FinalOutput,
    PipelineConfig
)

from .pipeline import MeetingPipeline

__all__ = [
    'Utterance',
    'MeetingTranscript',
    'Chunk',
    'EDU',
    'EncodedNode',
    'MeetingGraph',
    'ActionItem',
    'FinalOutput',
    'PipelineConfig',
    'MeetingPipeline'
]
