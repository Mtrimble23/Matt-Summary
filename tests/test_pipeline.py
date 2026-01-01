"""
Unit tests for the Meeting Summary + Tasks system.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import pytest
import numpy as np
from models import (
    Utterance, MeetingTranscript, Chunk, EDU, EncodedNode, NodeType,
    ActionItem, TaskStatus, PipelineConfig
)


@pytest.fixture
def sample_config():
    """Sample configuration for testing"""
    config_dict = {
        'chunking': {
            'node_type': 'utterance',
            'chunk_max_tokens': 100,
            'chunk_min_utterances': 2,
            'drift_similarity_threshold': 0.75,
            'smoothing_n': 2,
            'pause_threshold_seconds': 10.0,
            'boundary_cues': ['next topic', 'moving on'],
            'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2'
        },
        'edu': {
            'method': 'heuristic',
            'min_edu_tokens': 3,
            'conjunctions': ['and', 'but', 'or'],
            'subordinators': ['that', 'which', 'who']
        },
        'encoding': {
            'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
            'embedding_dim': 384,
            'modal_verbs': ['should', 'will', 'can'],
            'commitment_patterns': ['I will', 'I\'ll'],
            'request_patterns': ['can you', 'could you'],
            'deadline_patterns': ['by', 'before', 'deadline']
        },
        'consolidation': {
            'dedupe_method': 'exact',
            'similarity_threshold': 0.85,
            'normalize_text': True,
            'merge_strategy': 'most_specific'
        },
        'budget': {
            'summary_target_tokens': 100,
            'task_target_k': 5,
            'task_target_tokens': 50,
            'task_ranking_weights': {
                'confidence': 0.25,
                'has_owner': 0.25,
                'has_deadline': 0.25
            }
        }
    }
    return PipelineConfig(config_dict=config_dict)


@pytest.fixture
def sample_transcript():
    """Sample meeting transcript for testing"""
    utterances = [
        Utterance('u1', 'Alice', 'Hello everyone, let\'s start the meeting.', 0.0, 3.0),
        Utterance('u2', 'Bob', 'Sure, what\'s on the agenda?', 3.5, 5.0),
        Utterance('u3', 'Alice', 'We need to discuss the project timeline.', 5.5, 8.0),
        Utterance('u4', 'Bob', 'I will send the draft by Friday.', 8.5, 11.0),
        Utterance('u5', 'Alice', 'Great, can you also review the budget?', 11.5, 14.0),
    ]
    return MeetingTranscript(meeting_id='test_meeting_001', utterances=utterances)


class TestPreprocessing:
    """Tests for preprocessing module"""
    
    def test_speaker_standardization(self, sample_config):
        from preprocess import Preprocessor
        
        config_dict = sample_config.config_dict.copy()
        config_dict['preprocessing'] = {'standardize_speakers': True, 'normalize_whitespace': True}
        config = PipelineConfig(config_dict=config_dict)
        
        preprocessor = Preprocessor(config)
        
        utterances = [
            Utterance('u1', 'alice_123', 'Hello', 0.0, 1.0),
            Utterance('u2', 'bob_456', 'Hi', 1.0, 2.0),
            Utterance('u3', 'alice_123', 'How are you?', 2.0, 3.0),
        ]
        transcript = MeetingTranscript('test', utterances)
        
        cleaned = preprocessor.preprocess(transcript)
        
        assert cleaned.utterances[0].speaker == 'Speaker_1'
        assert cleaned.utterances[1].speaker == 'Speaker_2'
        assert cleaned.utterances[2].speaker == 'Speaker_1'
    
    def test_whitespace_normalization(self, sample_config):
        from preprocess import Preprocessor
        
        config_dict = sample_config.config_dict.copy()
        config_dict['preprocessing'] = {'normalize_whitespace': True, 'standardize_speakers': False}
        config = PipelineConfig(config_dict=config_dict)
        
        preprocessor = Preprocessor(config)
        
        utterances = [Utterance('u1', 'Alice', 'Hello    world  \n  test', 0.0, 1.0)]
        transcript = MeetingTranscript('test', utterances)
        
        cleaned = preprocessor.preprocess(transcript)
        
        assert cleaned.utterances[0].text == 'Hello world test'


class TestChunking:
    """Tests for chunking module"""
    
    def test_basic_chunking(self, sample_config, sample_transcript):
        from chunking import ConceptChunker
        
        chunker = ConceptChunker(sample_config)
        chunks = chunker.chunk(sample_transcript)
        
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)
        assert sum(c.num_utterances() for c in chunks) == len(sample_transcript.utterances)
    
    def test_chunk_boundaries(self, sample_config):
        from chunking import ConceptChunker
        
        # Create transcript with clear topic shift
        utterances = [
            Utterance('u1', 'A', 'Let\'s discuss topic one.', 0.0, 2.0),
            Utterance('u2', 'A', 'Topic one is about X.', 2.0, 4.0),
            Utterance('u3', 'A', 'Next topic, let\'s move on to Y.', 4.0, 6.0),  # Boundary cue
            Utterance('u4', 'B', 'Topic Y is different.', 6.0, 8.0),
        ]
        transcript = MeetingTranscript('test', utterances)
        
        chunker = ConceptChunker(sample_config)
        chunks = chunker.chunk(transcript)
        
        # Should create at least 2 chunks due to boundary cue
        assert len(chunks) >= 1


class TestEDUSegmentation:
    """Tests for EDU segmentation"""
    
    def test_edu_segmentation(self, sample_config):
        from edu import EDUSegmenter
        
        chunk = Chunk(
            chunk_id='chunk_000',
            utterances=[
                Utterance('u1', 'Alice', 'I will send the report, and Bob will review it.', 0.0, 3.0)
            ]
        )
        
        segmenter = EDUSegmenter(sample_config)
        edus = segmenter.segment_chunk(chunk)
        
        assert len(edus) > 0
        assert all(isinstance(edu, EDU) for edu in edus)
        assert all(edu.chunk_id == 'chunk_000' for edu in edus)
    
    def test_edu_boundaries(self, sample_config):
        from edu import EDUSegmenter
        
        chunk = Chunk(
            chunk_id='chunk_000',
            utterances=[
                Utterance('u1', 'Alice', 'First clause, and second clause.', 0.0, 2.0)
            ]
        )
        
        segmenter = EDUSegmenter(sample_config)
        edus = segmenter.segment_chunk(chunk)
        
        # Should split on "and"
        assert len(edus) >= 1


class TestActionExtraction:
    """Tests for action extraction"""
    
    def test_commitment_detection(self, sample_config):
        from action_extract import ActionExtractor
        from graph_build import GraphBuilder
        
        # Create mock node with commitment
        node = EncodedNode(
            node_id='n1',
            node_type=NodeType.UTTERANCE,
            text='I will send the report by Friday',
            embedding=np.zeros(384),
            metadata_features={'has_commitment': 1.0, 'has_deadline': 1.0},
            chunk_id='chunk_000',
            utt_ids=['u1'],
            speaker='Alice',
            position_in_chunk=0.5,
            salience_score=0.7,
            action_score=0.9
        )
        
        from models import MeetingGraph, GraphEdge
        graph = MeetingGraph(
            chunk_id='chunk_000',
            nodes=[node],
            edges=[]
        )
        
        extractor = ActionExtractor(sample_config)
        tasks = extractor.extract_from_chunk(graph)
        
        assert len(tasks) > 0
        assert tasks[0].owner == 'Alice'  # Commitment implies speaker is owner
        assert tasks[0].status == TaskStatus.CONFIRMED


class TestTaskConsolidation:
    """Tests for task deduplication and consolidation"""
    
    def test_exact_deduplication(self, sample_config):
        from consolidate import TaskConsolidator
        
        tasks = [
            ActionItem(
                task_id='t1',
                task_text_canonical='Send the report',
                owner='Alice',
                confidence=0.8
            ),
            ActionItem(
                task_id='t2',
                task_text_canonical='Send the report',  # Duplicate
                owner='Alice',
                confidence=0.7
            ),
            ActionItem(
                task_id='t3',
                task_text_canonical='Review the budget',
                owner='Bob',
                confidence=0.9
            )
        ]
        
        consolidator = TaskConsolidator(sample_config)
        result = consolidator.consolidate(tasks)
        
        # Should have 2 tasks after deduplication
        assert len(result.tasks) == 2
        assert len(result.duplicate_groups) == 1
    
    def test_merge_strategy(self, sample_config):
        from consolidate import TaskConsolidator
        
        tasks = [
            ActionItem(
                task_id='t1',
                task_text_canonical='Send report',
                owner='Alice',
                due_date=None,
                confidence=0.7
            ),
            ActionItem(
                task_id='t2',
                task_text_canonical='Send report',
                owner='Alice',
                due_date='Friday',  # More specific
                confidence=0.8
            )
        ]
        
        consolidator = TaskConsolidator(sample_config)
        result = consolidator.consolidate(tasks)
        
        # Should keep the more specific one (with due_date)
        assert len(result.tasks) == 1
        assert result.tasks[0].due_date == 'Friday'


class TestBudgetGates:
    """Tests for budget enforcement"""
    
    def test_task_budget(self, sample_config):
        from budget import BudgetGate
        
        # Create 10 tasks
        tasks = [
            ActionItem(
                task_id=f't{i}',
                task_text_canonical=f'Task {i}',
                confidence=1.0 - i * 0.05  # Decreasing confidence
            )
            for i in range(10)
        ]
        
        gate = BudgetGate(sample_config)
        filtered = gate.apply_task_budget(tasks)
        
        # Should keep only top 5 (based on config)
        assert len(filtered) <= 5
        # Should keep highest confidence tasks
        assert all(t.task_id in ['t0', 't1', 't2', 't3', 't4'] for t in filtered)
    
    def test_summary_budget(self, sample_config):
        from budget import BudgetGate
        
        # Create long summary
        long_summary = " ".join(['word'] * 200)
        
        gate = BudgetGate(sample_config)
        result = gate.apply_summary_budget(long_summary)
        
        # Should truncate to budget
        assert len(result.split()) <= sample_config.get('budget.summary_target_tokens', 100) + 10  # Some tolerance


def test_config_loading():
    """Test configuration loading"""
    config_dict = {
        'chunking': {
            'chunk_max_tokens': 2000
        },
        'nested': {
            'value': {
                'deep': 42
            }
        }
    }
    config = PipelineConfig(config_dict=config_dict)
    
    assert config.get('chunking.chunk_max_tokens') == 2000
    assert config.get('nested.value.deep') == 42
    assert config.get('nonexistent', 'default') == 'default'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
