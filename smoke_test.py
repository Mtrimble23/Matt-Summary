"""
Smoke test for training data pipeline.
Validates dataset processing and model training setup.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import logging
from data.training_format import TrainingMeeting, TrainingUtterance, NodeLabels, write_jsonl, read_jsonl
from data.labeling import SalienceLabeler, WeakActionLabeler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_test_meeting() -> TrainingMeeting:
    """Create a small test meeting"""
    utterances = [
        TrainingUtterance('u1', 'Alice', 'Let\'s start the meeting.', 0.0, 2.0),
        TrainingUtterance('u2', 'Bob', 'I will finish the report by Friday.', 2.5, 5.0),
        TrainingUtterance('u3', 'Alice', 'Great. Can you also review the budget?', 5.5, 8.0),
        TrainingUtterance('u4', 'Bob', 'Sure, I\'ll do that.', 8.5, 10.0),
        TrainingUtterance('u5', 'Charlie', 'We need to schedule a follow-up meeting.', 10.5, 13.0),
    ]
    
    summary = "Bob will finish the report by Friday and review the budget. Team needs to schedule a follow-up meeting."
    summary_sentences = [
        "Bob will finish the report by Friday and review the budget.",
        "Team needs to schedule a follow-up meeting."
    ]
    
    return TrainingMeeting(
        dataset='test',
        meeting_id='test_001',
        utterances=utterances,
        reference_summary=summary,
        reference_summary_sentences=summary_sentences,
        metadata={'num_speakers': 3}
    )


def test_jsonl_format():
    """Test JSONL serialization"""
    logger.info("Testing JSONL format...")
    
    meeting = create_test_meeting()
    
    # Write to JSONL
    test_file = '/tmp/test_meeting.jsonl'
    write_jsonl([meeting], test_file)
    
    # Read back
    meetings = read_jsonl(test_file)
    
    assert len(meetings) == 1
    assert meetings[0].meeting_id == 'test_001'
    assert len(meetings[0].utterances) == 5
    
    logger.info("✓ JSONL format test passed")


def test_salience_labeling():
    """Test salience labeling"""
    logger.info("Testing salience labeling...")
    
    meeting = create_test_meeting()
    
    labeler = SalienceLabeler()
    labeled_meeting = meeting
    labeled_meeting.node_labels = labeler.label_meeting(meeting)
    
    assert labeled_meeting.node_labels is not None
    assert len(labeled_meeting.node_labels.salience) == 5
    assert sum(labeled_meeting.node_labels.salience) > 0  # At least some salient
    
    logger.info(f"  Salient utterances: {sum(labeled_meeting.node_labels.salience)}/5")
    logger.info("✓ Salience labeling test passed")


def test_action_labeling():
    """Test action item labeling"""
    logger.info("Testing action labeling...")
    
    meeting = create_test_meeting()
    meeting.node_labels = NodeLabels(salience=[0]*5, action=[0]*5)
    
    # Use lower threshold for test
    labeler = WeakActionLabeler(threshold=0.3)
    labeled_meeting = meeting
    labeled_meeting.node_labels = labeler.label_meeting(meeting)
    
    assert labeled_meeting.node_labels is not None
    assert len(labeled_meeting.node_labels.action) == 5
    
    # Utterance 2 ("I will finish...") should be labeled as action
    # Utterance 3 ("Can you also...") should be labeled as action
    # Utterance 5 ("We need to schedule...") should be labeled as action
    action_count = sum(labeled_meeting.node_labels.action)
    logger.info(f"  Action items: {action_count}/5")
    logger.info(f"  Action scores: {labeled_meeting.node_labels.action_scores}")
    assert action_count >= 1  # At least one action detected
    
    logger.info("✓ Action labeling test passed")


def test_dataset_processing():
    """Test complete dataset processing"""
    logger.info("Testing dataset processing...")
    
    # Create multiple test meetings
    meetings = [create_test_meeting() for _ in range(3)]
    for i, m in enumerate(meetings):
        m.meeting_id = f'test_{i:03d}'
    
    # Apply labels
    salience_labeler = SalienceLabeler()
    action_labeler = WeakActionLabeler()
    
    for meeting in meetings:
        meeting.node_labels = salience_labeler.label_meeting(meeting)
        meeting.node_labels = action_labeler.label_meeting(meeting)
    
    # Write to file
    test_file = '/tmp/test_dataset.jsonl'
    write_jsonl(meetings, test_file)
    
    # Read back
    loaded_meetings = read_jsonl(test_file)
    
    assert len(loaded_meetings) == 3
    for meeting in loaded_meetings:
        assert meeting.node_labels is not None
        assert len(meeting.node_labels.salience) == 5
        assert len(meeting.node_labels.action) == 5
    
    logger.info("✓ Dataset processing test passed")


def check_data_directories():
    """Check if data directories exist"""
    logger.info("Checking data directories...")
    
    project_root = Path(__file__).parent
    
    required_dirs = [
        'data/raw/ami',
        'data/raw/icsi',
        'data/raw/qmsum',
        'data/raw/stac',
        'data/processed',
        'data/splits',
        'checkpoints/gnn',
    ]
    
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            logger.info(f"  ✓ {dir_path}")
        else:
            logger.warning(f"  ✗ {dir_path} (not found)")
    
    logger.info("✓ Directory check complete")


def check_scripts():
    """Check if download scripts exist and are executable"""
    logger.info("Checking download scripts...")
    
    project_root = Path(__file__).parent
    scripts_dir = project_root / 'scripts'
    
    required_scripts = [
        'get_ami.sh',
        'get_icsi.sh',
        'get_qmsum.sh',
        'get_stac.sh',
    ]
    
    for script_name in required_scripts:
        script_path = scripts_dir / script_name
        if script_path.exists():
            is_executable = script_path.stat().st_mode & 0o111
            status = "✓ executable" if is_executable else "⚠ not executable"
            logger.info(f"  {status}: {script_name}")
        else:
            logger.warning(f"  ✗ not found: {script_name}")
    
    logger.info("✓ Script check complete")


def main():
    """Run all smoke tests"""
    logger.info("=" * 80)
    logger.info("Training Data Pipeline - Smoke Test")
    logger.info("=" * 80)
    logger.info("")
    
    try:
        # Test data format
        test_jsonl_format()
        logger.info("")
        
        # Test labeling
        test_salience_labeling()
        logger.info("")
        
        test_action_labeling()
        logger.info("")
        
        test_dataset_processing()
        logger.info("")
        
        # Check infrastructure
        check_data_directories()
        logger.info("")
        
        check_scripts()
        logger.info("")
        
        logger.info("=" * 80)
        logger.info("✓ ALL SMOKE TESTS PASSED")
        logger.info("=" * 80)
        logger.info("")
        logger.info("Next steps:")
        logger.info("  1. Download datasets:")
        logger.info("     ./scripts/get_ami.sh")
        logger.info("     ./scripts/get_qmsum.sh")
        logger.info("")
        logger.info("  2. Process datasets:")
        logger.info("     python -m src.data.prepare --dataset ami")
        logger.info("     python -m src.data.prepare --dataset qmsum")
        logger.info("")
        logger.info("  3. Train GNN model:")
        logger.info("     python train_gnn.py --dataset ami")
        logger.info("")
        
    except Exception as e:
        logger.error(f"✗ Smoke test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
