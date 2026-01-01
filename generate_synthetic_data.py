"""
Create synthetic training data for demonstration purposes.
This generates realistic meeting transcripts with summaries and action items.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import random
from data.training_format import TrainingMeeting, TrainingUtterance, write_jsonl
from data.labeling import label_with_both
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Templates for generating synthetic meetings
# Each template includes strong action patterns (commitments + deadlines + action verbs)
MEETING_TEMPLATES = [
    {
        'topic': 'sprint_planning',
        'utterances': [
            ("Alice", "Good morning everyone, let's start our sprint planning meeting."),
            ("Bob", "I've finished the authentication module from last sprint."),
            ("Bob", "I will complete the payment integration by end of week."),  # commitment + deadline + action verb
            ("Charlie", "Great work Bob. Can you review my pull request for the UI updates by tomorrow?"),  # request + deadline + action verb
            ("Bob", "Sure, I'll review it and provide feedback by EOD today."),  # commitment + deadline + action verb
            ("Alice", "Charlie, what are you planning to work on?"),
            ("Charlie", "I need to complete the dashboard redesign and submit it by Thursday."),  # obligation + deadline + action verb
            ("Alice", "We should schedule a deployment to staging by Friday. Can you prepare the release notes?"),  # scheduling + deadline + request
            ("Bob", "Friday works for me. I'll prepare the release notes."),  # commitment + action verb
            ("Charlie", "I'll coordinate with Bob on the integration and send updates by Wednesday."),  # commitment + deadline + action verb
            ("Alice", "Excellent. I will send out the meeting summary and action items by this afternoon."),  # commitment + deadline + action verb
        ],
        'summary': "Team completed authentication module. Bob will work on payment integration and review Charlie's PR by tomorrow. Charlie will complete dashboard redesign. Team aims to deploy to staging by Friday."
    },
    {
        'topic': 'design_review',
        'utterances': [
            ("Sarah", "Let's review the new design mockups."),
            ("Mike", "I've prepared three options for the landing page."),
            ("Sarah", "Option 2 looks great. Can we deploy it to the staging environment by EOD?"),  # request + deadline
            ("Mike", "I'll deploy it to staging today and send you the link."),  # commitment + deadline + action verb
            ("Emma", "We should update the color scheme to match our brand guidelines before launch."),  # obligation + deadline
            ("Mike", "Good point. I'll make those changes by tomorrow."),  # commitment + deadline + action verb
            ("Sarah", "Emma, can you prepare the updated brand guidelines document by Wednesday?"),  # request + deadline + action verb
            ("Emma", "Sure, I'll have it ready and send it to the team by Wednesday afternoon."),  # commitment + deadline + action verb
            ("Sarah", "Perfect. Let's schedule a follow-up meeting next week to finalize everything."),  # scheduling + deadline
            ("Mike", "I'll send out calendar invites and book the conference room."),  # commitment + action verb
        ],
        'summary': "Team reviewed design mockups and selected option 2. Mike will deploy to staging today and update color scheme. Emma will prepare brand guidelines by Wednesday. Follow-up meeting scheduled next week."
    },
    {
        'topic': 'bug_triage',
        'utterances': [
            ("David", "We have several critical bugs reported from production."),
            ("Lisa", "The login issue affects about 100 users."),
            ("David", "Lisa, can you prioritize that one and fix it by end of day today?"),  # request + deadline + action verb
            ("Lisa", "Yes, I'll investigate and deploy the fix by EOD."),  # commitment + deadline + action verb
            ("Tom", "There's also a performance issue on the reports page."),
            ("David", "Tom, please investigate that and send me the root cause analysis by end of day."),  # request + deadline + action verb
            ("Tom", "I'll analyze the logs and provide a detailed report by this evening."),  # commitment + deadline + action verb
            ("David", "Great. I'll update stakeholders on our progress by tomorrow morning."),  # commitment + deadline + action verb
            ("Lisa", "Should we delay the Friday release?"),
            ("David", "Let's see how the fixes go. I'll make a decision and notify the team by tomorrow morning."),  # commitment + deadline + action verb
        ],
        'summary': "Team triaging critical production bugs. Lisa will fix login issue affecting 100 users today. Tom will investigate performance issue and report root cause by EOD. Decision on Friday release delay pending tomorrow."
    },
    {
        'topic': 'product_roadmap',
        'utterances': [
            ("Jennifer", "Welcome to our quarterly planning session."),
            ("Alex", "I think we should prioritize the mobile app this quarter."),
            ("Jennifer", "That's a great idea. Alex, can you draft a proposal with timeline and resources by next Monday?"),  # request + deadline + action verb
            ("Alex", "I'll research the requirements and prepare the proposal by next Monday."),  # commitment + deadline + action verb
            ("Maria", "We also need to address the customer feedback about search functionality."),
            ("Jennifer", "Maria, you'll lead that initiative. Can you create a requirements document by end of next week?"),  # request + deadline + action verb
            ("Maria", "Yes, I'll collaborate with the UX team and deliver it in two weeks."),  # commitment + deadline + action verb
            ("Alex", "Should we hire additional developers for the mobile app?"),
            ("Jennifer", "Let's discuss that in your proposal. I'll schedule a meeting with HR by Thursday."),  # commitment + deadline + action verb
            ("Maria", "When should we target launch for these features?"),
            ("Jennifer", "Let's aim for end of Q2. I'll set up monthly review meetings and send calendar invites."),  # commitment + action verb
        ],
        'summary': "Team planning quarterly roadmap. Mobile app prioritized - Alex will draft proposal by next Monday. Search functionality improvements planned - Maria will create requirements document in two weeks with UX team. Target launch end of Q2 with monthly reviews."
    },
    {
        'topic': 'client_feedback',
        'utterances': [
            ("Rachel", "I met with the client yesterday. They have some concerns."),
            ("Kevin", "What are the main issues?"),
            ("Rachel", "They're worried about the project timeline and want weekly updates."),
            ("Kevin", "I can set up weekly status calls. Would Tuesdays at 2pm work?"),  # request + scheduling
            ("Rachel", "That should work. Can you send them a calendar invite by today?"),  # request + deadline + action verb
            ("Kevin", "I'll send the invite and coordinate with them by end of day."),  # commitment + deadline + action verb
            ("Sophie", "Did they mention anything about the budget?"),
            ("Rachel", "Yes, they want a detailed breakdown. Sophie, can you prepare that by Thursday?"),  # request + deadline + action verb
            ("Sophie", "I'll create the detailed budget breakdown and deliver it by Thursday morning."),  # commitment + deadline + action verb
            ("Rachel", "Great. I'll need everyone's weekly reports submitted by Monday evenings going forward."),  # obligation + deadline + action verb
            ("Kevin", "No problem, I'll make sure to submit mine every Monday by 5pm."),  # commitment + deadline + action verb
            ("Sophie", "Same here. I'll set a reminder and send mine by Monday evenings."),  # commitment + deadline + action verb
        ],
        'summary': "Client meeting followup. Client wants weekly updates - Kevin will set up Tuesday 2pm calls and send calendar invite. Budget concerns raised - Sophie will prepare detailed breakdown by Thursday. Team will submit weekly reports by Monday evenings."
    }
]


# Filler dialogue patterns for realistic meetings
OPENING_PATTERNS = [
    ("", "Good morning everyone, let's get started."),
    ("", "Hi team, thanks for joining."),
    ("", "Alright, let's begin."),
    ("", "Hey everyone, ready to start?"),
]

TRANSITION_PATTERNS = [
    "Alright, moving on.",
    "Next topic.",
    "Let's discuss the next item.",
    "Okay, what else do we have?",
    "Moving forward.",
]

QUESTION_PATTERNS = [
    "Any questions so far?",
    "Does that make sense?",
    "Everyone following?",
    "Any thoughts on this?",
    "What do you think?",
]

ACKNOWLEDGMENT_PATTERNS = [
    "Got it.",
    "Makes sense.",
    "Understood.",
    "Okay.",
    "Right.",
    "Sure.",
    "Sounds good.",
    "Perfect.",
]

CLOSING_PATTERNS = [
    ("", "Alright, I think that covers everything."),
    ("", "Thanks everyone, great discussion."),
    ("", "Let's wrap up here."),
    ("", "Okay, we're good to go. Thanks all."),
]


def expand_meeting_dialogue(template: dict, target_utterances: int = 35) -> List[Tuple[str, str]]:
    """
    Expand a meeting template with realistic dialogue patterns.
    Adds greetings, questions, acknowledgments, transitions, and closing remarks.
    
    Args:
        template: Meeting template with topic and core utterances
        target_utterances: Target number of utterances (25-50 range)
    
    Returns:
        Extended list of (speaker, text) tuples
    """
    # Start with opening
    opening_speaker, opening_text = random.choice(OPENING_PATTERNS)
    if not opening_speaker:
        # Use first speaker from template
        opening_speaker = template['utterances'][0][0]
    
    extended = [(opening_speaker, opening_text)]
    
    # Get list of speakers
    speakers = list(set(s for s, _ in template['utterances']))
    
    # Insert core utterances with filler
    core_utterances = list(template['utterances'])
    utterances_per_section = len(core_utterances) // 3 if len(core_utterances) > 3 else 1
    
    for i, (speaker, text) in enumerate(core_utterances):
        extended.append((speaker, text))
        
        # Add questions/acknowledgments periodically
        if i > 0 and i % utterances_per_section == 0 and i < len(core_utterances) - 1:
            if random.random() < 0.6:
                # Add a question
                questioner = random.choice([s for s in speakers if s != speaker])
                extended.append((questioner, random.choice(QUESTION_PATTERNS)))
                
                # Add acknowledgment
                if random.random() < 0.7:
                    responder = random.choice(speakers)
                    extended.append((responder, random.choice(ACKNOWLEDGMENT_PATTERNS)))
            
            # Add transition
            if random.random() < 0.5:
                extended.append((speaker, random.choice(TRANSITION_PATTERNS)))
    
    # Add some discussion exchanges if we need more utterances
    while len(extended) < target_utterances - 2:
        # Pick a random core utterance to discuss
        topic_speaker, topic_text = random.choice(core_utterances)
        discussants = [s for s in speakers if s != topic_speaker]
        
        if random.random() < 0.5:
            # Add question
            extended.append((random.choice(discussants), random.choice(QUESTION_PATTERNS)))
            extended.append((topic_speaker, random.choice(ACKNOWLEDGMENT_PATTERNS)))
        else:
            # Add acknowledgment
            extended.append((random.choice(discussants), random.choice(ACKNOWLEDGMENT_PATTERNS)))
    
    # Add closing
    closing_speaker, closing_text = random.choice(CLOSING_PATTERNS)
    if not closing_speaker:
        closing_speaker = extended[0][0]  # Same as opening speaker
    extended.append((closing_speaker, closing_text))
    
    return extended


def generate_training_data(num_meetings_per_type: int = 20):
    """Generate synthetic training data with realistic dialogue patterns"""
    
    logger.info(f"Generating {num_meetings_per_type * len(MEETING_TEMPLATES)} synthetic meetings...")
    
    all_meetings = []
    meeting_counter = 0
    
    for template in MEETING_TEMPLATES:
        for i in range(num_meetings_per_type):
            # Generate extended dialogue (25-50 utterances)
            target_utts = random.randint(25, 50)
            extended_utterances = expand_meeting_dialogue(template, target_utts)
            
            utterances = []
            time_offset = 0.0
            
            for speaker, text in extended_utterances:
                duration = len(text.split()) * 0.3 + random.uniform(0.5, 1.5)  # Realistic speaking time
                utterances.append(TrainingUtterance(
                    utt_id=f"synth_{meeting_counter:04d}_{len(utterances):03d}",
                    speaker=speaker,
                    text=text,
                    start=time_offset,
                    end=time_offset + duration
                ))
                time_offset += duration + random.uniform(0.2, 0.8)  # Add pause
            
            # Split summary into sentences
            import re
            summary_sentences = re.split(r'[.!?]+', template['summary'])
            summary_sentences = [s.strip() for s in summary_sentences if s.strip()]
            
            meeting = TrainingMeeting(
                dataset='synthetic',
                meeting_id=f"synth_{meeting_counter:04d}",
                utterances=utterances,
                metadata={
                    'topic': template['topic'],
                    'num_speakers': len(set(u.speaker for u in utterances)),
                    'num_utterances': len(utterances),
                    'duration_minutes': time_offset / 60.0
                },
                reference_summary=template['summary'],
                reference_summary_sentences=summary_sentences
            )
            
            all_meetings.append(meeting)
            meeting_counter += 1
    
    # Shuffle meetings
    random.seed(42)  # For reproducibility
    random.shuffle(all_meetings)
    
    # Split into train/dev/test (80/10/10)
    n_total = len(all_meetings)
    n_train = int(0.8 * n_total)
    n_dev = int(0.1 * n_total)
    
    train_meetings = all_meetings[:n_train]
    dev_meetings = all_meetings[n_train:n_train+n_dev]
    test_meetings = all_meetings[n_train+n_dev:]
    
    logger.info(f"Split: {len(train_meetings)} train, {len(dev_meetings)} dev, {len(test_meetings)} test")
    
    # Apply labels with custom labeler (lower threshold for synthetic data)
    logger.info("Applying salience and action labels...")
    from data.labeling.salience_alignment import SalienceLabeler
    from data.labeling.weak_action_labeler import WeakActionLabeler
    
    salience_labeler = SalienceLabeler()
    # Use lower threshold (0.35) for action labeling to get realistic distribution
    action_labeler = WeakActionLabeler(threshold=0.35)
    
    train_meetings = salience_labeler.label_dataset(train_meetings)
    train_meetings = action_labeler.label_dataset(train_meetings)
    
    dev_meetings = salience_labeler.label_dataset(dev_meetings)
    dev_meetings = action_labeler.label_dataset(dev_meetings)
    
    test_meetings = salience_labeler.label_dataset(test_meetings)
    test_meetings = action_labeler.label_dataset(test_meetings)
    
    # Save
    output_dir = Path('data/processed/synthetic')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    write_jsonl(train_meetings, str(output_dir / 'train.jsonl'))
    write_jsonl(dev_meetings, str(output_dir / 'dev.jsonl'))
    write_jsonl(test_meetings, str(output_dir / 'test.jsonl'))
    
    logger.info(f"\n✓ Synthetic dataset created:")
    logger.info(f"  Train: {len(train_meetings)} meetings")
    logger.info(f"  Dev: {len(dev_meetings)} meetings")
    logger.info(f"  Test: {len(test_meetings)} meetings")
    logger.info(f"  Output: {output_dir}")
    
    # Print sample statistics
    total_sal = sum(sum(m.node_labels.salience) for m in train_meetings)
    total_act = sum(sum(m.node_labels.action) for m in train_meetings)
    total_utts = sum(len(m.utterances) for m in train_meetings)
    
    logger.info(f"\nLabel statistics (train set):")
    logger.info(f"  Salient utterances: {total_sal}/{total_utts} ({100*total_sal/total_utts:.1f}%)")
    logger.info(f"  Action utterances: {total_act}/{total_utts} ({100*total_act/total_utts:.1f}%)")


if __name__ == '__main__':
    # Generate 100 training meetings (20 per template type)
    generate_training_data(num_meetings_per_type=20)
