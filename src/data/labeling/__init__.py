"""Labeling modules for training data"""

from .salience_alignment import SalienceLabeler
from .weak_action_labeler import WeakActionLabeler, label_with_both

__all__ = [
    'SalienceLabeler',
    'WeakActionLabeler',
    'label_with_both',
]
