"""Stable H-Group rule, meaning, and evidence identities."""

from __future__ import annotations


from enum import IntEnum

NUM_CLASSIFIERS = 9
NUM_FOCUSED_MEANINGS = 4
NUM_EVIDENCE_FLAGS = 8


class Classifier(IntEnum):
    """Fixed hierarchy-resolved HSM Classification Rows."""

    FOCUSED_CLUE = 0
    PLAY_RESPONSE = 1
    PROMPT_RESPONSE = 2
    FINESSE_RESPONSE = 3
    GOOD_TOUCH = 4
    SAVE_PRINCIPLE = 5
    MCVP = 6
    EARLY_GAME = 7
    TRASH_BEFORE_CHOP = 8


class FocusedMeaning(IntEnum):
    """Peer meanings exposed for a focused clue action."""

    PLAY = 0
    FIVE_SAVE = 1
    TWO_SAVE = 2
    CRITICAL_SAVE = 3


class EvidenceFlag(IntEnum):
    """Fixed action-level HSM Semantic Evidence flags."""

    TEMPO = 0
    PLAY_READY = 1
    PLAY_WAITING = 2
    SAVE_PRINCIPLE_APPLIED = 3
    KNOWN_TRASH_DISCARD = 4
    CHOP_DISCARD = 5
    PLAY_PROMPT = 6
    PLAY_FINESSE = 7


class HSMApplicationRule(IntEnum):
    """Stable rule identities for numeric Convention Application declarations."""

    CARD_NOTE = 1
    PLAY_CONNECTION = 2
    CONNECTION_OBLIGATION = 3
    FOCUSED_ACTION_MEANING = 4
    ACTION_SEMANTIC_EVIDENCE = 5


class HSMApplicationMeaning(IntEnum):
    """Stable meaning identities for numeric Convention Applications."""

    PLAY_NOTE = 1
    READY_PLAY_NOTE = 2
    WAITING_PLAY_NOTE = 3
    FIVE_SAVE_NOTE = 4
    TWO_SAVE_NOTE = 5
    CRITICAL_SAVE_NOTE = 6
    PROMPT_NOTE = 7
    FINESSE_NOTE = 8
    GOOD_TOUCH_NOTE = 9
    CONNECTION_FOCUS = 16
    CONNECTION_PREREQUISITE = 17
    OBLIGATION_FOCUS = 18
    OBLIGATION_CANDIDATE = 19
    FOCUSED_PLAY = 32
    FOCUSED_FIVE_SAVE = 33
    FOCUSED_TWO_SAVE = 34
    FOCUSED_CRITICAL_SAVE = 35
    EVIDENCE_TEMPO = 48
    EVIDENCE_PLAY_READY = 49
    EVIDENCE_PLAY_WAITING = 50
    EVIDENCE_SAVE_PRINCIPLE_APPLIED = 51
    EVIDENCE_KNOWN_TRASH_DISCARD = 52
    EVIDENCE_CHOP_DISCARD = 53
    EVIDENCE_PLAY_PROMPT = 54
    EVIDENCE_PLAY_FINESSE = 55


class HSMApplicationSubjectKind(IntEnum):
    """Stable subject kinds for numeric Convention Applications."""

    STABLE_CARD = 1
    PLAY_CONNECTION = 2
    CONNECTION_OBLIGATION = 3
    CANONICAL_ACTION = 4
