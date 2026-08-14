"""Finite solver vocabulary shared by exact behavioral owners."""

from enum import IntEnum

NULL_ROW_ID = -1
NUM_CLASSIFIERS = 9


class DecisionKind(IntEnum):
    """Shared finite decision-domain kinds."""

    IDENTITY = 0
    BRANCH = 1
    WITNESS = 2
    OWNER = 3
    PROGRESS = 4


class KnowledgeFrameKind(IntEnum):
    """Observer and temporal viewpoints used by exact knowledge queries."""

    ONTIC = 0
    PRE_ACTION = 1
    COUNTERFACTUAL_POST_CLUE = 2
    CURRENT_ACTOR = 3


class KnowledgeQueryKind(IntEnum):
    """Exact assumption/refutation query kinds."""

    POSSIBLE = 0
    KNOWN = 1


class WitnessKind(IntEnum):
    """Connection witness kinds."""

    PROMPT = 0
    FINESSE = 1


class ProgressState(IntEnum):
    """Replay-derived Play-connection progress states."""

    WAITING = 0
    READY = 1
    SATISFIED = 2
    BROKEN = 3


class LicenseKind(IntEnum):
    """Action-license contributions before hierarchy resolution."""

    FOLLOW = 0
    VIOLATION = 1


class PhysicalPredicatePolarity(IntEnum):
    """Whether one physical atom requires membership or non-membership."""

    MATCH = 0
    EXCLUDE = 1


class PredicateFormulaKind(IntEnum):
    """Canonical typed nodes in a topologically ordered predicate formula."""

    PHYSICAL_SET = 0
    SOURCE_ACTIVE = 1
    NOT = 2
    AND = 3
    OR = 4


class OutputKind(IntEnum):
    """Fixed output reducer destinations."""

    CARD_NOTE = 0
    PLAY_CONNECTION = 1
    OBLIGATION = 2
    ACTION_CLASSIFICATION = 3
    FOCUSED_MEANING = 4
    SEMANTIC_EVIDENCE = 5
    CLUE_FOCUS = 6


class OutputSubjectKind(IntEnum):
    """Stable subject kinds used to scope exact semantic outputs."""

    STABLE_CARD = 1
    PLAY_CONNECTION = 2
    CONNECTION_OBLIGATION = 3
    CANONICAL_ACTION = 4
