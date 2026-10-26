"""Name the independent rule columns retained by canonical inspection."""

import enum


class RuleKind(enum.IntEnum):
    """Preserve rule order while keeping raw reasons separate from verdicts."""

    FOCUSED_CLUE = 0
    PLAY_RESPONSE = 1
    PROMPT_RESPONSE = 2
    FINESSE_RESPONSE = 3
    GOOD_TOUCH = 4
    SAVE_PRINCIPLE = 5
    EARLY_GAME = 6
    DISCARD = 7


NUM_RULES = len(RuleKind)
