"""Share canonical identity codes and meaning labels without loading the HSM."""

COLORS = "RYGWB"
MEANINGS = (
    "good_touch",
    "play",
    "prompt",
    "finesse",
    "five_save",
    "two_save",
    "critical_save",
    "trash",
    "duplicated",
)
NOTE_LABELS = (
    "Grounded",
    "Good Touch",
    "Play",
    "Prompt",
    "Finesse",
    "5 Save",
    "2 Save",
    "Critical Save",
    "Trash",
    "Duplicated",
)

CLUE_MEANINGS = (
    ("Play", "play", "immediate_play"),
    ("5 Save", "five_save", "five_save"),
    ("2 Save", "two_save", "two_save"),
    ("Critical Save", "critical_save", "critical_save"),
)
PLAY_ROUTES = (
    ("Direct", "direct_route"),
    ("Prompt", "prompt_route"),
    ("Finesse", "finesse_route"),
)
DISCARD_TARGETS = (("Known trash", "known_trash"), ("Chop", "chop"))
DISCARD_CHECKS = (("Trash discard order", "trash_before_chop"),)
PLAY_CHECKS = (("Known playable", "known_playable"),)
CLUE_CHECKS = (
    ("Good Touch", "good_touch"),
    ("Good Touch Focus", "focus_good_touch"),
    ("Save Principle", "save_principle"),
    ("Minimum Value", "minimum_value"),
    ("Necessary Save Exception", "necessary_save_exception"),
)
