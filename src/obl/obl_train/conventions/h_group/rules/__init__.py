"""Pure Milestone 3 H-Group rule helpers.

These helpers encode the doc-faithful rule logic for focus resolution, public
chop resolution, unified play-clue interpretation, and focused save-family
interpretation. They are intentionally pure and side-effect free so reducer
integration can stay thin and testable.
"""

from .chop import ChopResolution, is_discard_of_actual_chop, resolve_public_chop
from .focus import FocusResolution, resolve_clue_focus
from .play_clues import (
    PlayClueInterpretation,
    compute_delayed_play_mask,
    compute_direct_play_mask,
    derive_play_clue_masks,
)
from .save_clues import (
    SaveInterpretation,
    compute_critical_save_mask,
    compute_five_save_mask,
    compute_two_save_mask,
    derive_save_family_masks,
)

__all__ = [
    "ChopResolution",
    "FocusResolution",
    "PlayClueInterpretation",
    "SaveInterpretation",
    "compute_critical_save_mask",
    "compute_delayed_play_mask",
    "compute_direct_play_mask",
    "compute_five_save_mask",
    "compute_two_save_mask",
    "derive_play_clue_masks",
    "derive_save_family_masks",
    "is_discard_of_actual_chop",
    "resolve_clue_focus",
    "resolve_public_chop",
]
