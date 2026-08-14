"""Own the optional default-off Minimum Clue Value Principle."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_HAND_SIZE
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind
from ..meaning import Classifier
from .context import ActionLocalClueContext
from .license_storage import append_rule_licenses


def mcvp_license_capacity() -> int:
    """Return the enabled MCVP follow-and-violation row capacity."""

    return 2


def append_mcvp(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    known_trash: jnp.ndarray,
    hand_good_touch_masks: jnp.ndarray,
    hand_bad_touch_masks: jnp.ndarray,
    selected_peer_meaning: jnp.ndarray,
    selected_connection: jnp.ndarray,
    tempo: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Construct and emit MCVP rows only when its static option is enabled."""

    focus_selector = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32) == clue.focus_slot
    side_future_play = (hand_good_touch_masks != 0) & (hand_bad_touch_masks == 0)
    valuable_new = jnp.any(
        clue.newly_touched
        & ~known_trash
        & ((focus_selector & selected_peer_meaning) | side_future_play)
    )
    follows = (valuable_new | selected_connection) & ~tempo
    active = clue.valid & request.mcvp_enabled
    valid = jnp.asarray((active & follows, active & ~follows), dtype=jnp.bool_)
    empty_cards = jnp.full((2, MAX_HAND_SIZE), -1, dtype=jnp.int32)
    empty_masks = jnp.zeros((2, MAX_HAND_SIZE), dtype=jnp.uint32)
    return append_rule_licenses(
        program,
        root_boundary=request.target_boundary,
        valid=valid,
        positive=jnp.ones(valid.shape, dtype=jnp.bool_),
        action_id=jnp.full(valid.shape, clue.action_id, dtype=jnp.int16),
        classifier_id=jnp.full(valid.shape, int(Classifier.MCVP), dtype=jnp.int8),
        kind=jnp.asarray(
            (int(LicenseKind.FOLLOW), int(LicenseKind.VIOLATION)),
            dtype=jnp.uint8,
        ),
        physical_card_ids=empty_cards,
        physical_identity_masks=empty_masks,
        physical_predicate_set_ids=jnp.full(valid.shape, -1, dtype=jnp.int32),
    )
