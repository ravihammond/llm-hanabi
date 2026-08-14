"""Own focused-clue licenses and the composed clue license bound."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_HAND_SIZE
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import LicenseKind
from ..meaning import Classifier
from .context import ActionLocalClueContext
from .good_touch import good_touch_license_capacity
from .license_storage import append_rule_licenses
from .mcvp import mcvp_license_capacity
from .save_principle import save_principle_license_capacity


def _focused_clue_license_capacity(num_players: int) -> int:
    """Return ordinary and guarded focused-clue license capacity."""

    return 2 + 2 * 5 * (num_players + 1)


def clue_action_license_capacity(num_players: int, hand_size: int) -> int:
    """Compose the exact capacities owned by each clue rule family."""

    return (
        _focused_clue_license_capacity(num_players)
        + good_touch_license_capacity(num_players, hand_size)
        + save_principle_license_capacity(num_players)
        + mcvp_license_capacity()
    )


def append_focused_clue_licenses(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    clue: ActionLocalClueContext,
    peer_meaning_by_identity: jnp.ndarray,
    physical_predicate_set_ids: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Construct direct and guarded focused-clue licenses."""

    domain = clue.outer_focus_post_clue_identity_domain
    follow_domain = domain & jnp.bitwise_or.reduce(
        jnp.where(peer_meaning_by_identity, clue.identity_bits, jnp.uint32(0))
    )
    violation_domain = domain & ~follow_domain
    ordinary_valid = jnp.asarray(
        (clue.valid & (follow_domain != 0), clue.valid & (violation_domain != 0)),
        dtype=jnp.bool_,
    )
    ordinary_cards = (
        jnp.full((2, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(clue.focus_card_id)
    )
    ordinary_masks = (
        jnp.zeros((2, MAX_HAND_SIZE), dtype=jnp.uint32)
        .at[0, 0]
        .set(follow_domain)
        .at[1, 0]
        .set(violation_domain)
    )
    set_ids = physical_predicate_set_ids.reshape(-1)
    set_valid = set_ids >= 0
    guarded_valid = jnp.repeat(set_valid, 2)
    guarded_positive = jnp.tile(
        jnp.asarray((True, False), dtype=jnp.bool_), set_ids.size
    )
    guarded_kind = jnp.tile(
        jnp.asarray(
            (int(LicenseKind.FOLLOW), int(LicenseKind.VIOLATION)),
            dtype=jnp.uint8,
        ),
        set_ids.size,
    )
    guarded_sets = jnp.repeat(set_ids, 2)
    valid = jnp.concatenate((ordinary_valid, guarded_valid))
    empty_guarded_cards = jnp.full(
        (guarded_valid.size, MAX_HAND_SIZE), -1, dtype=jnp.int32
    )
    empty_guarded_masks = jnp.zeros(
        (guarded_valid.size, MAX_HAND_SIZE), dtype=jnp.uint32
    )
    return append_rule_licenses(
        program,
        root_boundary=request.target_boundary,
        valid=valid,
        positive=jnp.concatenate((jnp.ones((2,), dtype=jnp.bool_), guarded_positive)),
        action_id=jnp.full(valid.shape, clue.action_id, dtype=jnp.int16),
        classifier_id=jnp.full(
            valid.shape, int(Classifier.FOCUSED_CLUE), dtype=jnp.int8
        ),
        kind=jnp.concatenate(
            (
                jnp.asarray(
                    (int(LicenseKind.FOLLOW), int(LicenseKind.VIOLATION)),
                    dtype=jnp.uint8,
                ),
                guarded_kind,
            )
        ),
        physical_card_ids=jnp.concatenate((ordinary_cards, empty_guarded_cards)),
        physical_identity_masks=jnp.concatenate((ordinary_masks, empty_guarded_masks)),
        physical_predicate_set_ids=jnp.concatenate(
            (jnp.full((2,), -1, dtype=jnp.int32), guarded_sets)
        ),
    )
