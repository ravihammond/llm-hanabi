# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check expendability without using the target card's own Prompt restriction.

Build a yellow Prompt and inspect the possible identities of its own card. Check
that public progress establishes Trash and another promise establishes Duplicated while the
target's own restriction does not.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


def _singleton_yellow_prompt_case() -> tuple[object, object, object]:
    """Build a Y3 Prompt with broad yellow knowledge and a Y4 focus.

    Reuse the stored Prompt layout, mark Y1 as played, and give the supplier
    only literal yellow knowledge. Set the required identity to Y3 and the
    connected focus to Y4.

    Returns:
        A tuple (state, authority, topology) with the stored Prompt, size-one
        batched engine state, and game layout.
    """

    # Prepare the yellow-three Prompt with broad yellow knowledge and a yellow-four
    # focus.
    template, authority, topology = semantic_cases.prompt_projection_case(False)
    yellow_identities = (jnp.arange(25) // 5 == 1).astype(jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            yellow_identities
        ),
        colors_revealed=authority.colors_revealed.at[0, 0, 0, 1].set(1),
        fireworks=authority.fireworks.at[0, 1, 0].set(1),
        player_hands=authority.player_hands.at[0, 0, 0]
        .set(jax.nn.one_hot(7, 25).reshape(5, 5))
        .at[0, 1, 0]
        .set(jax.nn.one_hot(8, 25).reshape(5, 5)),
    )
    state = h_group.HSM(topology).initialize(authority)
    route_fields = {
        field.name: getattr(template, field.name)
        for field in dataclasses.fields(template)
        if field.name.startswith("route_")
    }
    state = candidate_storage.update(state.replace(**route_fields),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 8),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, 0].set(1 << 7)
        ),
    )
    return state, authority, topology


@pytest.mark.jax
def test_own_prompt_exclusion_is_not_trash_but_other_promises_remain() -> None:
    """Check that a Prompt does not make its other identities Trash.

    Project the controlled yellow supplier and compare broad Grounded with exact
    Y3 convention support. Check played Y1 Trash and promised Y4 Duplicated while
    Y5 remains potentially useful.
    """

    # Remove the target’s own Prompt restriction and inspect support still justified by
    # other promises.
    state, authority, topology = _singleton_yellow_prompt_case()
    views, _ = authority_lib.project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )
    notes = views.card_notes.masks[0, 0, 0, 0]
    yellow_mask = sum(1 << identity for identity in range(5, 10))

    assert bool(views.variant_active[0, 0])
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) == yellow_mask
    assert int(views.semantic_identity_masks[0, 0, 0, 0]) == 1 << 7
    assert int(notes[hsm_types.CardNoteKind.PROMPT]) == 1 << 7
    assert int(notes[hsm_types.CardNoteKind.TRASH]) & (1 << 5)
    assert int(notes[hsm_types.CardNoteKind.DUPLICATED]) & (1 << 8)
    assert not int(notes[hsm_types.CardNoteKind.TRASH]) & (1 << 9)
    assert not int(notes[hsm_types.CardNoteKind.DUPLICATED]) & (1 << 9)
