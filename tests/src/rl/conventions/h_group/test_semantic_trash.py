# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check literal Trash knowledge without stored convention meanings.

Create a board where red one is already played. Verify both the discard decision
for an exactly known red one and the Trash note for an otherwise unclued card
that could still be red one.
"""

import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


@pytest.mark.jax
def test_owner_known_dead_card_is_trash_and_may_be_discarded() -> None:
    """Check that an exactly known played identity may be discarded.

    Give the actor exact red-one knowledge while red one is already on the
    fireworks. Evaluate its first-card discard and require a following result
    with no violation.
    """

    # Make the played identity exactly known and inspect its Trash classification and
    # discard permission.
    authority = semantic_cases.boundary(
        (24, 23, 22, 21, 19), fireworks=(1, 0, 0, 0, 0)
    )
    known_red_one = jnp.zeros((25,), dtype=jnp.float32).at[0].set(1)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(known_red_one)
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_unclued_card_projects_current_known_useless_identities() -> None:
    """Check that literal Grounded and Trash notes retain a played identity.

    Project a reset observer view on a board with red one already played. Read
    the actor's first-card notes and require red one in both the Grounded
    possibilities and the Trash mask.
    """

    # Project the unclued card and inspect its literal Grounded and already-played Trash
    # identities.
    authority = semantic_cases.boundary(
        (24, 23, 22, 21, 19), fireworks=(1, 0, 0, 0, 0)
    )
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    views, _ = authority_lib.project_safe_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        variant_limit=2,
    )
    notes = views.card_notes.masks[0, 0, 0, 0]

    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) & 1
    assert int(notes[int(hsm_types.CardNoteKind.TRASH)]) & 1
