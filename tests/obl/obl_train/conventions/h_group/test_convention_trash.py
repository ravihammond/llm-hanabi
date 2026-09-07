"""Convention Trash distinguishes own identification from other useful copies."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.types import CardNoteKind
from tests.obl.obl_train.conventions.h_group.test_prompt_connections import (
    _prompt_projection_case,
)


def _singleton_yellow_prompt_case() -> tuple[object, object, object]:
    """Build a Y3 Prompt with literal yellow knowledge and another promised Y4."""

    template, authority, topology = _prompt_projection_case(False)
    yellow_identities = (jnp.arange(25) // 5 == 1).astype(jnp.float32)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(yellow_identities),
        colors_revealed=authority.colors_revealed.at[0, 0, 0, 1].set(1),
        fireworks=authority.fireworks.at[0, 1, 0].set(1),
        player_hands=authority.player_hands.at[0, 0, 0]
        .set(jax.nn.one_hot(7, 25).reshape(5, 5))
        .at[0, 1, 0]
        .set(jax.nn.one_hot(8, 25).reshape(5, 5)),
    )
    state = HSM(topology).initialize(authority)
    route_fields = {
        field.name: getattr(template, field.name)
        for field in fields(template)
        if field.name.startswith("route_")
    }
    state = state.replace(**route_fields).replace(
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 8),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, 0, 0].set(1 << 7)
        ),
    )
    return state, authority, topology


@pytest.mark.jax
def test_own_prompt_exclusion_is_not_trash_but_other_promises_remain() -> None:
    """Learning Y3 cannot make Y5 trash; public Y1 and independently held Y4 are."""

    state, authority, topology = _singleton_yellow_prompt_case()
    views, _ = _project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )
    notes = views.card_notes.masks[0, 0, 0, 0]
    yellow_mask = sum(1 << identity for identity in range(5, 10))

    assert bool(views.variant_active[0, 0])
    assert int(notes[CardNoteKind.GROUNDED]) == yellow_mask
    assert int(views.semantic_identity_masks[0, 0, 0, 0]) == 1 << 7
    assert int(notes[CardNoteKind.PROMPT]) == 1 << 7
    assert int(notes[CardNoteKind.TRASH]) & (1 << 5)
    assert int(notes[CardNoteKind.TRASH]) & (1 << 8)
    assert not int(notes[CardNoteKind.TRASH]) & (1 << 9)
