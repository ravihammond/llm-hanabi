"""Established plays retain their role in connected Play clues."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.profiler.configuration import parse_args
from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
from obl.obl_train.conventions.h_group.profiler.report import BoundaryReport
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import CardNoteKind
from tests.obl.obl_train.conventions.h_group.test_prompt_connections import (
    _future_prompt_reuse_case,
)
from tests.obl.obl_train.conventions.h_group.test_semantic_examples import (
    _after_clue,
    _authority_boundary,
)


def _card_notes(report: BoundaryReport, seat: int, slot: int) -> dict[str, int]:
    """Return the public card notes at one physical seat and hand slot."""

    card = next(
        row
        for row in report.beliefs
        if row["seat"] == seat and row["hand_slot"] == slot
    )
    return {note["label"]: note["identity_mask"] for note in card["notes"]}


def _action(report: BoundaryReport, action_id: int) -> dict[str, Any]:
    """Return the retained public classification for one legal action."""

    return next(row for row in report.actions if row["action_id"] == action_id)


@pytest.mark.jax
def test_established_yellow_two_is_not_reissued_as_a_prompt() -> None:
    """Alice's Y4 clue prompts Donald's Y3 while Bob retains his direct Y2 Play."""

    report = inspect_boundary(
        parse_args(
            [
                "--inspect-boundary",
                "--preset-actions",
                "28,7,9,4,14,46",
                "--num-players",
                "5",
                "--seed",
                "0",
                "--turn",
                "6",
            ]
        )
    )
    bob = _card_notes(report, seat=1, slot=0)
    donald = _card_notes(report, seat=3, slot=1)
    emily = _card_notes(report, seat=4, slot=0)
    bob_play = _action(report, 4)
    play_reasons = {
        fact["label"]: fact["established"]
        for fact in bob_play["explanations"][0]["facts"]
    }

    assert bob["Play"] == 1 << 6
    assert bob.get("Prompt", 0) == 0
    assert donald["Prompt"] == 1 << 7
    assert donald["Good Touch"] == 1 << 7
    assert donald["Trash"] == (1 << 5) | (1 << 6) | (1 << 8)
    assert emily["Play"] == 1 << 8
    assert not _action(report, 19)["direct_route"]
    assert bob_play["follows"] and not bob_play["violations"]
    assert play_reasons["Direct"] and not play_reasons["Prompt"]
    assert not report.existing_capacity_overflow
    assert report.hsm_call_count == 1


@pytest.mark.jax
def test_waiting_play_is_reused_without_becoming_a_new_prompt() -> None:
    """Cathy's accepted delayed R3 stays Play when she connects Alice's R4."""

    state, authority, topology = _future_prompt_reuse_case()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            jax.nn.one_hot(3, 25).reshape(5, 5)
        ),
        cur_player_idx=jnp.asarray([[0.0, 0.0, 1.0]]),
    )
    machine = HSM(topology)
    after = _after_clue(authority, next_player=0, target=0, color=0)
    update = machine.step_selected(
        state,
        authority,
        after,
        jnp.asarray([10]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_safe_actions(
        update.next_state,
        after,
        jnp.asarray([[0]]),
        topology,
        all_outer=True,
        variant_limit=3,
    )

    assert update.follows.tolist() == [True]
    assert not bool(jnp.any(update.capacity_overflow))
    assert int(views.card_notes.masks[0, 2, 2, 0, CardNoteKind.PLAY]) == 4
    assert int(views.card_notes.masks[0, 2, 2, 0, CardNoteKind.PROMPT]) == 0
    assert int(views.card_notes.ready_masks[0, 2, 2, 0, 0]) == 0


def _duplicate_supplier_boundary() -> object:
    """Return literal-only clues with one known R1 and an ambiguous duplicate."""

    authority = _authority_boundary(
        3,
        {
            0: (2, 8, 13, 18, 23),
            1: (0, 0, 12, 17, 22),
            2: (1, 6, 11, 16, 21),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    known_one = jax.nn.one_hot(0, 25)
    unknown_red = known_one + jax.nn.one_hot(2, 25)
    return authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, :2].set(
            jnp.stack((known_one, unknown_red))
        ),
        colors_revealed=authority.colors_revealed.at[0, 1, :2, 0].set(1),
    )


@pytest.mark.jax
def test_established_supplier_does_not_give_play_meaning_to_another_candidate() -> None:
    """Alice cannot transfer Bob's known R1 Play evidence to his unknown duplicate."""

    authority = _duplicate_supplier_boundary()
    machine = HSM(Topology.standard(3))
    state = machine.initialize(authority)
    before, _ = _project_safe_actions(
        state,
        authority,
        jnp.asarray([[15]]),
        machine.topology,
        all_outer=True,
        variant_limit=3,
    )
    assert bool(before.variant_active[0, 0])
    assert before.semantic_identity_masks[0, 0, 1, :2].tolist() == [1, 5]
    assert int(before.card_notes.masks[0, 0, 1, 1, CardNoteKind.PLAY]) == 0

    after = _after_clue(authority, next_player=1, target=2, color=0)
    update = machine.step_selected(
        state,
        authority,
        after,
        jnp.asarray([15]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_safe_actions(
        update.next_state,
        after,
        jnp.asarray([[5]]),
        machine.topology,
        all_outer=True,
        variant_limit=3,
    )

    assert update.follows.tolist() == [True]
    assert not bool(jnp.any(update.capacity_overflow))
    assert bool(views.variant_active[0, 0])
    assert int(views.semantic_identity_masks[0, 0, 1, 1]) == 5
    assert int(views.card_notes.masks[0, 0, 1, 1, CardNoteKind.PLAY]) == 0
