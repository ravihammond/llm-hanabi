"""Established plays retain their role in connected Play clues."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.profiler.configuration import parse_args
from obl.obl_train.conventions.h_group.profiler.inspection import (
    _batch,
    inspect_boundary,
)
from obl.obl_train.conventions.h_group.profiler.report import BoundaryReport
from obl.obl_train.conventions.h_group.profiler.runtime import BoundaryRuntime
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import CardNoteKind, RouteKind
from tests.obl.obl_train.conventions.h_group.test_conditional_side_touches import (
    _observer_card_notes,
    _project_views,
)
from tests.obl.obl_train.conventions.h_group.test_prompt_connections import (
    _future_prompt_reuse_case,
    _prompt_projection_case,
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
def test_established_blue_one_narrows_existing_good_touch_for_each_observer() -> None:
    """Cathy's Direct B2 clue identifies Bob's promised B1 without a Prompt."""

    runtime = BoundaryRuntime(
        parse_args(
            ["--inspect-boundary", "--num-players", "5", "--seed", "0", "--turn", "0"]
        )
    )
    for action_id in (28, 7, 9, 4, 14, 46, 4):
        runtime.advance(action_id)
    clue = _action(runtime.inspect(), 12)
    assert clue["follows"] and not clue["violations"]
    assert clue["direct_route"] and not clue["prompt_route"]
    runtime.advance(12)
    views, _ = _project_views(
        runtime.state,
        _batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32),
        runtime.topology,
        all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )
    assert not bool(jnp.any(runtime.state.capacity_overflow))
    for observer in (1, 3):
        notes, ready = _observer_card_notes(views, observer)
        bob = notes[1, 1]
        assert int(bob[CardNoteKind.GROUNDED]) == sum(
            1 << identity for identity in (0, 10, 15, 20)
        )
        assert int(bob[CardNoteKind.GOOD_TOUCH]) == 1 << 20
        assert int(bob[CardNoteKind.PLAY]) == 1 << 20
        assert int(bob[CardNoteKind.PROMPT]) == 0
        assert int(bob[CardNoteKind.TRASH]) == 1 << 10
        if observer == 3:
            assert int(notes[3, 0, CardNoteKind.PLAY]) == 1 << 21
            assert int(ready[3, 0, 0]) == 0


@pytest.mark.jax
@pytest.mark.parametrize("kind", [RouteKind.PLAY, RouteKind.PROMPT])
@pytest.mark.parametrize("force_first", [False, True])
def test_promised_suppliers_retain_alternatives_until_an_independent_promise(
    kind: RouteKind, force_first: bool
) -> None:
    """Either promised card can supply R1 until an independent B1 selects it."""

    state, authority, topology = _prompt_projection_case(force_first)
    original = [(1 << 0) | (1 << 20), (1 << 0) | (1 << 10)]
    state = state.replace(
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(kind)
        ),
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            state.hand_card_ids[0, 0, :2]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray(original, dtype=jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(1),
    )
    views, _ = _project_views(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )
    notes, _ = _observer_card_notes(views, observer=0)
    expected = [1 << 20, 1] if force_first else original

    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == expected
    assert notes[0, :2, CardNoteKind.GOOD_TOUCH].tolist() == expected
    assert notes[0, :2, CardNoteKind.GROUNDED].tolist() == original
    prompt = [0, 1] if force_first else [1, 1]
    assert notes[0, :2, CardNoteKind.PROMPT].tolist() == (
        prompt if kind == RouteKind.PROMPT else [0, 0]
    )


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


@pytest.mark.jax
def test_literal_only_duplicate_suppliers_do_not_acquire_useful_promises() -> None:
    """Two literally known R1 suppliers remain valid ordinary duplicate copies."""

    authority = _duplicate_supplier_boundary()
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, :2].set(jax.nn.one_hot(0, 25))
    )
    machine = HSM(Topology.standard(3))
    state = machine.initialize(authority)
    after = _after_clue(authority, next_player=1, target=2, color=0)
    update = machine.step_selected(
        state,
        authority,
        after,
        jnp.asarray([15]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = _project_views(
        update.next_state,
        after,
        jnp.asarray([[5]]),
        machine.topology,
        all_outer=True,
        variant_limit=update.next_state.variant_outer.shape[1],
    )

    assert update.follows.tolist() == [True]
    assert not bool(jnp.any(update.capacity_overflow))
    suppliers = state.hand_card_ids[0, 1, :2]
    assert not bool(jnp.any(views.grounding.stable_promised[..., suppliers]))
    for observer in (0, 1):
        notes, _ = _observer_card_notes(views, observer)
        assert notes[1, :2, CardNoteKind.GROUNDED].tolist() == [1, 1]
        assert notes[1, :2, CardNoteKind.PLAY].tolist() == [1, 1]
        assert notes[1, :2, CardNoteKind.GOOD_TOUCH].tolist() == [0, 0]
        assert notes[1, :2, CardNoteKind.PROMPT].tolist() == [0, 0]
        assert notes[1, :2, CardNoteKind.TRASH].tolist() == [0, 0]
