# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check that established Plays keep their role in later connections.

Replay reported clues and build controlled supplier hands. Compare card notes
before and after new connections to check that existing Plays are reused without
adding unnecessary Prompts or useful promises.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import configuration
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import runtime as runtime_lib
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


@pytest.mark.jax
@pytest.mark.parametrize("established_role", [True, False], ids=["live-role", "identity-only"])
def test_retained_dead_identity_keeps_only_an_established_live_connection(established_role):
    """Connect R3 through an established R2 role without deleting retained R1.

    Args:
        established_role: Whether Alice's retained red knowledge still has a live role.
    """
    # Alice's R1 alternative survives as identity knowledge after R1 is played.
    hands = {0: (1, 7, 12, 17, 22), 1: (6, 8, 13, 18, 23),
             2: (5, 10, 15, 20, 2)}
    authority = semantic_cases.authority_boundary(3, hands, fireworks=(1, 0, 0, 0, 0))
    authority = complete_deck(authority, hands)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            (jnp.arange(25) < 5).astype(jnp.float32)
        ),
        colors_revealed=authority.colors_revealed.at[0, 0, 0, 0].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    role = (hsm_types.EvidenceKind.STRONG_POSITIVE if established_role
            else hsm_types.EvidenceKind.IDENTITY_ONLY)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(state.hand_card_ids[0, 0, 0]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(3),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(7),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, 0].set(int(role)),
    )
    profile = jax.jit(semantic_model.evaluate_actions_profiled, static_argnames=("topology",))(
        state, authority, jnp.asarray([[15]]), jnp.asarray([[True]]), machine.topology,
    )

    # Only the independently established live role licenses Cathy's delayed R3.
    assert int(profile.evidence.meaning_identities.delayed_play[0, 0]) == (
        4 if established_role else 0
    )
    assert not bool(jnp.any(profile.result.capacity_overflow))


def _card_notes(
    report: report_lib.BoundaryReport, seat: int, slot: int
) -> dict[str, int]:
    """Read the named notes for one card from a profiler report.

    Find the belief row matching the physical seat and hand slot. Convert its
    note list into a dictionary mapping each displayed label to its identity
    mask.

    Args:
        report: Completed profiler report containing the card or legal action
            being inspected.
        seat: Physical player seat containing the requested card.
        slot: Current hand slot of the requested card.

    Returns:
        A dictionary mapping each displayed card-note label to its identity
        mask.
    """

    # Find the requested physical card and return its named profiler notes.
    card = next(
        row
        for row in report.beliefs
        if row["seat"] == seat and row["hand_slot"] == slot
    )
    return {note["label"]: note["identity_mask"] for note in card["notes"]}


def _action(
    report: report_lib.BoundaryReport, action_id: int
) -> dict[str, Any]:
    """Read one legal action row from a profiler report.

    Search the report's stored action rows for the requested action ID. Return
    that existing row so tests inspect the same classification and evidence
    shown to users.

    Args:
        report: Completed profiler report containing the card or legal action
            being inspected.
        action_id: Legal action ID whose existing report row is returned.

    Returns:
        The report's existing dictionary for the requested legal action.
    """

    # Select the requested legal-action row from the report.
    return next(row for row in report.actions if row["action_id"] == action_id)


@pytest.mark.jax
def test_blue_one_narrows_good_touch_for_each_observer() -> None:
    """Check that a blue connection narrows its established B1 supplier.

    Replay to Cathy's blue clue, check its direct connection, and apply it.
    Inspect Bob and Donald's notes for the exact B1 Play and Good Touch meaning,
    with no new Prompt and no premature B2 readiness.
    """

    # Establish the blue connection and inspect each observer’s narrowed blue-one
    # supplier knowledge.
    runtime = runtime_lib.BoundaryRuntime(
        configuration.parse_args(
            [
                "--inspect-boundary",
                "--num-players",
                "5",
                "--seed",
                "0",
                "--turn",
                "0",
            ]
        )
    )
    for action_id in (28, 7, 9, 4, 14, 46, 4):
        runtime.advance(action_id)
    clue = _action(runtime.inspect(), 12)
    assert clue["follows"] and not clue["violations"]
    assert clue["direct_route"] and not clue["prompt_route"]
    runtime.advance(12)
    views, _ = semantic_cases.project_views(
        runtime.state,
        boundary_inspection.batch(runtime.authority),
        jnp.asarray([[0]], dtype=jnp.int32),
        runtime.topology,
        all_outer=True,
        variant_limit=runtime.state.variant_outer.shape[1],
    )
    assert not bool(jnp.any(runtime.state.capacity_overflow))
    for observer in (1, 3):
        notes, ready = semantic_cases.observer_card_notes(views, observer)
        bob = notes[1, 1]
        assert int(bob[hsm_types.CardNoteKind.GROUNDED]) == sum(
            1 << identity for identity in (0, 10, 15, 20)
        )
        assert int(bob[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1 << 20
        assert int(bob[hsm_types.CardNoteKind.PLAY]) == 1 << 20
        assert int(bob[hsm_types.CardNoteKind.PROMPT]) == 0
        assert int(bob[hsm_types.CardNoteKind.TRASH]) == 1 << 10
        if observer == 3:
            assert int(notes[3, 0, hsm_types.CardNoteKind.PLAY]) == 1 << 21
            assert int(ready[3, 0, 0]) == 0


@pytest.mark.jax
@pytest.mark.parametrize(
    "kind", [hsm_types.RouteKind.PLAY, hsm_types.RouteKind.PROMPT]
)
@pytest.mark.parametrize("force_first", [False, True])
def test_promised_suppliers_retain_alternatives_until_an_independent_promise(
    kind: hsm_types.RouteKind, force_first: bool
) -> None:
    """Check supplier alternatives before and after an independent promise.

    Give both R1 candidates their original useful meanings and choose a Play or
    Prompt role. Optionally force the first candidate to B1, then compare
    supported identities and note types while literal Grounded stays unchanged.

    Args:
        kind: Play or Prompt role assigned to the shared R1 prerequisite.
        force_first: Whether an independent B1 promise excludes the first card
            as the R1 supplier.
    """

    # Compare supplier alternatives before and after adding the independent promise.
    state, authority, topology = semantic_cases.prompt_projection_case(
        force_first
    )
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
    views, _ = semantic_cases.project_views(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=1
    )
    notes, _ = semantic_cases.observer_card_notes(views, observer=0)
    expected = [1 << 20, 1] if force_first else original

    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == expected
    assert notes[0, :2, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == expected
    assert notes[0, :2, hsm_types.CardNoteKind.GROUNDED].tolist() == original
    prompt = [0, 1] if force_first else [1, 1]
    assert notes[0, :2, hsm_types.CardNoteKind.PROMPT].tolist() == (
        prompt if kind == hsm_types.RouteKind.PROMPT else [0, 0]
    )


@pytest.mark.jax
def test_established_yellow_two_is_not_reissued_as_a_prompt() -> None:
    """Check that the Y2 predecessor stays an established Play.

    Replay Alice's Y4 connection and inspect Bob's Y2, Donald's Y3, and Emily's
    Y4. Check that Bob's response follows as direct Play while only Donald
    receives the new Prompt.
    """

    # Inspect the existing yellow-two predecessor and retain its established Play
    # meaning.
    report = boundary_inspection.inspect_boundary(
        configuration.parse_args(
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
    """Check that a waiting Play can support a later connection.

    Start with Cathy's waiting R3 and let her clue Alice's R4. Apply the clue
    and check that Cathy's R3 keeps its Play note without a Prompt note or
    immediate readiness.
    """

    # Use the waiting Play in the later connection without adding a new Prompt meaning.
    state, authority, topology = semantic_cases.future_prompt_reuse_case()
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 0].set(
            jax.nn.one_hot(3, 25).reshape(5, 5)
        ),
        cur_player_idx=jnp.asarray([[0.0, 0.0, 1.0]]),
    )
    machine = h_group.HSM(topology)
    after = semantic_cases.after_clue(
        authority, next_player=0, target=0, color=0
    )
    update = machine.step_selected(
        state,
        authority,
        after,
        jnp.asarray([10]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = authority_lib.project_safe_actions(
        update.next_state,
        after,
        jnp.asarray([[0]]),
        topology,
        all_outer=True,
        variant_limit=3,
    )

    assert update.follows.tolist() == [True]
    assert not bool(jnp.any(update.capacity_overflow))
    assert (
        int(views.card_notes.masks[0, 2, 2, 0, hsm_types.CardNoteKind.PLAY])
        == 4
    )
    assert (
        int(views.card_notes.masks[0, 2, 2, 0, hsm_types.CardNoteKind.PROMPT])
        == 0
    )
    assert int(views.card_notes.ready_masks[0, 2, 2, 0, 0]) == 0


def _duplicate_supplier_boundary() -> object:
    """Build one known R1 and one ambiguous red duplicate.

    Create Bob's hand with two physical R1s. Give the first exact R1 knowledge,
    leave the second as R1/R3, and mark both with positive red clues.

    Returns:
        A size-one batched three-player engine state with Bob's known and
        ambiguous red cards.
    """

    # Prepare the known red-one supplier beside its ambiguous red duplicate.
    authority = semantic_cases.authority_boundary(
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
def test_established_supplier_keeps_other_candidates_unplayable() -> None:
    """Check that a known supplier cannot license its ambiguous duplicate.

    Project Bob's exact and ambiguous red cards, then accept a connection using
    the established R1. Check that the unknown card keeps R1/R3 possibilities
    and gains no Play meaning.
    """

    # Establish the supplier and check that its ambiguous duplicate does not inherit
    # play permission.
    authority = _duplicate_supplier_boundary()
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    before, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.asarray([[15]]),
        machine.topology,
        all_outer=True,
        variant_limit=3,
    )
    assert bool(before.variant_active[0, 0])
    assert before.semantic_identity_masks[0, 0, 1, :2].tolist() == [1, 5]
    assert (
        int(before.card_notes.masks[0, 0, 1, 1, hsm_types.CardNoteKind.PLAY])
        == 0
    )

    after = semantic_cases.after_clue(
        authority, next_player=1, target=2, color=0
    )
    update = machine.step_selected(
        state,
        authority,
        after,
        jnp.asarray([15]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = authority_lib.project_safe_actions(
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
    assert (
        int(views.card_notes.masks[0, 0, 1, 1, hsm_types.CardNoteKind.PLAY])
        == 0
    )


@pytest.mark.jax
def test_literal_duplicate_suppliers_gain_no_useful_promises() -> None:
    """Check that known duplicate suppliers keep ordinary copy counts.

    Make both red cards literally known R1 and apply the connected clue. Check
    their Play notes in two observer views and require both copies to be
    Duplicated and Ready Play without adding useful promises or Prompt duties.
    """

    # Inspect the literally known duplicates and retain ordinary copy counts without
    # useful promises.
    authority = _duplicate_supplier_boundary()
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, :2].set(
            jax.nn.one_hot(0, 25)
        )
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    after = semantic_cases.after_clue(
        authority, next_player=1, target=2, color=0
    )
    update = jax.jit(machine.step_selected)(
        state,
        authority,
        after,
        jnp.asarray([15]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = semantic_cases.project_views(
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
        notes, ready = semantic_cases.observer_card_notes(views, observer)
        assert notes[1, :2, hsm_types.CardNoteKind.GROUNDED].tolist() == [1, 1]
        assert notes[1, :2, hsm_types.CardNoteKind.PLAY].tolist() == [1, 1]
        assert notes[1, :2, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == [
            0,
            0,
        ]
        assert notes[1, :2, hsm_types.CardNoteKind.PROMPT].tolist() == [0, 0]
        assert notes[1, :2, hsm_types.CardNoteKind.DUPLICATED].tolist() == [1, 1]
        assert ready[1, :2, 0].tolist() == [1, 1]
