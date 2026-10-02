# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check clue value separately from final action and discard decisions.

Build clues with new useful cards, repeated information, and possible
connections. Compare Minimum Value across actor interpretations and real
reports, then check which following alternatives can block an Early Game Chop
discard.
"""

from __future__ import annotations

import functools
import json

import jax
import jax.numpy as jnp
import pytest

from rl.hsm_profiler import configuration
from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text
from rl.hsm_profiler import runtime as runtime_lib
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)

_TEMPO_PREFIX = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5)


@functools.lru_cache
def _profile_action(num_players: int):
    """Prepare a cached profiler evaluator for one player count.

    Bind the standard game layout to the profiler evaluator and wrap it in JIT.
    Reuse the same callable for later clue and discard queries with that player
    count.

    Args:
        num_players: Player count selecting the cached standard HSM layout.

    Returns:
        A cached JIT-wrapped evaluator returning classification and profiler
        evidence for matching game shapes.
    """

    # Build the detailed evaluator once for each requested player count.
    return jax.jit(
        functools.partial(
            semantic_model.evaluate_actions_profiled,
            topology=game_topology.Topology.standard(num_players),
        )
    )


def _inspect(state, authority, action: int):
    """Evaluate one enabled action through the profiler evaluator.

    Read the player count from the supplied game state. Build a size-one action
    matrix with legality true and call the cached evaluator using the matching
    HSM state.

    Args:
        state: HSM memory for the controlled clue or discard query.
        authority: Size-one batched engine state matching the HSM memory.
        action: Legal action ID to evaluate with profiler evidence.

    Returns:
        ProfiledClassification with one game and one queried action.
    """

    # Evaluate the supplied action mask at the current profiler boundary.
    num_players = authority.player_hands.shape[1]
    return _profile_action(num_players)(
        state, authority, jnp.asarray([[action]]), jnp.asarray([[True]])
    )


@functools.lru_cache
def _selected_step(num_players: int):
    """Prepare a cached selected update for one player count.

    Create an HSM with the standard player layout and wrap its selected step in
    JIT. Cache the callable so real clue and discard transitions can reuse it.

    Args:
        num_players: Player count selecting the cached standard HSM layout.

    Returns:
        A cached JIT-wrapped callable using the HSM.step_selected interface.
    """

    # Build the selected-action update once for each requested player count.
    return jax.jit(
        h_group.HSM(game_topology.Topology.standard(num_players)).step_selected
    )


def _finesse_boundary(focus_rank: int = 1):
    """Build a re-clued red focus with an available R1 Finesse.

    Place the chosen red focus in Cathy's hand and an unclued R1 at Bob's
    Finesse position. Give Cathy a positive rank clue, return the turn to Alice,
    and initialize the HSM.

    Args:
        focus_rank: Zero-based red focus rank: one for R2 or two for R3.

    Returns:
        A tuple (state, authority) containing the initialized HSM and size-one
        batched three-player engine state.
    """

    # Prepare the repeated red clue with a ready rank-one Finesse supplier.
    authority = semantic_cases.authority_boundary(
        3,
        {
            0: (3, 8, 13, 18, 23),
            1: (4, 9, 14, 19, 0),
            2: (focus_rank, 7, 12, 17, 22),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = semantic_cases.after_clue(
        authority, next_player=0, target=2, rank=focus_rank
    )
    machine = h_group.HSM(game_topology.Topology.standard(3))
    return machine.initialize(authority), authority


def _variant_boundary(*, different_ranks=False, memberships=(1, 4)):
    """Build interpretations that disagree on which cards are gotten.

    Create red and yellow connections with different Finesse memberships across
    two actor interpretations. Optionally use different prerequisite ranks so
    the same clue cannot add value in both views.

    Args:
        different_ranks: Whether to use a Y2 prerequisite instead of Y1,
            requiring a different rank clue from R1.
        memberships: Two Route membership bit masks selecting which actor
            interpretations already have each Finesse card gotten.

    Returns:
        A tuple (state, authority) containing two actor interpretations and the
        size-one batched two-player engine state.
    """

    # Create interpretations that disagree about which cards have already been gotten.
    second = 6 if different_ranks else 5
    authority = semantic_cases.authority_boundary(
        2,
        {0: (1, second + 1, 13, 17, 22), 1: (0, second, 12, 18, 23)},
        fireworks=(0, int(different_ranks), 0, 0, 0),
    )
    for rank in sorted({1, (second + 1) % 5}):
        authority = semantic_cases.after_clue(
            authority, next_player=0, target=0, rank=rank
        )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    prerequisite_masks = state.route_prerequisite_identity_masks
    state = candidate_storage.update(state,
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
        route_variant_bits=state.route_variant_bits.at[0, :2].set(
            jnp.asarray(memberships, dtype=jnp.uint32)
        ),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(
            jnp.asarray([0, 1], dtype=jnp.int8)
        ),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([1 << 1, 1 << (second + 1)], dtype=jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :2].set(
            1
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, :2, 0, 0
        ].set(jnp.asarray([5, 6], dtype=jnp.int8)),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 0].set(1),
        route_prerequisite_identity_masks=prerequisite_masks.at[0, :2, 0].set(
            jnp.asarray([1, 1 << second], dtype=jnp.uint32)
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, :2, 0
        ].set(int(hsm_types.RouteKind.FINESSE)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, :2, 0
        ].set(1),
    )
    return state, authority


@pytest.fixture(scope="module")
def tempo_boundary() -> report_lib.BoundaryReport:
    """Replay the game where Cathy's clues only repeat useful information.

    Inspect the saved seed-zero prefix through the shared profiler helper. Reuse
    that report to check both the clue-value display and the first available
    Chop discard.

    Returns:
        The BoundaryReport after the complete saved prefix.
    """

    # Replay Cathy’s repeated clues to the boundary where they add no useful
    # information.
    return profiler_cases.inspect_prefix(_TEMPO_PREFIX)


def _assert_value_report(report: report_lib.BoundaryReport):
    """Check that JSON and text show the same Minimum Value facts.

    Encode the structured report as JSON, decode it again, and collect its
    action rows. Compare each clue's Boolean field with its explanation and
    check that text contains one Minimum Value entry per clue.

    Args:
        report: Completed BoundaryReport whose clue-value fields and text are
            checked.

    Returns:
        A dictionary mapping legal action IDs to their JSON-decoded report rows.
    """
    # Read exact JSON facts, then compare them with the corresponding text rows.
    document = json.loads(json.dumps(report_lib.structured_boundary(report)))
    snapshot = document["result"]["snapshot"]
    actions = {
        row["action_id"]: row for row in snapshot["actions"] if row["legal"]
    }
    displayed = {row["action_id"]: row for row in report.actions}
    clues = [
        row for action, row in actions.items() if action >= 2 * report.hand_size
    ]
    for clue in clues:
        checks = next(
            row["facts"]
            for row in displayed[clue["action_id"]]["explanations"]
            if row["heading"] == "Checks"
        )
        value = next(
            fact for fact in checks if fact["label"] == "Minimum Value"
        )
        # Serialized flags must retain the exact Python bool type.
        # pylint: disable=unidiomatic-typecheck
        assert type(clue["minimum_value"]) is bool
        # pylint: enable=unidiomatic-typecheck
        assert value["established"] is clue["minimum_value"]
    assert report_text.render_boundary(report).count("Minimum Value") == len(
        clues
    )
    return actions


@pytest.mark.jax
def test_tempo_clues_report_independent_minimum_value(tempo_boundary):
    """Check that following repeat clues can still have no new value.

    Read the shared report and check six following clues with Minimum Value
    false. Check a separate violating clue with value, the rendered false
    marker, the single HSM call, and lack of overflow.

    Args:
        tempo_boundary: Shared report after the saved prefix where Cathy's six
            following clues only repeat useful information.
    """

    # Inspect repeated following clues and check their separate Minimum Value result.
    actions = _assert_value_report(tempo_boundary)
    for action_id in (11, 12, 14, 28, 29, 30):
        clue = actions[action_id]
        assert clue["follows"] and not clue["violations"]
        assert clue["minimum_value"] is False
    assert actions[41]["violations"] and actions[41]["minimum_value"]
    assert "Minimum Value ✗" in report_text.render_boundary(tempo_boundary)
    assert tempo_boundary.hsm_call_count == 1
    assert not tempo_boundary.existing_capacity_overflow


@pytest.mark.jax
@pytest.mark.parametrize("focus_rank, connected", [(1, True), (2, False)])
def test_reclued_focus_gets_minimum_value_from_a_new_finesse(
    focus_rank, connected
):
    """Check that only a complete new Finesse adds value to a re-clue.

    Build the selected red focus rank with Bob's available R1. Inspect Alice's
    red clue and compare Follow, Finesse support, and Minimum Value with whether
    the connection can be completed.

    Args:
        focus_rank: Zero-based red focus rank: one for R2 or two for R3.
        connected: Whether Bob's available R1 can complete the selected focus
            connection.
    """

    # Compare repeated focus clues with and without a complete new Finesse connection.
    state, authority = _finesse_boundary(focus_rank)
    result = _inspect(state, authority, 15)

    assert result.result.follows.tolist() == [[connected]]
    assert result.evidence.finesse_route.tolist() == [[connected]]
    assert result.evidence.minimum_value.tolist() == [[connected]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "recipient, fireworks, action, value, follows, critical",
    [
        ((0, 6, 12, 18, 24), (0, 0, 0, 0, 0), 10, True, True, False),
        ((4, 6, 12, 18, 23), (0, 0, 0, 0, 0), 19, True, True, False),
        ((1, 7, 12, 18, 23), (0, 0, 0, 0, 0), 16, True, True, False),
        ((2, 7, 12, 18, 23), (0, 0, 0, 0, 0), 10, True, True, True),
        ((0, 1, 12, 18, 23), (1, 0, 0, 0, 0), 10, True, False, False),
        ((0, 6, 12, 18, 23), (1, 0, 0, 0, 0), 10, False, False, False),
    ],
    ids=[
        "play",
        "five-save",
        "two-save",
        "critical-save",
        "useful-side-bad-focus",
        "trash-only",
    ],
)
def test_recipient_value_is_independent_of_other_clue_rules(
    recipient, fireworks, action, value, follows, critical
):
    """Check useful new touches despite other clue-rule outcomes.

    Build the selected recipient hand and public board, optionally making R3
    critical. Check the clue's value and final decision separately; for
    following Save clues with Minimum Value, also check that Early Game blocks
    Chop.

    Args:
        recipient: Five physical identity indices placed in the recipient's
            hand.
        fireworks: Current played heights for the five colors.
        action: Legal action ID to evaluate with profiler evidence.
        value: Expected Minimum Value flag for the queried clue.
        follows: Expected final Follow result for that clue.
        critical: Whether to discard an R3 copy so the remaining R3 is critical.
    """

    # Inspect useful new recipient touches while varying the other clue-rule outcomes.
    authority = semantic_cases.authority_boundary(
        2, {0: (3, 8, 13, 17, 22), 1: recipient}, fireworks=fireworks
    )
    authority = authority.replace(
        info_tokens=authority.info_tokens.at[0, -1].set(0)
    )
    if critical:
        authority = authority.replace(
            discard_pile=authority.discard_pile.at[0, 0, 0, 2].set(1)
        )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    result = _inspect(state, authority, action)

    assert result.evidence.minimum_value.tolist() == [[value]]
    assert result.result.follows.tolist() == [[follows]]
    assert result.result.violations.tolist() == [[not follows]]
    assert result.result.capacity_overflow.tolist() == [[False]]
    if follows:
        assert result.evidence.save_principle.tolist() == [[True]]
        discard = _inspect(state, authority, 0)
        assert discard.evidence.early_game_active.tolist() == [True]
        assert discard.evidence.actions_available.tolist() == [True]
        assert discard.result.follows.tolist() == [[False]]
        assert discard.result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_existing_finesse_is_not_counted_again():
    """Check that an accepted Finesse is not new value a second time.

    Accept the original red connection, then inspect clues to already-protected
    and still-new cards. Compare their Minimum Value flags and check that none
    reports storage overflow.
    """
    state, authority = _finesse_boundary()
    after = semantic_cases.after_clue(
        authority, next_player=0, target=2, color=0
    )
    update = _selected_step(3)(
        state,
        authority,
        after,
        jnp.asarray([15]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert update.follows.tolist() == [True]
    # Red also touches Bob's ungotten R5; only that extra card adds value.
    for clue, value in ((20, False), (15, False), (10, True)):
        result = _inspect(update.next_state, after, clue)
        assert result.result.capacity_overflow.tolist() == [[False]]
        assert result.evidence.minimum_value.tolist() == [[value]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "memberships, value",
    [((1, 4), True), ((1, 5), False), ((5, 5), False)],
    ids=[
        "different-new-cards",
        "one-variant-no-gain",
        "already-gotten-everywhere",
    ],
)
def test_minimum_value_requires_gain_in_every_actor_variant(memberships, value):
    """Check that each actor interpretation must gain a useful card.

    Build Finesse memberships that mark different recipient cards gotten in each
    view. Give the same rank-one clue and compare its Minimum Value with whether
    every actor interpretation gains something.

    Args:
        memberships: Two Route membership bit masks selecting which actor
            interpretations already have each Finesse card gotten.
        value: Expected Minimum Value flag for the queried clue.
    """

    # Compare the actor’s interpretations and require useful gain in each one.
    state, authority = _variant_boundary(memberships=memberships)
    result = _inspect(state, authority, 15)

    assert result.evidence.minimum_value.tolist() == [[value]]
    assert result.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_minimum_value_remains_visible_after_early_game():
    """Check that reports keep Minimum Value after the first discard.

    Replay the saved prefix plus Cathy's Chop discard and validate the report's
    clue-value fields. Check the resulting turn, at least one valuable action,
    the single HSM call, and lack of overflow.
    """

    # Advance beyond the first discard and inspect the retained Minimum Value report.
    report = profiler_cases.inspect_prefix(_TEMPO_PREFIX + (0,))
    actions = _assert_value_report(report)

    assert report.replay_boundary == 13
    assert any(row["minimum_value"] for row in actions.values())
    assert report.hsm_call_count == 1
    assert not report.existing_capacity_overflow


@pytest.mark.jax
def test_no_surviving_interpretation_cannot_establish_minimum_value():
    """Check that no actor interpretations means no established value.

    Remove every observer interpretation and Route membership from the
    controlled state. Inspect the clue and require false Minimum Value, Follow,
    and Violation flags.
    """

    # Remove every actor interpretation and require Minimum Value to remain
    # unestablished.
    state, authority = _variant_boundary()
    state = state.replace(
        variant_outer=jnp.full_like(state.variant_outer, -1),
        variant_guard_masks=jnp.zeros_like(state.variant_guard_masks),
        route_variant_bits=jnp.zeros_like(state.route_variant_bits),
    )
    result = _inspect(state, authority, 15)

    assert result.evidence.minimum_value.tolist() == [[False]]
    assert result.result.follows.tolist() == [[False]]
    assert result.result.violations.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("focus_clued", [False, True])
def test_established_dependency_only_counts_a_new_focus(focus_clued):
    """Check that an existing R1 connection adds value only at a new focus.

    Make Alice's R1 literally known and optionally clue Bob's R2 beforehand.
    Inspect the red connection and require direct support in both cases, with
    Minimum Value only when the focus is newly gotten.

    Args:
        focus_clued: Whether Bob's R2 focus already has a positive red clue.
    """

    # Reuse the existing rank-one connection and compare old versus newly focused cards.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 8, 13, 17, 22), 1: (1, 7, 12, 18, 23)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = semantic_cases.after_clue(
        authority, next_player=0, target=0, color=0
    )
    authority = semantic_cases.after_clue(
        authority, next_player=0, target=0, rank=0
    )
    if focus_clued:
        authority = semantic_cases.after_clue(
            authority, next_player=0, target=1, color=0
        )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    result = _inspect(state, authority, 10)

    assert result.result.follows.tolist() == [[True]]
    assert result.evidence.direct_route.tolist() == [[True]]
    assert result.evidence.minimum_value.tolist() == [[not focus_clued]]


@pytest.mark.jax
def test_self_prompt_on_gotten_cards_has_no_minimum_value():
    """Check that prompting an already-gotten card adds no new value.

    Give Bob a red clue covering R1 and R2, then inspect a rank-two re-clue.
    Require a following Prompt connection while keeping Minimum Value false.
    """

    # Prompt an already-gotten card and require no new recipient value.
    authority = semantic_cases.authority_boundary(
        2, {1: (0, 1, 12, 18, 23)}, fireworks=(0, 0, 0, 0, 0)
    )
    authority = semantic_cases.after_clue(
        authority, next_player=0, target=1, color=0
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    result = _inspect(state, authority, 16)

    assert result.result.follows.tolist() == [[True]]
    assert result.evidence.prompt_route.tolist() == [[True]]
    assert result.evidence.minimum_value.tolist() == [[False]]


@pytest.mark.jax
def test_only_tempo_clues_permit_first_chop(tempo_boundary):
    """Check that repeat clues do not prevent the first Chop discard.

    Read Cathy's shared replay report and check that Chop follows. Check that
    the six alternative repeat clues also follow but each lacks Minimum Value.

    Args:
        tempo_boundary: Shared report after the saved prefix where Cathy's six
            following clues only repeat useful information.
    """

    # Leave only repeated clues available and check that the first Chop remains
    # permitted.
    actions = {row["action_id"]: row for row in tempo_boundary.actions}

    assert actions[0]["follows"]
    assert not actions[0]["violations"]
    for action in (11, 12, 14, 28, 29, 30):
        assert actions[action]["follows"]
        assert not actions[action]["minimum_value"]


@pytest.mark.jax
@pytest.mark.parametrize(
    "different_ranks, memberships, blocked",
    [(False, (1, 4), True), (False, (1, 5), False), (True, (1, 4), False)],
    ids=["same-clue-different-gains", "one-variant-no-gain", "different-clues"],
)
def test_first_chop_requires_one_qualifying_clue_across_variants(
    different_ranks, memberships, blocked
):
    """Check that one clue must qualify in every actor interpretation.

    Vary the prerequisite ranks and Finesse memberships of the controlled views.
    Inspect the Chop discard and compare its decision with whether a single
    following clue adds value across all interpretations.

    Args:
        different_ranks: Whether to use a Y2 prerequisite instead of Y1,
            requiring a different rank clue from R1.
        memberships: Two Route membership bit masks selecting which actor
            interpretations already have each Finesse card gotten.
        blocked: Whether a single qualifying clue across all actor
            interpretations should block the Chop discard.
    """

    # Compare interpretations and require a single shared qualifying clue to block Chop.
    state, authority = _variant_boundary(
        different_ranks=different_ranks, memberships=memberships
    )
    discard = _inspect(state, authority, 2)

    assert discard.result.follows.tolist() == [[not blocked]]
    assert discard.result.violations.tolist() == [[blocked]]
    assert discard.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_valuable_but_violating_clues_do_not_block_chop():
    """Check that violating clues cannot block Chop despite their value.

    Build useful R2 clues with bad touches and check that both have Minimum
    Value but violate. Inspect the Chop discard separately and require Follow
    without Violation.
    """

    # Keep recipient value but make the clue violate, then check Chop is not blocked.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (3, 8, 13, 18, 23), 1: (0, 1, 6, 12, 23)},
        fireworks=(1, 2, 0, 0, 0),
    )
    authority = authority.replace(
        info_tokens=authority.info_tokens.at[0, -1].set(0)
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )

    for action in (10, 16):
        clue = _inspect(state, authority, action)
        assert clue.evidence.minimum_value.tolist() == [[True]]
        assert clue.result.violations.tolist() == [[True]]
    discard = _inspect(state, authority, 0)
    assert discard.result.follows.tolist() == [[True]]
    assert discard.result.violations.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("reason", ["play", "trash", "locked"])
def test_minimum_value_preserves_other_discard_priorities(reason):
    """Check existing play, Trash, and no-Chop discard restrictions.

    Build the selected reason to reject a slot-one discard with clues
    unavailable. Check the Violation and then verify the corresponding playable
    card, known Trash discard, or absent Chop condition.

    Args:
        reason: Controlled discard restriction: play for a ready R1, trash for a
            known played R1, or locked for a fully clued hand.
    """

    # Inspect play, Trash, and no-Chop cases alongside Minimum Value to retain discard
    # priorities.
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (4, 8, 12, 18, 23)},
        fireworks=(int(reason == "trash"), 0, 0, 0, 0),
    )
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(0, 25)
        ),
        colors_revealed=authority.colors_revealed.at[0, 0, 0, 0].set(1),
    )
    if reason == "locked":
        authority = semantic_cases.after_clue(
            authority, next_player=0, target=0, rank=0
        )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(
        authority
    )
    discard = _inspect(state, authority, 1)

    assert discard.result.violations.tolist() == [[True]]
    if reason == "play":
        assert _inspect(state, authority, 5).result.follows.tolist() == [[True]]
    elif reason == "trash":
        trash = _inspect(state, authority, 0)
        assert trash.evidence.known_trash.tolist() == [[True]]
        assert trash.result.follows.tolist() == [[True]]
    else:
        assert discard.evidence.chop.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("early_game", [True, False])
def test_four_player_clue_value_uses_absolute_recipient_in_all_phases(
    early_game,
):
    """Check clue value for the same recipient before and after Early Game.

    Set seat three as actor and inspect color and rank clues to seat zero in the
    selected phase. Require matching value and Follow facts while keeping
    Minimum Value out of the narrow classification result.

    Args:
        early_game: Public phase flag used while comparing clues to the same
            four-player recipient.
    """

    # Inspect the same four-player recipient before and after Early Game.
    authority = semantic_cases.authority_boundary(
        4,
        {
            0: (0, 6, 12, 18),
            1: (3, 8, 13, 17),
            2: (4, 9, 14, 19),
            3: (1, 7, 16, 23),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(
        cur_player_idx=jnp.asarray([[0.0, 0.0, 0.0, 1.0]])
    )
    state = h_group.HSM(game_topology.Topology.standard(4)).initialize(
        authority
    )
    state = state.replace(
        early_game_active=jnp.full_like(state.early_game_active, early_game)
    )

    for action in (8, 23):
        result = _inspect(state, authority, action)
        assert result.evidence.minimum_value.tolist() == [[True]]
        assert result.result.follows.tolist() == [[True]]
        assert len(jax.tree.leaves(result.result)) == 3
        assert not hasattr(result.result, "minimum_value")


@pytest.mark.jax
def test_real_first_chop_matches_candidate_and_ends_public_early_game():
    """Check that the real first Chop matches its candidate decision.

    Replay to Cathy's first allowed discard, classify it, execute it in the
    engine, and update the HSM. Compare the decisions, retained actor views,
    ended Early Game flag, and exact stored state size.
    """

    # Compare the candidate verdict with the accepted Chop and inspect the resulting
    # public phase.
    runtime = runtime_lib.BoundaryRuntime(
        configuration.parse_args(
            ["--inspect-boundary", "--num-players", "5", "--seed", "0"]
        )
    )
    for action_id in _TEMPO_PREFIX:
        runtime.advance(action_id)
    environment, machine = runtime.environment, runtime.machine
    raw, state, rng = runtime.authority, runtime.state, runtime.rng
    actor, roster, legal = boundary_inspection.acting_legal(environment, raw)
    assert bool(legal[0])
    candidate = jax.jit(machine.evaluate_actions)(
        state,
        boundary_inspection.batch(raw),
        jnp.asarray([[0]]),
        jnp.asarray([[True]]),
    )
    _, after, _, done, _ = environment.step_env(
        jax.random.split(rng)[1],
        raw,
        boundary_inspection.environment_actions(environment, roster, 0),
    )
    update = _selected_step(5)(
        state,
        boundary_inspection.batch(raw),
        boundary_inspection.batch(after),
        jnp.asarray([0]),
        jnp.asarray([True]),
        jnp.asarray([done["__all__"]]),
    )

    assert candidate.follows.tolist() == [[True]]
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    before_actor = state.variant_outer == actor
    after_actor = update.next_state.variant_outer == actor
    assert bool(jnp.any(before_actor)) and bool(jnp.any(after_actor))
    assert state.early_game_active.tolist() == [True]
    assert update.next_state.early_game_active.tolist() == [False]
    assert (
        sum(leaf.nbytes for leaf in jax.tree.leaves(update.next_state)) == 4982
    )
