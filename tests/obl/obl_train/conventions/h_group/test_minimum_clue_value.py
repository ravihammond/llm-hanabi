"""Minimum Value evidence and its Early Game discard priority."""

from __future__ import annotations

import json
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import pytest

from llm_hanabi.hsm_profiler.configuration import parse_args
from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.machine import _evaluate_actions_profiled
from obl.obl_train.conventions.h_group.profiler.inspection import (
    _acting_legal,
    _batch,
    _environment_actions,
)
from obl.obl_train.conventions.h_group.profiler.report import (
    BoundaryReport,
    structured_boundary,
)
from obl.obl_train.conventions.h_group.profiler.text import render_boundary
from obl.obl_train.conventions.h_group.profiler.runtime import BoundaryRuntime
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import RouteKind
from tests.obl.obl_train.conventions.h_group.test_connection_lifecycle import (
    _inspect_prefix,
)
from tests.obl.obl_train.conventions.h_group.test_semantic_examples import (
    _after_clue,
    _authority_boundary,
)

_TEMPO_PREFIX = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5)


@lru_cache
def _profile_action(num_players: int):
    """Compile the existing profiler classification seam once per topology."""

    return jax.jit(
        partial(_evaluate_actions_profiled, topology=Topology.standard(num_players))
    )


def _inspect(state, authority, action: int):
    """Inspect one legal action through the profiler's production interface."""

    num_players = authority.player_hands.shape[1]
    return _profile_action(num_players)(
        state, authority, jnp.asarray([[action]]), jnp.asarray([[True]])
    )


@lru_cache
def _selected_step(num_players: int):
    """Compile real selected-action advancement for a standard topology."""

    return jax.jit(HSM(Topology.standard(num_players)).step_selected)


def _finesse_boundary(focus_rank: int = 1):
    """Give Alice a re-clued R2 focus and Bob an ungotten finesse-position R1."""

    authority = _authority_boundary(
        3,
        {
            0: (3, 8, 13, 18, 23),
            1: (4, 9, 14, 19, 0),
            2: (focus_rank, 7, 12, 17, 22),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = _after_clue(authority, next_player=0, target=2, rank=focus_rank)
    machine = HSM(Topology.standard(3))
    return machine.initialize(authority), authority


def _variant_boundary(*, different_ranks=False, memberships=(1, 4)):
    """Retain alternative invisible clues with distinct newly gotten cards."""

    second = 6 if different_ranks else 5
    authority = _authority_boundary(
        2,
        {0: (1, second + 1, 13, 17, 22), 1: (0, second, 12, 18, 23)},
        fireworks=(0, int(different_ranks), 0, 0, 0),
    )
    for rank in sorted({1, (second + 1) % 5}):
        authority = _after_clue(authority, next_player=0, target=0, rank=rank)
    state = HSM(Topology.standard(2)).initialize(authority)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
        variant_early_game=state.variant_early_game.at[0, 2].set(True),
        route_variant_bits=state.route_variant_bits.at[0, :2].set(
            jnp.asarray(memberships, dtype=jnp.uint32)
        ),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(
            jnp.asarray([0, 1], dtype=jnp.int8)
        ),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([1 << 1, 1 << (second + 1)], dtype=jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(int(RouteKind.PLAY)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :2].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :2, 0, 0].set(
            jnp.asarray([5, 6], dtype=jnp.int8)
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, :2, 0
        ].set(jnp.asarray([1, 1 << second], dtype=jnp.uint32)),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2, 0].set(
            int(RouteKind.FINESSE)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2, 0].set(1),
    )
    return state, authority


@pytest.fixture(scope="module")
def tempo_boundary() -> BoundaryReport:
    """Inspect Cathy's turn with only already-gotten clue targets."""

    return _inspect_prefix(_TEMPO_PREFIX)


def _assert_value_report(report: BoundaryReport):
    """Verify JSON and human checks expose one identical Boolean per clue."""

    document = json.loads(json.dumps(structured_boundary(report)))
    actions = {row["action_id"]: row for row in document["result"]["actions"]}
    clues = [row for action, row in actions.items() if action >= 2 * report.hand_size]
    for clue in clues:
        checks = next(
            row["facts"] for row in clue["explanations"] if row["heading"] == "Checks"
        )
        value = next(fact for fact in checks if fact["label"] == "Minimum Value")
        assert type(clue["minimum_value"]) is bool
        assert value["established"] is clue["minimum_value"]
    assert render_boundary(report).count("Minimum Value") == len(clues)
    return actions


@pytest.mark.jax
def test_tempo_clues_report_independent_minimum_value(tempo_boundary):
    """Useful re-clues remain Follow but report no new-card value."""

    actions = _assert_value_report(tempo_boundary)
    for action_id in (11, 12, 14, 28, 29, 30):
        clue = actions[action_id]
        assert clue["follows"] and not clue["violations"]
        assert clue["minimum_value"] is False
    assert actions[41]["violations"] and actions[41]["minimum_value"]
    assert "Minimum Value ✗" in render_boundary(tempo_boundary)
    assert tempo_boundary.hsm_call_count == 1
    assert not tempo_boundary.existing_capacity_overflow


@pytest.mark.jax
@pytest.mark.parametrize("focus_rank, connected", [(1, True), (2, False)])
def test_reclued_focus_gets_minimum_value_from_a_new_finesse(focus_rank, connected):
    """Bob's new R1 finesse adds value only within a complete connection."""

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
    """New useful touches count even when another part of the clue violates."""

    authority = _authority_boundary(
        2, {0: (3, 8, 13, 17, 22), 1: recipient}, fireworks=fireworks
    )
    authority = authority.replace(info_tokens=authority.info_tokens.at[0, -1].set(0))
    if critical:
        authority = authority.replace(
            discard_pile=authority.discard_pile.at[0, 0, 0, 2].set(1)
        )
    state = HSM(Topology.standard(2)).initialize(authority)
    result = _inspect(state, authority, action)

    assert result.evidence.minimum_value.tolist() == [[value]]
    assert result.result.follows.tolist() == [[follows]]
    assert result.result.violations.tolist() == [[not follows]]
    assert result.result.capacity_overflow.tolist() == [[False]]
    if follows:
        assert _inspect(state, authority, 0).result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_existing_finesse_is_not_counted_again():
    """An accepted invisible clue protects its connector before any play."""

    state, authority = _finesse_boundary()
    after = _after_clue(authority, next_player=0, target=2, color=0)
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
    ids=["different-new-cards", "one-variant-no-gain", "already-gotten-everywhere"],
)
def test_minimum_value_requires_gain_in_every_actor_variant(memberships, value):
    """Rank 1 must get some new card per variant, not the same card in all."""

    state, authority = _variant_boundary(memberships=memberships)
    result = _inspect(state, authority, 15)

    assert result.evidence.minimum_value.tolist() == [[value]]
    assert result.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_minimum_value_remains_visible_after_early_game():
    """Every clue still exposes independent value after Cathy's first chop."""

    report = _inspect_prefix(_TEMPO_PREFIX + (0,))
    actions = _assert_value_report(report)

    assert report.replay_boundary == 13
    assert any(row["minimum_value"] for row in actions.values())
    assert report.hsm_call_count == 1
    assert not report.existing_capacity_overflow


@pytest.mark.jax
def test_no_surviving_interpretation_cannot_establish_minimum_value():
    """An empty semantic state cannot establish value by vacuous truth."""

    state, authority = _variant_boundary()
    state = state.replace(
        variant_outer=jnp.full_like(state.variant_outer, -1),
        variant_guard_masks=jnp.zeros_like(state.variant_guard_masks),
        variant_early_game=jnp.zeros_like(state.variant_early_game),
        route_variant_bits=jnp.zeros_like(state.route_variant_bits),
    )
    result = _inspect(state, authority, 15)

    assert result.evidence.minimum_value.tolist() == [[False]]
    assert result.result.follows.tolist() == [[False]]
    assert result.result.violations.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("focus_clued", [False, True])
def test_established_dependency_only_counts_a_new_focus(focus_clued):
    """An established R1 contributes no value when connecting Bob's R2."""

    authority = _authority_boundary(
        2,
        {0: (0, 8, 13, 17, 22), 1: (1, 7, 12, 18, 23)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = _after_clue(authority, next_player=0, target=0, color=0)
    authority = _after_clue(authority, next_player=0, target=0, rank=0)
    if focus_clued:
        authority = _after_clue(authority, next_player=0, target=1, color=0)
    state = HSM(Topology.standard(2)).initialize(authority)
    result = _inspect(state, authority, 10)

    assert result.result.follows.tolist() == [[True]]
    assert result.evidence.direct_route.tolist() == [[True]]
    assert result.evidence.minimum_value.tolist() == [[not focus_clued]]


@pytest.mark.jax
def test_self_prompt_on_gotten_cards_has_no_minimum_value():
    """A useful rank-2 re-clue prompts a held R1 without getting new cards."""

    authority = _authority_boundary(
        2, {1: (0, 1, 12, 18, 23)}, fireworks=(0, 0, 0, 0, 0)
    )
    authority = _after_clue(authority, next_player=0, target=1, color=0)
    state = HSM(Topology.standard(2)).initialize(authority)
    result = _inspect(state, authority, 16)

    assert result.result.follows.tolist() == [[True]]
    assert result.evidence.prompt_route.tolist() == [[True]]
    assert result.evidence.minimum_value.tolist() == [[False]]


@pytest.mark.jax
def test_only_tempo_clues_permit_first_chop(tempo_boundary):
    """Cathy may end Early Game while keeping all six tempo clues available."""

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
    """Different interpretations cannot collectively invent one good alternative."""

    state, authority = _variant_boundary(
        different_ranks=different_ranks, memberships=memberships
    )
    discard = _inspect(state, authority, 2)

    assert discard.result.follows.tolist() == [[not blocked]]
    assert discard.result.violations.tolist() == [[blocked]]
    assert discard.result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
def test_valuable_but_violating_clues_do_not_block_chop():
    """Both clues to useful R2 have bad touches, so neither requires continuing."""

    authority = _authority_boundary(
        2,
        {0: (3, 8, 13, 18, 23), 1: (0, 1, 6, 12, 23)},
        fireworks=(1, 2, 0, 0, 0),
    )
    authority = authority.replace(info_tokens=authority.info_tokens.at[0, -1].set(0))
    state = HSM(Topology.standard(2)).initialize(authority)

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
    """The first-chop exception does not bypass plays, known Trash, or no chop."""

    authority = _authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (4, 8, 12, 18, 23)},
        fireworks=(int(reason == "trash"), 0, 0, 0, 0),
    )
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(jax.nn.one_hot(0, 25)),
        colors_revealed=authority.colors_revealed.at[0, 0, 0, 0].set(1),
    )
    if reason == "locked":
        authority = _after_clue(authority, next_player=0, target=0, rank=0)
    state = HSM(Topology.standard(2)).initialize(authority)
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
def test_four_player_clue_value_uses_absolute_recipient_in_all_phases(early_game):
    """Seat 3's rank/color clues to seat 0 share the same independent value."""

    authority = _authority_boundary(
        4,
        {0: (0, 6, 12, 18), 1: (3, 8, 13, 17), 2: (4, 9, 14, 19), 3: (1, 7, 16, 23)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(cur_player_idx=jnp.asarray([[0.0, 0.0, 0.0, 1.0]]))
    state = HSM(Topology.standard(4)).initialize(authority)
    state = state.replace(
        variant_early_game=jnp.full_like(state.variant_early_game, early_game)
    )

    for action in (8, 23):
        result = _inspect(state, authority, action)
        assert result.evidence.minimum_value.tolist() == [[True]]
        assert result.result.follows.tolist() == [[True]]
        assert len(jax.tree.leaves(result.result)) == 3
        assert not hasattr(result.result, "minimum_value")


@pytest.mark.jax
def test_real_first_chop_matches_candidate_and_ends_actor_early_game():
    """The actual turn-12 discard agrees with inspection and advances its phase."""

    runtime = BoundaryRuntime(
        parse_args(["--inspect-boundary", "--num-players", "5", "--seed", "0"])
    )
    for action_id in _TEMPO_PREFIX:
        runtime.advance(action_id)
    environment, machine = runtime.environment, runtime.machine
    raw, state, rng = runtime.authority, runtime.state, runtime.rng
    actor, roster, legal = _acting_legal(environment, raw)
    assert bool(legal[0])
    candidate = jax.jit(machine.evaluate_actions)(
        state, _batch(raw), jnp.asarray([[0]]), jnp.asarray([[True]])
    )
    _, after, _, done, _ = environment.step_env(
        jax.random.split(rng)[1], raw, _environment_actions(environment, roster, 0)
    )
    update = _selected_step(5)(
        state,
        _batch(raw),
        _batch(after),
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
    assert bool(jnp.all(~before_actor | state.variant_early_game))
    assert not bool(jnp.any(after_actor & update.next_state.variant_early_game))
    assert sum(leaf.nbytes for leaf in jax.tree.leaves(update.next_state)) == 5013
