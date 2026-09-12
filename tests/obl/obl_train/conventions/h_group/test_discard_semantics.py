"""Discard targets and checks through the shared profiler classification seam."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.machine import _evaluate_actions_profiled
from obl.obl_train.conventions.h_group.profiler.configuration import parse_args
from obl.obl_train.conventions.h_group.profiler.report import structured_boundary
from obl.obl_train.conventions.h_group.profiler.runtime import BoundaryRuntime
from obl.obl_train.conventions.h_group.profiler.text import render_boundary
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import RouteKind
from tests.obl.obl_train.conventions.h_group.test_semantic_examples import (
    _after_clue,
    _authority_boundary,
)


@lru_cache
def _discard_catalogue(num_players):
    """Compile the production profiler seam for a standard topology.

    Args:
        num_players: Player count for the fixed action topology.

    Returns:
        Cached compiled profiler classification function.
    """
    return jax.jit(
        partial(_evaluate_actions_profiled, topology=Topology.standard(num_players))
    )


def _trash_boundary():
    """Supply an unclued R1 known useless from literal knowledge and fireworks."""
    authority = _authority_boundary(
        2,
        {0: (0, 6, 12, 18, 24), 1: (1, 7, 13, 19, 20)},
        fireworks=(1, 0, 0, 0, 0),
    )
    return authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens),
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(jax.nn.one_hot(0, 25)),
    )


def _inspect_discards(authority, state=None):
    """Classify every discard in a supplied authority boundary.

    Args:
        authority: Batched authority with the current player's hand.
        state: Optional retained HSM state for the same boundary.

    Returns:
        Classifications and production profiler evidence for all slots.
    """
    topology = Topology.standard(authority.player_hands.shape[1])
    if state is None:
        state = HSM(topology).initialize(authority)
    actions = jnp.arange(topology.hand_size)[None]
    return _discard_catalogue(topology.num_players)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )


@pytest.mark.jax
def test_known_trash_on_unclued_slot_zero_remains_chop():
    """Knowing a card is trash neither moves chop nor prevents its discard."""
    result = _inspect_discards(_trash_boundary())

    assert result.evidence.known_trash.tolist() == [[True, False, False, False, False]]
    assert result.evidence.chop.tolist() == [[True, False, False, False, False]]
    assert result.result.follows.tolist() == [[True, False, False, False, False]]


@pytest.mark.jax
def test_possible_trash_in_different_slots_does_not_block_chop():
    """Different interpretations cannot nominate an identifiable trash discard."""
    authority = _trash_boundary()
    authority = authority.replace(
        card_knowledge=jnp.ones_like(authority.card_knowledge)
    )
    state = HSM(Topology.standard(2)).initialize(authority)
    guards = state.variant_guard_masks
    guards = guards.at[0, 0, 1].set(1)
    guards = guards.at[0, 2].set(state.variant_guard_masks[0, 0])
    guards = guards.at[0, 2, 2].set(1)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=guards,
        early_game_active=jnp.zeros_like(state.early_game_active),
    )

    result = _inspect_discards(authority, state)

    assert result.evidence.known_trash.tolist() == [[False] * 5]
    assert result.evidence.chop.tolist() == [[True, False, False, False, False]]
    assert result.result.follows.tolist() == [[True, False, False, False, False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "known_slots, expected_trash, expected_checks, expected_follows",
    [
        ((), [False, False], [True, False], [True, False]),
        ((0,), [True, False], [True, False], [True, False]),
        ((1,), [False, True], [False, True], [False, True]),
        ((0, 1), [True, True], [True, True], [True, True]),
    ],
)
def test_discard_targets_and_trash_priority_share_definite_knowledge(
    known_slots, expected_trash, expected_checks, expected_follows
):
    """All identifiable trash discards follow, including a trash chop."""
    authority = _authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)},
        fireworks=(1, 1, 0, 0, 0),
    )
    knowledge = authority.card_knowledge
    for slot in known_slots:
        knowledge = knowledge.at[0, 0, slot].set(jax.nn.one_hot(slot * 5, 25))
    authority = authority.replace(
        card_knowledge=knowledge, info_tokens=jnp.zeros_like(authority.info_tokens)
    )
    state = HSM(Topology.standard(2)).initialize(authority)
    state = state.replace(early_game_active=jnp.asarray([False]))

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [[True, False, False, False, False]]
    assert result.evidence.known_trash.tolist() == [expected_trash + [False] * 3]
    assert result.evidence.trash_before_chop.tolist() == [expected_checks + [False] * 3]
    assert result.result.follows.tolist() == [expected_follows + [False] * 3]


@pytest.mark.jax
@pytest.mark.parametrize(
    "clued_slots, expected_chop",
    [
        ((0, 1, 2, 4), [False, False, False, True, False]),
        ((0, 1, 3, 4), [False, False, True, False, False]),
        ((0, 2), [False, True, False, False, False]),
        ((2,), [True, False, False, False, False]),
        ((0, 1, 2, 3, 4), [False, False, False, False, False]),
    ],
    ids=["sole-slot-3", "sole-slot-2", "lowest-slot", "negative-clues", "no-chop"],
)
def test_only_positive_literal_clues_determine_chop(clued_slots, expected_chop):
    """Positive clues select one positional chop; negative clues do not save it."""
    authority = _trash_boundary()
    for slot in clued_slots:
        authority = _after_clue(authority, target=0, next_player=0, rank=slot)

    result = _inspect_discards(authority)

    assert result.evidence.chop.tolist() == [expected_chop]


@pytest.mark.jax
def test_absent_unclued_slot_does_not_create_chop():
    """A depleted hand cannot acquire chop from a vacant slot or clipping."""
    authority = _trash_boundary()
    for rank in range(4):
        authority = _after_clue(authority, target=0, next_player=0, rank=rank)
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 0, 4].set(0)
    )
    state = HSM(Topology.standard(2)).initialize(authority)
    state = state.replace(hand_card_ids=state.hand_card_ids.at[0, 0, 4].set(-1))

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [[False] * 5]
    assert not bool(result.result.follows[0, 4])


@pytest.mark.jax
def test_stable_card_identifiers_do_not_order_chop():
    """Only slot positions select chop when stable IDs have another order."""
    authority = _trash_boundary()
    state = HSM(Topology.standard(2)).initialize(authority)
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0].set(
            jnp.asarray([4, 3, 2, 1, 0], dtype=jnp.int8)
        )
    )

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [[True, False, False, False, False]]


@lru_cache
def _selected_step(num_players):
    """Compile public selected-action advancement once per topology.

    Args:
        num_players: Player count for the fixed action topology.

    Returns:
        Cached compiled selected-action update function.
    """
    return jax.jit(HSM(Topology.standard(num_players)).step_selected)


def _real_transition(authority, action_id, state=None, accepted=True, reset=False):
    """Advance a real authority action through the public HSM interface.

    Args:
        authority: Batched pre-action authority state.
        action_id: Canonical action, or one action per batch lane.
        state: Optional retained HSM state.
        accepted: Whether the authority accepted the action.
        reset: Whether the post-action state starts a fresh game.

    Returns:
        Selected-action classification and next HSM state.
    """
    num_players = authority.player_hands.shape[1]
    topology = Topology.standard(num_players)
    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    batch_size = authority.player_hands.shape[0]
    keys = jax.random.split(jax.random.PRNGKey(7), batch_size)
    selected = jnp.broadcast_to(jnp.asarray(action_id), (batch_size,))
    actors = jnp.argmax(authority.cur_player_idx, axis=1)
    actions = {
        f"agent_{player}": jnp.where(
            actors == player, selected, topology.noop_action_id
        )
        for player in range(num_players)
    }
    _, after, _, _, _ = jax.vmap(environment.step_env)(keys, authority, actions)
    if not accepted:
        after = authority
    if reset:
        _, after = jax.vmap(environment.reset)(keys)
    if state is None:
        state = HSM(topology).initialize(authority)
    return _selected_step(num_players)(
        state,
        authority,
        after,
        selected,
        jnp.full((batch_size,), accepted),
        jnp.full((batch_size,), reset),
    )


@pytest.mark.jax
def test_unclued_known_trash_discard_ends_public_early_game():
    """Public phase advancement depends on literal clues, not private trash."""
    update = _real_transition(_trash_boundary(), 0)

    assert update.follows.tolist() == [True]
    assert update.next_state.early_game_active.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize(
    "action_id, clued, accepted, overflow, expected_active",
    [
        (1, False, True, False, False),
        (0, True, True, False, True),
        (1, True, True, False, True),
        (0, False, False, False, True),
        (5, False, True, False, True),
        (10, False, True, False, True),
        (0, False, True, True, False),
    ],
    ids=[
        "off-chop",
        "clued-trash",
        "clued-useful",
        "rejected",
        "misplay",
        "clue",
        "overflow",
    ],
)
def test_public_early_game_uses_only_accepted_unclued_discards(
    action_id, clued, accepted, overflow, expected_active
):
    """Public phase boundaries ignore private meanings and semantic failure."""
    authority = _trash_boundary()
    authority = authority.replace(info_tokens=authority.info_tokens.at[0, 0].set(1))
    if clued:
        authority = _after_clue(authority, target=0, next_player=0, rank=action_id)
    state = HSM(Topology.standard(2)).initialize(authority)
    state = state.replace(capacity_overflow=jnp.asarray([overflow]))

    update = _real_transition(authority, action_id, state, accepted=accepted)

    assert update.next_state.early_game_active.tolist() == [expected_active]


@pytest.mark.jax
def test_reset_restores_public_early_game():
    """A fresh game restores the phase after a previous unclued discard."""
    authority = _trash_boundary()
    state = HSM(Topology.standard(2)).initialize(authority)
    state = state.replace(early_game_active=jnp.asarray([False]))

    update = _real_transition(authority, 0, state, reset=True)

    assert update.next_state.early_game_active.tolist() == [True]


@pytest.mark.jax
def test_public_early_game_advances_independently_in_a_batch():
    """The same trash discard ends only the lane where its card was unclued."""
    unclued = _trash_boundary()
    clued = _after_clue(unclued, target=0, next_player=0, rank=0)
    authority = jax.tree.map(
        lambda left, right: jnp.concatenate((left, right)), unclued, clued
    )

    update = _real_transition(authority, 0)

    assert update.follows.tolist() == [True, True]
    assert update.next_state.early_game_active.tolist() == [False, True]


def _response_boundary(response=RouteKind.FINESSE):
    """Supply an actionable own B1 response connecting another player's B2.

    Args:
        response: Prompt or Finesse prerequisite for the retained route.

    Returns:
        Authority and retained state with a currently actionable response.
    """
    authority = _authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(info_tokens=jnp.zeros_like(authority.info_tokens))
    if response == RouteKind.PROMPT:
        authority = _after_clue(authority, target=0, next_player=0, color=4)
    state = HSM(Topology.standard(2)).initialize(authority)
    state = state.replace(
        early_game_active=jnp.zeros_like(state.early_game_active),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(9),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 21),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(4),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, 0, 0
        ].set(1 << 20),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(response)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    return authority, state


@pytest.mark.jax
def test_actionable_finesse_is_informational_for_discard():
    """A currently owed finesse appears in metrics without vetoing chop."""
    authority, state = _response_boundary()

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [[True, False, False, False, False]]
    assert result.result.follows.tolist() == [[True, False, False, False, False]]
    assert result.evidence.finesse_available.tolist() == [True]


@pytest.mark.jax
def test_unclued_finesse_card_can_itself_be_chop():
    """Convention protection does not replace positive literal clue markers."""
    authority, state = _response_boundary()
    for color in range(4):
        authority = _after_clue(authority, target=0, next_player=0, color=color)

    result = _inspect_discards(authority, state)

    assert result.evidence.chop.tolist() == [[False, False, False, False, True]]
    assert result.result.follows.tolist() == [[False, False, False, False, True]]
    assert result.evidence.finesse_available.tolist() == [True]


@pytest.mark.jax
def test_finesse_with_good_touch_play_does_not_block_early_discard():
    """An excluded finesse cannot become an alternative through another meaning."""
    authority, state = _response_boundary()
    state = state.replace(
        early_game_active=jnp.asarray([True]),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(4),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 << 20),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1),
    )

    result = _inspect_discards(authority, state)

    assert result.evidence.early_game_blocked.tolist() == [[False] * 5]
    assert result.result.follows.tolist() == [[True, False, False, False, False]]
    assert result.evidence.finesse_available.tolist() == [True]


@pytest.mark.jax
@pytest.mark.parametrize("early_game", [True, False])
def test_prompt_with_good_touch_never_blocks_discard(early_game):
    """A Prompt with another play meaning cannot veto chop in either phase."""
    authority, state = _response_boundary(RouteKind.PROMPT)
    state = state.replace(
        early_game_active=jnp.asarray([early_game]),
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(4),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1 << 20),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1),
    )

    result = _inspect_discards(authority, state)

    assert result.result.follows.tolist() == [[True, False, False, False, False]]
    assert result.evidence.early_game_blocked.tolist() == [[False] * 5]
    assert result.evidence.finesse_available.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize("clue_available", [True, False])
def test_available_save_principle_play_clue_is_only_a_discard_metric(clue_available):
    """A Save Principle clue can also play a card without blocking discard."""
    authority = _authority_boundary(
        2,
        {0: (3, 8, 13, 18, 23), 1: (0, 9, 14, 19, 24)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, 0].set(clue_available)
    )
    state = HSM(Topology.standard(2)).initialize(authority)

    result = _discard_catalogue(2)(
        state,
        authority,
        jnp.asarray([[0, 10]]),
        jnp.asarray([[True, clue_available]]),
    )

    if clue_available:
        assert bool(result.result.follows[0, 1])
        assert bool(result.evidence.save_principle[0, 1])
        assert bool(result.evidence.play_meaning[0, 1])
        assert bool(result.evidence.minimum_value[0, 1])
    assert bool(result.result.follows[0, 0])
    assert not bool(result.evidence.early_game_blocked[0, 0])
    assert result.evidence.save_available.tolist() == [clue_available]


@pytest.fixture(scope="module")
def reported_boundaries():
    """Replay the reported seed-zero history once through production runtime."""
    prefix = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23)
    runtime = BoundaryRuntime(
        parse_args(["--inspect-boundary", "--num-players", "5", "--seed", "0"])
    )
    runtime.warmup()
    reports = {}
    for turn, action in enumerate(prefix, start=1):
        runtime.advance(action)
        if turn in (7, 8, 11, 13, 14, 16):
            reports[turn] = runtime.inspect()
    return reports


@pytest.mark.jax
@pytest.mark.parametrize(
    "turn, chop, early_blocked",
    [
        (7, 0, False),
        (8, 3, False),
        (11, 0, True),
        (13, 2, False),
        (14, 2, False),
        (16, 0, False),
    ],
)
def test_reported_discard_boundaries_are_consistent(
    reported_boundaries, turn, chop, early_blocked
):
    """The reported hands use the same discard targets, checks, and explanations."""
    report = reported_boundaries[turn]
    actions = structured_boundary(report)["result"]["actions"]
    discards = [action for action in actions if action["action_id"] < 4]
    assert len(discards) == 4
    metrics = set()
    for action in discards:
        selected_chop = action["action_id"] == chop
        explanations = action["explanations"]
        assert [row["heading"] for row in explanations] == [
            "Target",
            "Checks",
            "Blocked",
        ]
        facts = {
            fact["label"]: fact["established"]
            for row in explanations
            for fact in row["facts"]
        }
        assert facts["Known trash"] is False
        assert facts["Chop"] is selected_chop
        assert facts["Trash before chop"] is selected_chop
        assert facts["Early game"] is (selected_chop and early_blocked)
        assert action["follows"] is (selected_chop and not early_blocked)
        assert action["violations"] is (not selected_chop or early_blocked)
        assert type(facts["Finesse"]) is bool and type(facts["Save"]) is bool
        metrics.add((facts["Finesse"], facts["Save"]))
    assert len(metrics) == 1
    text = render_boundary(report)
    assert "Blocked: Finesse" in text and "Save" in text
    assert "Priority:" not in text and "Play/clue before first chop" not in text
    assert not report.existing_capacity_overflow
    assert report.hsm_call_count == 1


@pytest.mark.jax
def test_public_candidate_and_selected_discard_classifications_agree():
    """Training, profiler, and real advancement agree despite an owed finesse."""
    authority, state = _response_boundary()
    machine = HSM(Topology.standard(2))
    actions = jnp.asarray([[0, 4]])
    legal = jnp.asarray([[True, True]])

    candidate = jax.jit(machine.evaluate_actions)(state, authority, actions, legal)
    profiled = _discard_catalogue(2)(state, authority, actions, legal)
    selected = _real_transition(authority, 0, state)

    assert candidate.follows.tolist() == [[True, False]]
    assert candidate.violations.tolist() == [[False, True]]
    assert candidate.capacity_overflow.tolist() == [[False, False]]
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(
            jax.tree.leaves(candidate), jax.tree.leaves(profiled.result)
        )
    )
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]


@pytest.mark.jax
def test_catalogue_order_and_width_preserve_each_clue_recipient():
    """Different recipients retain their own clue value and discard alternatives."""
    authority = _authority_boundary(
        3,
        {0: (9, 0, 12, 18, 23), 1: (3, 5, 13, 17, 22), 2: (1, 7, 11, 16, 21)},
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = _after_clue(authority, target=0, next_player=2, color=0)
    topology = Topology.standard(3)
    machine = HSM(topology)
    state = machine.initialize(authority)
    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
    raw = jax.tree.map(lambda value: value[0], authority)
    legal = environment.get_legal_moves(raw)["agent_2"][None].astype(jnp.bool_)
    actions = jnp.arange(topology.action_count)[None]
    catalogue = _discard_catalogue(3)(state, authority, actions, legal)
    selected = jnp.asarray([[0, 10, 16, 20, 25]])
    narrow = _discard_catalogue(3)(state, authority, selected, legal[:, selected[0]])
    reverse = _discard_catalogue(3)(state, authority, actions[:, ::-1], legal[:, ::-1])

    assert narrow.result.follows.tolist() == [[False, True, True, True, True]]
    assert narrow.evidence.minimum_value[0, 3:].tolist() == [False, True]
    assert narrow.evidence.early_game_blocked[0, 0]
    assert not bool(jnp.any(catalogue.result.capacity_overflow))
    for expected, actual, reordered in zip(
        jax.tree.leaves(catalogue.result),
        jax.tree.leaves(narrow.result),
        jax.tree.leaves(reverse.result),
    ):
        assert jnp.array_equal(expected[:, selected[0]], actual)
        assert jnp.array_equal(expected, reordered[:, ::-1])
    assert jnp.array_equal(
        catalogue.evidence.minimum_value[:, selected[0]], narrow.evidence.minimum_value
    )
