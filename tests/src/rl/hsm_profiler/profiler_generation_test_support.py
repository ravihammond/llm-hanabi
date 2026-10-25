# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Inspect genuine tracker histories through the current public profiler."""

import dataclasses
from functools import lru_cache, partial
from operator import itemgetter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rl.conventions.h_group import game_topology, profiler_evidence
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import snapshot as snapshot_lib
from rl.hsm_profiler.runtime import BoundaryRuntime
from rl.game.game_layout import extract_deck_order
from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler import profiler_test_support


@lru_cache
def catalogue_for(players):
    """Share the genuine public inspector for one standard player geometry.

    Args:
        players: Number of physical seats in the actual authority and tracker.

    Returns:
        A compiled public profiler whose cards and actions stay runtime inputs.
    """
    # Reuse geometry without specializing the calculation to an arranged deal.
    topology = game_topology.Topology.standard(players)
    return jax.jit(partial(
        profiler_evidence.evaluate_catalogue_profiled, topology=topology,
    ))


def inspect_boundary(state, batched_authority, catalogue, boundary):
    """Inspect returned tracker records with the ordinary production adapters.

    Args:
        state: Tracker state returned by genuine selected updates.
        batched_authority: Corresponding real authority with a singleton game axis.
        catalogue: Shared public production inspector for this player geometry.
        boundary: Number of actual moves already completed.

    Returns:
        Canonical snapshot generated from the actual inspection result.
    """
    # The real authority supplies physical seats, roster mapping and legal actions.
    authority = jax.tree.map(itemgetter(0), batched_authority)
    players = state.hand_card_ids.shape[1]
    environment = scenario_support.environment(players)
    _, _, legal = boundary_inspection.acting_legal(environment, authority)

    # Project this completed calculation once; no expected masks enter the tracker.
    profiled = catalogue(state, batched_authority, legal[None])
    return snapshot_lib.project_snapshot(authority, state, profiled, legal, boundary)


class BoundaryReportInputs(NamedTuple):
    """Keep actual inspection inputs without copying or simulating a game.

    Attributes:
        state: Current returned tracker state with its singleton batch dimension.
        authority: Matching normalized actual authority with the same batch axis.
        environment: Actual environment that supplies current action legality.
    """

    state: object
    authority: object
    environment: object


def inspect_scenario_report(scenario, actions, catalogue, *, measure_state=False):
    """Build the real host report from one catalogue call on an arranged history.

    Args:
        scenario: Genuine current authority and returned tracker state.
        actions: Actual public moves preceding this report boundary.
        catalogue: Current canonical inspection callable, optionally counted.
        measure_state: Count actual retained array bytes in the host report.

    Returns:
        Production BoundaryReport from the actual numerical classification.
    """
    # This is the same production projection used by BoundaryRuntime, without
    # placing an arranged authority inside a seeded runtime or supplying answers.
    authority = jax.tree.map(itemgetter(0), scenario.authority)
    players = scenario.state.hand_card_ids.shape[1]
    topology = game_topology.Topology.standard(players)
    assert int(authority.turn) == len(actions)
    config = dataclasses.replace(profiler_test_support.boundary_config(
        num_players=players), turn=len(actions), preset_actions=tuple(actions))
    actor, roster, legal = boundary_inspection.acting_legal(
        scenario.environment, authority)
    profiled = catalogue(scenario.state, scenario.authority, legal[None])
    fields, _ = boundary_inspection.project_boundary(
        config, topology, scenario.environment, authority, scenario.state,
        profiled, legal, 0, actor, measure=False)
    # The ordinary text renderer expects the same six stage keys as an
    # unmeasured runtime. Zeros describe disabled measurement, not performance.
    timings = dict.fromkeys((
        "initialization", "selected_step_compilation", "prefix_replay",
        "catalogue_compilation", "catalogue_hsm_call", "host_projection"), 0.0)
    return boundary_inspection.boundary_report(
        config, topology, scenario.state, actor, roster, fields, timings,
        measure=measure_state)


@lru_cache
def runtime_for(players):
    """Keep one genuine runtime's executables across independent public resets.

    Args:
        players: Number of physical players sharing this compiled geometry.

    Returns:
        The actual profiler runtime; callers reset it before every new history.
    """
    # Share executable preparation only; each public reset clears retained facts.
    config = profiler_test_support.boundary_config(num_players=players)
    return BoundaryRuntime(config, measure=False)


def advance_following(runtime, actions):
    """Advance a stated accepted prefix while checking every returned boundary.

    Args:
        runtime: Actual profiler carrying its returned authority and tracker state.
        actions: Public-history moves independently expected to follow conventions.
    """
    # This helper is reserved for accepted premises, never incidental setup moves
    # or deliberately misleading responses whose compliance is not established.
    for action in actions:
        assert runtime.advance(action) == {"follows": True, "violations": False}
        assert_runtime_complete(runtime)


def assert_runtime_complete(runtime):
    """Require a genuine returned boundary to have complete retained facts.

    Args:
        runtime: Actual profiler carrying the selected operation's returned state.
    """
    # Missing work cannot masquerade as an absent supplier or permission.
    assert runtime.state.capacity_overflow.tolist() == [False]
    assert runtime.state.unresolved.tolist() == [False]


def seeded_scenario_with_exchange(seed: int, seat: int, slot: int, identity: int):
    """Recreate a complete seeded physical deal with one copy-preserving exchange.

    Args:
        seed: Public seed identifying the initial five-player physical layout.
        seat: Initial physical hand owner whose hidden card changes.
        slot: Initial hand position exchanged before tracker initialization.
        identity: Physical identity exchanged with an undealt copy after first draw.

    Returns:
        A newly initialized genuine Scenario preserving the original roster and deck.
    """
    # Read only the real reset authority's physical deal, never calculated answers.
    source = runtime_for(5)
    source.reset(seed)
    pairs = extract_deck_order(source.authority, num_players=5, hand_size=4)
    deck = [5 * color + rank for color, rank in pairs]
    replacement = deck.index(identity, 21)
    original = 4 * seat + slot
    deck[original], deck[replacement] = deck[replacement], deck[original]
    hands = {owner: tuple(deck[4 * owner:4 * (owner + 1)]) for owner in range(5)}

    # The shared environment initializer deals the exact complete standard copies
    # with the actual seed's seating. No active authority or learned state is edited.
    roster = tuple(map(int, np.asarray(source.authority.seat_order)))
    return scenario_support.Scenario(
        5, hands, draws=tuple(deck[20:]), roster_by_seat=roster)


def original_stage(state, observer: int, focus: int, identity: int, required: int):
    """Read one declared original stage without generating a response explanation.

    Args:
        state: Actual returned tracker records after genuine public events.
        observer: Physical observer whose accepted original clue is inspected.
        focus: Original focus card ID, independent of its current hand position.
        identity: Original zero-based focus identity identifying its local alternative.
        required: Original zero-based supplier identity identifying its ordered stage.

    Returns:
        The original role, candidate IDs, public completion and actual answering ID.
    """
    # Choose the original accepted focus meaning semantically, never by bank position.
    clues = state.clues
    routes = clues.play_routes
    groups = np.asarray(clues.accepted[0, observer]) & (
        np.asarray(clues.focus_card_ids[0, observer]) == focus)
    matching = groups[:, None] & np.asarray(routes.alive[0, observer])
    matching &= ~np.asarray(routes.retired[0, observer])
    matching &= np.asarray(routes.identities[0, observer]) == identity
    lanes = np.argwhere(matching)
    assert lanes.shape == (1, 2)
    group, lane = map(int, lanes[0])
    masks = np.asarray(routes.stage_identity_masks[0, observer, group, lane])
    stages = np.flatnonzero(masks == 1 << required)
    assert stages.shape == (1,)
    stage = int(stages[0])
    cards = np.asarray(routes.candidate_ids[0, observer, group, lane, stage])

    # Public fulfillment and the original membership remain separate observations.
    return {
        "role": int(routes.stage_roles[0, observer, group, lane, stage]),
        "candidates": tuple(map(int, cards[cards >= 0])),
        "done": bool(routes.done[0, observer, group, lane, stage]),
        "fulfilled_by": int(routes.fulfilled_by[0, observer, group, lane, stage]),
    }


def reorder_boundary_cards(authority, state, seat: int, order: tuple[int, ...]):
    """Arrange one coherent coordinate input without claiming a played transition.

    Args:
        authority: Batched genuine authority supplying physical and literal arrays.
        state: Aligned returned tracker with original stable-ID-keyed records.
        seat: Physical owner whose current hand coordinates are rearranged.
        order: Complete permutation of that owner's original current hand slots.

    Returns:
        New authority and tracker inputs with every slot-based card fact aligned.

    Raises:
        ValueError: The owner or current-slot permutation is invalid.
    """
    # A component permutation keeps originals within their real owner; it says
    # nothing about public move chronology, future Chop or card-age policy.
    players, hand = state.hand_card_ids.shape[1:]
    if not 0 <= seat < players or sorted(order) != list(range(hand)):
        raise ValueError("coordinate input needs a real owner and full slot permutation")
    slots = jnp.asarray(order, jnp.int32)
    physical = {}
    for name in ("player_hands", "card_knowledge", "colors_revealed", "ranks_revealed"):
        values = getattr(authority, name)
        physical[name] = values.at[:, seat].set(jnp.take(values[:, seat], slots, axis=1))

    # Every observer's cached card words move together. Owner-level guarantees
    # and original card-keyed literals, reveals and clue banks remain unchanged.
    cached = {}
    for name in (
        "grounded_masks", "support_masks", "good_touch_masks", "duplicated_masks",
        "role_masks", "ready_masks", "condition_flags", "useful_copy_guaranteed",
    ):
        values = getattr(state.ready, name)
        cached[name] = values.at[:, :, seat].set(jnp.take(values[:, :, seat], slots, axis=2))
    hand_ids = state.hand_card_ids.at[:, seat].set(
        jnp.take(state.hand_card_ids[:, seat], slots, axis=1))
    return authority.replace(**physical), state.replace(
        hand_card_ids=hand_ids, ready=state.ready.replace(**cached))
