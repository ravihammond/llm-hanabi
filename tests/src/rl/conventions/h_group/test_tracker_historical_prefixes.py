"""Keep original successful-prefix identities apart from arbitrary outcomes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_sources, provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle
from tests.src.rl.conventions.h_group.prefix_reader_test_support import (
    _original_conditioned_prefix_readers,
)


def _original_historical_prefix_scope(removed):
    """Declare the original known G3 beside a still-possible hidden G3 copy.

    Args:
        removed: Publicly reveal and remove original12, rather than keep it visible.

    Returns:
        Native original records and a count-consistent three-player scope.
    """
    # These historical sources supply component premises. The known G3 first
    # precedes hidden0 and original R2 supplier4; no admission history is claimed.
    _, old_scope, _ = _original_conditioned_prefix_readers(2, 1)
    bank = records.empty(1, Topology.standard(3))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, :, 0, 0].set(jnp.int8(2)), old.alive.at[0, :, 0, 0].set(True),
        old.stage_identity_masks.at[0, :, 0, 0, 0].set(jnp.uint32(2)),
        old.stage_roles.at[0, :, 0, 0, 0].set(jnp.uint8(2)),
        old.candidate_ids.at[0, :, 0, 0, 0, :3].set(jnp.asarray((12, 0, 4), jnp.int32)),
        old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(2),
        target=bank.target.at[0, 0].set(1), focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(8),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=routes)
    # Public Ones and G2 make G3/Y2 playable. Removing known12 moves its same
    # G3 charge from visible cards to public counts; the remaining G3 copy exists.
    visible = (3, 8, 12, 18, 23)
    words = old_scope.raw.at[0].set(jnp.uint32(4160)).at[1].set(jnp.uint32(8658944))
    words = words.at[8].set(jnp.uint32(4))
    raw = jnp.concatenate((words, jnp.left_shift(jnp.uint32(1), jnp.asarray(visible, jnp.uint32))))
    cards = jnp.arange(15, dtype=jnp.int32).at[12].set(-1 if removed else 12)
    raw = raw.at[12].set(jnp.uint32(0 if removed else 4096))
    capacity = [3, 2, 2, 2, 1] * 5
    for identity in (*range(0, 25, 5), 11, *visible):
        capacity[identity] -= 1
    dead = 1082401 | 2048 | (4096 if removed else 0)
    playable = 2164802 & ~2048 | (8192 if removed else 4096)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32).at[12].set(12 if removed else -1),
        raw=raw, ground=raw, positive=jnp.zeros(15, jnp.uint32), strong=jnp.zeros(15, jnp.bool_),
        original_dependencies=jnp.zeros((15, 2), jnp.uint32), hidden=(cards >= 0) & (cards < 10),
        owned=(cards >= 5) & (cards < 10), capacity=jnp.asarray(capacity, jnp.int32),
        dead=jnp.uint32(dead), playable=jnp.uint32(playable), bits=provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("removed", (False, True), ids=("visible-original", "removed-original"))
@pytest.mark.parametrize("word,possible", ((4160, True), (4096, False), (64, True)),
                         ids=("remaining-alternative", "repeated-green", "distinct-yellow"))
def test_original_visible_or_removed_prefix_retains_only_safe_successful_alternatives(
    removed, word, possible,
):
    """Keep a real second physical G3 separate from a second successful G3.

    Args:
        removed: Whether the original known G3 survives or is publicly removed.
        word: Broad G3/Y2, repeated G3 or safe Y2 current candidate support.
        possible: Independent original-prefix compatibility for this word.
    """
    # Sources prefix131/190/222 and retained_prefix639/723 preserve local
    # distinctness, alternative isolation and immutable unused original readers.
    # Full historical bijections and whole-frame exact zeroing remain retired.
    bank, scope = _original_historical_prefix_scope(removed)
    original = np.asarray(scope.raw).copy()
    current = scope.raw.at[0].set(jnp.uint32(word))
    physical = matching_oracle.support(
        tuple(current[:10].tolist()), (True,) * 10, tuple(scope.capacity.tolist()))
    assert physical.feasible and int(scope.capacity[12]) == 1
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    assert bool(accepted) and int(focus) == 8
    local = scope_records.views(routes, saves, focus, current, scope.original_dependencies, scope)
    assert bool(local.possible[0]) is possible
    if possible:
        assert int(local.domains[0, 0]) == 64
        assert int(local.domains[0, 1]) == 8658944
    roles, _, _ = scope_records.project_clues(
        current, scope.original_dependencies, clue_sources.empty(15), bank, 0, 0, scope)
    assert int(roles[8, 0]) == (4 if possible else 0)
    broad = scope_records.views(routes, saves, focus, scope.raw, scope.original_dependencies, scope)
    assert bool(broad.possible[0])
    readers = scope_records.window_readers(current, clue_sources.empty(15), scope)
    assert readers[:2].tolist() == [4160, 8658944]
    assert routes.candidate_ids[0, 0].tolist() == [12, 0, 4, -1, -1]
    assert (int(scope.cards[12]), int(scope.revealed[12])) == ((-1, 12) if removed else (12, -1))
    np.testing.assert_array_equal(scope.raw, original)


def _original_shared_historical_scope():
    """Keep the two original shared-card windows in their original order.

    Returns:
        Two separate original local routes and the shared physical reader scope.
    """
    # Source route_prefixes102 supplies both local constraints. Each is read
    # separately; this test never asks for a complete cross-group intersection.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, :2, 0].set(jnp.asarray((2, 7), jnp.int8)),
        old.alive.at[0, 0, :2, 0].set(True),
        old.stage_identity_masks.at[0, 0, :2, 0, 0].set(jnp.asarray((2, 64), jnp.uint32)),
        old.stage_roles.at[0, 0, :2, 0, 0].set(jnp.uint8(2)),
        old.candidate_ids.at[0, 0, :2, 0, 0, :3].set(
            jnp.asarray(((0, 1, 3), (1, 2, 4)), jnp.int32)), old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(2), giver=bank.giver.at[0, :2].set(1),
        target=bank.target.at[0, :2].set(0), accepted=bank.accepted.at[0, 0, :2].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 0, :2].set(jnp.asarray((20, 21))), play_routes=routes)
    cards = jnp.asarray((0, 1, 2, 3, 4, 20, 21), jnp.int32)
    words = jnp.asarray((2048, 67584, 65536, 2, 64, 4, 128), jnp.uint32)
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32).at[jnp.asarray((0, 5, 10, 15, 20))].add(-1)
    capacity = capacity.at[jnp.asarray((2, 7))].add(-1)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32), raw=words, ground=words,
        positive=jnp.zeros(7, jnp.uint32), strong=jnp.zeros(7, jnp.bool_),
        original_dependencies=jnp.zeros((7, 2), jnp.uint32), hidden=cards < 5, owned=cards < 5,
        capacity=capacity, dead=jnp.uint32(1082401), playable=jnp.uint32(2164802),
        bits=provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("shared,expected", ((2048, (False, True)), (65536, (True, False))))
def test_original_historical_routes_keep_opposite_shared_card_requirements_separate(shared, expected):
    """Read each route's own shared-card compatibility without multiplying clues.

    Args:
        shared: Physically possible G2 or W2 assignment to the same original1.
        expected: Independent per-route compatibility in original group order.
    """
    bank, scope = _original_shared_historical_scope()
    current = scope.raw.at[1].set(jnp.uint32(shared))
    physical = matching_oracle.support(
        tuple(current[:5].tolist()), (True,) * 5, tuple(scope.capacity.tolist()))
    assert physical.feasible
    actual = []
    for group, window in enumerate(((0, 1, 3), (1, 2, 4))):
        routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, group)
        assert bool(accepted) and int(focus) == 20 + group
        assert routes.candidate_ids[0, 0].tolist() == [*window, -1, -1]
        local = scope_records.views(routes, saves, focus, current, scope.original_dependencies, scope)
        broad = scope_records.views(routes, saves, focus, scope.raw, scope.original_dependencies, scope)
        assert bool(broad.possible[0])
        actual.append(bool(local.possible[0]))
    assert actual == list(expected)
    assert scope.raw[:3].tolist() == [2048, 67584, 65536]
