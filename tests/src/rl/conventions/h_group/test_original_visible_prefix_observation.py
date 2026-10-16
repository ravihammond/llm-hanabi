"""Retain an independent visible certificate beside four original prefixes.

The observer-certificate contract uses explicit current supported
nonred-Two prefix premises. It does not derive the retired exact SELF marginal
over 512 joint outcomes or claim public admission of the supplied records.
"""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import matching, provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import observer_attribution_test_support as cases


def _original_independent_prefix_groups():
    """Keep four original prefixes and group zero's distinct local sibling.

    Returns:
        Current four-group bank sharing original10 Red4 as its focus.
    """
    # Each original prefix may play a nonred Two before fixed4 Red2. Visible5
    # Red3 follows; group zero keeps both its explicit Finesse and Play meanings.
    bank = records.empty(1, Topology.standard(3))
    old = bank.play_routes
    masks = old.stage_identity_masks.at[0, 0, :4, 0, :2].set(
        jnp.asarray((2, 4), jnp.uint32)).at[0, 0, 0, 1, :2].set(
            jnp.asarray((2, 4), jnp.uint32))
    roles = old.stage_roles.at[0, 0, :4, 0, :2].set(
        jnp.asarray((2, 3), jnp.uint8)).at[0, 0, 0, 1, :2].set(
            jnp.asarray((2, 1), jnp.uint8))
    prefixes = jnp.stack((jnp.arange(4), jnp.full(4, 4)), axis=-1)
    candidates = old.candidate_ids.at[0, 0, :4, 0, 0, :2].set(prefixes)
    candidates = candidates.at[0, 0, :4, 0, 1, 0].set(5)
    candidates = candidates.at[0, 0, 0, 1, 0, :2].set(jnp.asarray((0, 4), jnp.int32))
    candidates = candidates.at[0, 0, 0, 1, 1, 0].set(5)
    routes = records.make_play_routes(
        old.identities.at[0, 0, :4, 0].set(3).at[0, 0, 0, 1].set(3),
        old.alive.at[0, 0, :4, 0].set(True).at[0, 0, 0, 1].set(True),
        masks, roles, candidates, old.conditional)
    return bank.replace(count=bank.count.at[0].set(4),
        focus_card_ids=bank.focus_card_ids.at[0, 0, :4].set(10),
        accepted=bank.accepted.at[0, 0, :4].set(True), play_routes=routes)


def _original_visible_window_groups(future):
    """Add the separate current or future original conditional Red3 window.

    Args:
        future: Precede the visible conditional window with fixed4's Play Red2.

    Returns:
        All five original native groups, with six bounded local alternatives.
    """
    # Only the fifth group's own current stage changes. Its original visible
    # candidates5/10 remain Red3 and the incompatible same-focus Red4 fallback.
    bank = _original_independent_prefix_groups()
    old, stage = bank.play_routes, int(future)
    masks = old.stage_identity_masks.at[0, 0, 4, 0, stage].set(4)
    roles = old.stage_roles.at[0, 0, 4, 0, stage].set(3)
    candidates = old.candidate_ids.at[0, 0, 4, 0, stage, :2].set(
        jnp.asarray((5, 10), jnp.int32))
    if future:
        masks = masks.at[0, 0, 4, 0, 0].set(2)
        roles = roles.at[0, 0, 4, 0, 0].set(1)
        candidates = candidates.at[0, 0, 4, 0, 0, 0].set(4)
    routes = records.make_play_routes(
        old.identities.at[0, 0, 4, 0].set(3), old.alive.at[0, 0, 4, 0].set(True),
        masks, roles, candidates, old.conditional.at[0, 0, 4, 0, stage].set(True))
    return bank.replace(count=bank.count.at[0].set(5),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 4].set(10),
        accepted=bank.accepted.at[0, 0, 4].set(True), play_routes=routes)


def _original_visible_prefix_scope():
    """Keep four supported nonred Twos beside the original two visible hands.

    Returns:
        Actual ordinary SELF inputs at the original physical copy counts.
    """
    # The earlier supported nonred words are explicit component premises.
    # Their exact derivation across old live-prefix products is outside this law.
    visible = (2, 7, 12, 17, 22, 3, 8, 13, 18, 23)
    words = (2164800,) * 4 + (2,) + tuple(1 << identity for identity in visible)
    raw = jnp.asarray(words, jnp.uint32)
    cards = jnp.arange(15, dtype=jnp.int32)
    hidden = cards < 5
    counts = [3, 2, 2, 2, 1] * 5
    for identity in (0, 5, 10, 15, 20) + visible:
        counts[identity] -= 1
    capacity = jnp.asarray(counts, jnp.int32)
    physical = matching.support(raw, hidden, capacity)
    assert bool(physical.feasible)
    ground = jnp.where(hidden, physical.masks, raw)
    return scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), raw, ground,
        jnp.zeros(15, jnp.uint32), jnp.zeros(15, jnp.bool_),
        jnp.zeros((15, 2), jnp.uint32), hidden, hidden, capacity,
        jnp.uint32(1082401), jnp.uint32(2164802), provenance.card_bits(cards))


@pytest.mark.jax
@pytest.mark.parametrize("future", (False, True), ids=("current-window", "future-window"))
def test_original_visible_red_three_certificate_survives_four_independent_prefixes(future):
    """Retain the independent visible Red3 in both original stage controls.

    Args:
        future: Whether fixed4 Red2 precedes the conditional Red3 window.
    """
    # Five original groups and six local alternatives stay within native record
    # bounds. Their output never needs a bank of joint prefix interpretations.
    bank, scope = _original_visible_window_groups(future), _original_visible_prefix_scope()
    assert int(bank.count[0]) == 5
    assert int(bank.play_routes.alive.sum()) == 6
    assert bank.focus_card_ids[0, 0, :5].tolist() == [10] * 5
    assert bank.play_routes.stage_roles[0, 0, 0, :2, 1].tolist() == [3, 1]
    assert bank.play_routes.candidate_ids[0, 0, :4, 0, 0, :2].tolist() == [[0, 4], [1, 4], [2, 4], [3, 4]]
    stage = int(future)
    assert bank.play_routes.candidate_ids[0, 0, 4, 0, stage, :2].tolist() == [5, 10]
    assert bool(bank.play_routes.conditional[0, 0, 4, 0, stage])
    if future:
        assert int(bank.play_routes.stage_roles[0, 0, 4, 0, 0]) == 1
        assert int(bank.play_routes.candidate_ids[0, 0, 4, 0, 0, 0]) == 4
    assert scope.raw[:5].tolist() == [2164800] * 4 + [2]
    assert scope.raw[5:].tolist() == [1 << identity for identity in (2, 7, 12, 17, 22, 3, 8, 13, 18, 23)]
    support, proof, _ = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, bank, 0, 0, scope)
    current = matching.support(support, scope.hidden, scope.capacity)
    assert bool(current.feasible)
    actual = cases.collect_observation(cases.ObservationCase(bank, scope, support, proof))
    expected = [0] * 15
    expected[5] = 4
    assert actual.masks.tolist() == expected
    assert actual.dependencies[5].tolist() == [1024, 0]
    assert actual.readers[5].tolist() == [1056, 0]
