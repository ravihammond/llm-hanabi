"""Keep repeated supplier identities inside their original candidate cohort.

The original two hands are explicit component premises. A separate modeled
focus lets their supplier OR use current records without claiming public clue
admission or restoring the retired general distinct-identity counter.
"""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import matching, provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology


def _original_red_or_blue_supplier_records(width):
    """Give both color lanes the same original supplier candidates.

    Args:
        width: Original four- or five-card hand width.

    Returns:
        One declared accepted group with Red2 and Blue2 focus alternatives.
    """
    # The extra focus belongs to a third, partly depleted modeled hand. Each
    # same-color lane asks only original0 or original1 for its preceding one.
    bank = records.empty(1, Topology.standard(4 if width == 4 else 3))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, :2].set(jnp.asarray((1, 21), jnp.int8)),
        old.alive.at[0, 0, 0, :2].set(True),
        old.stage_identity_masks.at[0, 0, 0, :2, 0].set(
            jnp.asarray((1, 1048576), jnp.uint32)),
        old.stage_roles.at[0, 0, 0, :2, 0].set(1),
        old.candidate_ids.at[0, 0, 0, :2, 0, :2].set(
            jnp.asarray((0, 1), jnp.int32)), old.conditional)
    return bank.replace(count=bank.count.at[0].set(1),
        giver=bank.giver.at[0, 0].set(1), target=bank.target.at[0, 0].set(2),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(49),
        accepted=bank.accepted.at[0, 0, 0].set(True), play_routes=routes)


def _original_repeated_identity_scope(width):
    """Preserve the two hands and charge its visible neighboring cards.

    Args:
        width: Original four- or five-card hand width.

    Returns:
        Current immutable component inputs, including one separate held focus.
    """
    # A is Red1, B is Blue1 and C is Green1. Both original A cards remain
    # ordinary identities; their OR never turns them into two useful promises.
    own = (0, 0, 10, 20, 10)[:width]
    neighbor = (20, 9, 14, 19, 24)[:width]
    words = tuple(1 << identity for identity in own + neighbor) + (2097154,)
    cards = jnp.asarray(tuple(range(2 * width)) + (49,), jnp.int32)
    domains = jnp.asarray(words, jnp.uint32)
    focus = cards == 49
    counts = [3, 2, 2, 2, 1] * 5
    for identity in neighbor:
        counts[identity] -= 1

    # The observer's original hand and modeled focus are concealed. The
    # neighboring hand remains visible, with each physical copy already paid.
    return scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), domains, domains,
        jnp.where(focus, domains, jnp.uint32(0)), focus,
        jnp.zeros((cards.size, 2), jnp.uint32), (cards < width) | focus,
        focus, jnp.asarray(counts, jnp.int32), jnp.uint32(0),
        jnp.uint32(1082401), provenance.card_bits(cards))


@pytest.mark.jax
@pytest.mark.parametrize("width", (4, 5))
def test_repeated_original_identity_supplies_one_without_recruiting_outsiders(width):
    """Keep the repeated A and both outside B cards in their own scope.

    Args:
        width: Original four- or five-card hand width.
    """
    # Preserve the full historical hand prefix before reading the current OR.
    # The added focus starts with both colors, so Blue fails on its suppliers.
    bank = _original_red_or_blue_supplier_records(width)
    scope = _original_repeated_identity_scope(width)
    assert scope.cards.tolist() == list(range(2 * width)) + [49]
    assert scope.raw[:width].tolist() == [1, 1, 1024, 1048576, 1024][:width]
    assert scope.raw[width:-1].tolist() == [1048576, 512, 16384, 524288, 16777216][:width]
    assert int(scope.raw[-1]) == 2097154
    assert scope.hidden.tolist() == [True] * width + [False] * width + [True]
    assert scope.strong[:2].tolist() == [False, False]
    assert bank.play_routes.candidate_ids[0, 0, 0, :2, 0, :2].tolist() == [[0, 1], [0, 1]]
    ordinary = matching.support(scope.raw, scope.hidden, scope.capacity)
    assert bool(ordinary.feasible) and int(ordinary.masks[-1]) == 2097154
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    local = scope_records.views(
        routes, saves, focus, scope.raw, scope.original_dependencies, scope)
    assert bool(accepted) and local.possible[:2].tolist() == [True, False]

    # One actual group certificate reserves A once. Neither the own-hand B nor
    # the neighboring B can join original[0,1], or enter that group's evidence.
    support, proof, sources = scope_records.advance(
        scope.raw, scope.original_dependencies, bank, 0, 0, scope)
    assert support[:-1].tolist() == scope.raw[:-1].tolist()
    assert int(support[-1]) == 2
    _, _, _, guaranteed, dependencies = scope_records.project_clues(
        support, proof, sources, bank, 0, 0, scope, include_guarantees=True)
    assert int(guaranteed) & (1 | 1048576) == 1
    assert int(guaranteed) == 3
    assert dependencies[0].tolist() == [3, 131072]
    assert dependencies[20].tolist() == [0, 0]
    cohort = matching.required(
        support, scope.hidden & scope.strong, scope.cards, proof)
    assert bool(cohort.feasible) and int(cohort.mask) == 2
    assert cohort.members[0].tolist() == [0, 0]
