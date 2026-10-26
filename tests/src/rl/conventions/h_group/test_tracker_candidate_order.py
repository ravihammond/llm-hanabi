"""Keep ordered originals independent of inactive or impossible sibling payloads."""

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, records, role_projection, scope_records
from tests.src.rl.conventions.h_group import matching_oracle


def _original_ordered_candidate_group(case):
    """Declare the original bounded group and its independent unary readers.

    Args:
        case: Original ordinary, later-ID49 or poisoned-sibling control.

    Returns:
        Current Play/Save records and the same three occupied hidden originals.
    """
    # Original rows0/3/6 become native alternatives0/2/3 in one group, with
    # the old inactive row1 retained as a hole. Only its original candidate2
    # changes to49 in the high-card control; positional membership stays fixed.
    later = 49 if case == "high_card" else 2
    old = records.empty_play_routes(())
    masks = old.stage_identity_masks.at[0, 0].set(jnp.uint32(2))
    roles = old.stage_roles.at[0, 0].set(jnp.uint8(1))
    candidates = old.candidate_ids.at[0, 0, :2].set(jnp.asarray((1, later), jnp.int32))
    if case in ("inactive_prefix", "impossible_prefix"):
        # Both Prompt stages carry real nonempty original metadata. Their
        # containing alternative is either inactive or incompatible at focus0.
        sibling = 1 if case == "inactive_prefix" else 3
        masks = masks.at[sibling, :2].set(jnp.asarray((2, 4), jnp.uint32))
        roles = roles.at[sibling, :2].set(jnp.uint8(2))
        candidates = candidates.at[sibling, :2, :2].set(
            jnp.asarray(((1, 2), (1, 2)), jnp.int32))
    routes = records.make_play_routes(
        old.identities.at[:4].set(jnp.asarray((0, 0, 0, 1), jnp.int8)),
        old.alive.at[:4].set(jnp.asarray((True, False, True, True))),
        masks, roles, candidates, old.conditional)

    # The source supplies three local occupied positions, not a played game.
    # Standard physical copies allow all R2/R3 pairs without a useful promise,
    # and every reader remains concealed from this component's modeled owner.
    cards = jnp.asarray((0, 1, later), jnp.int32)
    words = jnp.asarray((1, 6, 6), jnp.uint32)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32), raw=words, ground=words,
        positive=jnp.zeros(3, jnp.uint32), strong=jnp.zeros(3, jnp.bool_),
        original_dependencies=jnp.zeros((3, 2), jnp.uint32),
        hidden=jnp.ones(3, jnp.bool_), owned=jnp.ones(3, jnp.bool_),
        capacity=jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), dead=jnp.uint32(0),
        playable=jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20))),
        bits=provenance.card_bits(cards))
    return routes, records.empty_save_routes(()), scope


@pytest.mark.jax
@pytest.mark.parametrize("case", ("ordinary", "high_card", "inactive_prefix", "impossible_prefix"))
def test_original_candidate_order_ignores_only_inactive_or_impossible_siblings(case):
    """Retain all four original bounded-group order and padding controls.

    Args:
        case: Original ordinary, later-ID49 or poisoned-prefix component control.
    """
    # Its original focus0 and
    # R2 candidates1/2 belong to one declared group. The unrelated group product,
    # six complete combinations and mixed-radix cursor are explicitly retired.
    routes, saves, scope = _original_ordered_candidate_group(case)
    later = 49 if case == "high_card" else 2
    assert scope.cards.tolist() == [0, 1, later]
    assert scope.raw.tolist() == scope.ground.tolist() == [1, 6, 6]
    assert routes.alive.tolist() == [True, False, True, True, False]
    assert routes.identities.tolist() == [0, 0, 0, 1, -1]
    assert routes.stage_roles[0].tolist() == [1, 0, 0, 0]
    assert routes.stage_identity_masks[0].tolist() == [2, 0, 0, 0]
    assert routes.candidate_ids[0, 0].tolist() == [1, later, -1, -1, -1]
    assert int(routes.candidate_enabled[0, 0]) == 3
    if case in ("inactive_prefix", "impossible_prefix"):
        sibling = 1 if case == "inactive_prefix" else 3
        assert routes.stage_roles[sibling, :2].tolist() == [2, 2]
        assert routes.stage_identity_masks[sibling, :2].tolist() == [2, 4]
        assert routes.candidate_ids[sibling, :2, :2].tolist() == [[1, 2], [1, 2]]

    # Ordinary physical copies permit all four R2/R3 assignments for these two
    # originals. No preferred donor assignment supplies the expected answer.
    raw = np.asarray(scope.raw).copy()
    oracle = matching_oracle.support(tuple(raw), tuple(scope.hidden.tolist()),
                                     tuple(scope.capacity.tolist()))
    assert oracle.feasible and oracle.masks == (1, 6, 6)
    views = scope_records.views(routes, saves, jnp.int32(0), scope.raw,
                                scope.original_dependencies, scope)
    assert views.possible.tolist() == [True, False, True] + [False] * 7
    assert views.domains[0].tolist() == views.domains[2].tolist() == [1, 6, 6]
    shared = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    assert shared.tolist() == [1, 6, 6]

    # A compatible stage-free sibling prevents a shared supplier instruction.
    # Poison in a rejected sibling must neither erase the focus nor create one.
    windows = jnp.broadcast_to(scope.raw, views.domains.shape)
    roles, ready = role_projection.group_laws(
        routes, saves, 0, scope.cards, shared, views.domains,
        views.possible, windows, scope.playable)
    assert roles.tolist() == [[1, 0, 0, 0, 0, 0], [0] * 6, [0] * 6]
    assert ready.tolist() == [[0] * 3] * 3
    np.testing.assert_array_equal(scope.raw, raw)
    assert routes.candidate_ids[0, 0].tolist() == [1, later, -1, -1, -1]


@pytest.mark.jax
def test_inactive_original_leader_cannot_hide_its_surviving_required_connection():
    """Read the later required meaning through an inactive original first row."""
    # Source route_implications164 explicitly supplies one original group. Its
    # direct Y2 leader is inactive; the surviving R2 meaning still requires R1.
    _, saves, scope = _original_ordered_candidate_group("ordinary")
    words = jnp.asarray((32769, 66, 66), jnp.uint32)
    scope = scope._replace(raw=words, ground=words)
    original = records.empty_play_routes(())
    routes = records.make_play_routes(
        original.identities.at[:2].set(jnp.asarray((6, 1), jnp.int8)),
        original.alive.at[1].set(True),
        original.stage_identity_masks.at[1, 0].set(jnp.uint32(1)),
        original.stage_roles.at[1, 0].set(jnp.uint8(1)),
        original.candidate_ids.at[1, 0, 0].set(0), original.conditional)
    assert routes.alive.tolist() == [False, True, False, False, False]
    assert routes.candidate_ids[1, 0].tolist() == [0, -1, -1, -1, -1]

    # Independent physical copies allow the broad inputs. The native surviving
    # local meaning, rather than a first-row shortcut, establishes the connector.
    oracle = matching_oracle.support(tuple(words.tolist()),
        tuple(scope.hidden.tolist()), tuple(scope.capacity.tolist()))
    assert oracle.feasible and oracle.masks == (32769, 66, 66)
    views = scope_records.views(routes, saves, jnp.int32(1), words,
                                scope.original_dependencies, scope)
    assert views.possible.tolist() == [False, True] + [False] * 8
    shared = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    assert shared.tolist() == [1, 2, 66]

    # With no compatible stage-free sibling, the original R1 really is required.
    # The unrelated second focus stays broad and gains no response instruction.
    roles, ready = role_projection.group_laws(
        routes, saves, 1, scope.cards, shared, views.domains, views.possible,
        jnp.broadcast_to(words, views.domains.shape), scope.playable)
    assert roles.tolist() == [[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [0] * 6]
    assert ready.tolist() == [[1, 0, 0], [0] * 3, [0] * 3]
    assert scope.raw.tolist() == [32769, 66, 66]
