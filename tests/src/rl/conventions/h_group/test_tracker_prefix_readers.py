"""Keep original Prompt readers separate from later weak card restrictions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import clue_sources, matching, provenance, records, scope_records
from tests.src.rl.conventions.h_group import matching_oracle
from tests.src.rl.conventions.h_group.prefix_reader_test_support import (
    _original_conditioned_prefix_readers,
)


@pytest.mark.jax
@pytest.mark.parametrize(
    "rank, groups", ((2, 1), (1, 1), (2, 2)),
    ids=("rank-two-original-readers", "weak-green-ones", "two-original-groups"),
)
def test_narrowed_weak_cards_keep_original_prefix_readers(rank, groups):
    """Read original windows without inventing successful repeated-rank plays.

    Args:
        rank: Original rank-one or rank-two Prompt window.
        groups: One original group, or two sharing the same immutable readers.
    """
    # Sources route_prefixes195 and retained_closure137 distinguish current
    # assignments from original readers. Source retained_prompt_prefix179 adds
    # a second group sharing that same incidental pair; one G/B sequence can
    # serve both original windows without promising two successful Blue plays.
    # Its complete cross-group products are retired.
    bank, scope, narrowed = _original_conditioned_prefix_readers(rank, groups)
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(bank)]
    green, white, blue = (1 << (colour * 5 + rank - 1) for colour in (2, 3, 4))
    assert scope.cards.tolist() == list(range(10))
    assert scope.hidden.tolist() == [True] * 10
    assert scope.owned.tolist() == [False] * 5 + [True] * 5
    assert scope.raw[:2].tolist() == [green | blue] * 2
    assert narrowed[:2].tolist() == [green] * 2
    assert scope.raw[2:4].tolist() == [white | blue] * 2
    assert narrowed[2:4].tolist() == [white] * 2
    for group, candidates in enumerate(((0, 1, 4), (0, 1, 5))[:groups]):
        routes, _, focus, accepted = scope_records.group_at(bank, 0, 0, group)
        assert bool(accepted) and int(focus) == 8 + group
        assert routes.candidate_ids[0, 0].tolist() == [*candidates, -1, -1]

    # Two weak cards may physically share a colour. That ordinary assignment
    # does not certify two safe sequential plays of that same rank and colour.
    oracle = matching_oracle.support(
        tuple(narrowed.tolist()), tuple(scope.hidden.tolist()),
        tuple(scope.capacity.tolist()))
    physical = matching.support(narrowed, scope.hidden, scope.capacity)
    assert oracle.feasible and bool(physical.feasible)
    assert physical.masks.tolist() == list(oracle.masks)
    sources = clue_sources.empty(10)
    readers = scope_records.window_readers(narrowed, sources, scope)
    np.testing.assert_array_equal(readers, scope.raw)

    # Both groups use the same actual reader/projection contract. In the broad
    # control each has its own focus; narrowing attempts cannot invent a duty.
    wide_roles, _, _ = scope_records.project_clues(
        scope.raw, scope.original_dependencies, sources, bank, 0, 0, scope)
    narrow_roles, narrow_ready, _ = scope_records.project_clues(
        narrowed, scope.original_dependencies, sources, bank, 0, 0, scope)
    assert int(wide_roles[8, 0]) == 1 << (rank + 1)
    assert int(wide_roles[9, 0]) == (1 << (rank + 6) if groups == 2 else 0)
    assert not bool(narrow_roles.any()) and not bool(narrow_ready.any())
    assert scope.raw[:2].tolist() == [green | blue] * 2
    for before, after in zip(original, jax.tree.leaves(bank), strict=True):
        np.testing.assert_array_equal(before, after)


def _original_completed_prefix_before_finesse():
    """Declare departed original Prompt responses before two pending Finesses.

    Returns:
        Original native groups and a physically consistent post-response scope.
    """
    # The shared incidental pair has publicly supplied G2/B2 once. Original4
    # and5 then supplied R2/Y2; the later original R3/Y3 Finesses have not moved.
    bank, scope, _ = _original_conditioned_prefix_readers(2, 2)
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities, old.alive, old.stage_identity_masks,
        old.stage_roles.at[0, :, :2, 0, 1].set(jnp.uint8(3)),
        old.candidate_ids, old.conditional)
    routes = routes.replace(
        done=routes.done.at[0, :, :2, 0, 0].set(True),
        stage_retired=routes.stage_retired.at[0, :, :2, 0, 0].set(True),
        fulfilled_by=routes.fulfilled_by.at[0, :, :2, 0, 0].set(
            jnp.asarray((4, 5), jnp.int32)))
    bank = bank.replace(play_routes=routes)

    # Departed cards become genuine holes in this component frame. Their public
    # identities reduce physical counts and advance only the matching colours.
    originals = jnp.asarray((0, 1, 4, 5), jnp.int32)
    identities = jnp.asarray((11, 21, 1, 6), jnp.int32)
    cards = scope.cards.at[originals].set(-1)
    words = scope.raw.at[originals].set(jnp.uint32(0))
    public = jnp.uint32((1 << 11) | (1 << 21) | (1 << 1) | (1 << 6))
    scope = scope._replace(
        cards=cards, raw=words, ground=words,
        revealed=scope.revealed.at[originals].set(identities),
        hidden=cards >= 0, owned=cards >= 5,
        capacity=scope.capacity.at[identities].add(-1),
        dead=scope.dead | public,
        playable=(scope.playable & ~public) | (public << jnp.uint32(1)),
        bits=provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
def test_completed_original_prompt_prefix_leaves_its_later_finesse_pending():
    """Keep completed Prompt evidence separate from still-required Finesses."""
    # Source retained_prompt_prefix163 retains original stage separation. These
    # explicit public/progress component premises do not claim clue admission
    # or a complete joint result over historical incidental-colour assignments.
    bank, scope = _original_completed_prefix_before_finesse()
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(bank)]
    assert scope.cards.tolist() == [-1, -1, 2, 3, -1, -1, 6, 7, 8, 9]
    assert scope.revealed[jnp.asarray((0, 1, 4, 5))].tolist() == [11, 21, 1, 6]
    assert scope.capacity[jnp.asarray((11, 21, 1, 6))].tolist() == [1] * 4
    assert scope.raw[2:4].tolist() == [2162688] * 2
    for group in range(2):
        routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, group)
        assert bool(accepted) and int(focus) == 8 + group
        assert routes.stage_roles[0, :2].tolist() == [2, 3]
        assert routes.stage_identity_masks[0, :2].tolist() == [2 << (group * 5),
                                                                  4 << (group * 5)]
        assert routes.candidate_ids[0, 0].tolist() == [0, 1, 4 + group, -1, -1]
        assert routes.candidate_ids[0, 1].tolist() == [6 + group, -1, -1, -1, -1]
        assert routes.done[0, :2].tolist() == [True, False]
        assert routes.stage_retired[0, :2].tolist() == [True, False]
        assert int(routes.fulfilled_by[0, 0]) == 4 + group
        local = scope_records.views(routes, saves, focus, scope.raw,
                                    scope.original_dependencies, scope)
        assert local.possible.tolist() == [True] + [False] * 9
        assert local.domains[0, 2:4].tolist() == [2162688] * 2

    # The next required identity is already playable. Original departed
    # candidates gain no response duty; the later original Finesses do.
    sources = clue_sources.empty(10)
    roles, ready, _ = scope_records.project_clues(
        scope.raw, scope.original_dependencies, sources, bank, 0, 0, scope)
    expected_roles = [[0] * 6 for _ in range(10)]
    expected_ready = [[0] * 3 for _ in range(10)]
    for supplier, focus, identity in ((6, 8, 2), (7, 9, 7)):
        expected_roles[supplier][2] = expected_ready[supplier][2] = 1 << identity
        expected_roles[focus][0] = 1 << (identity + 1)
    assert roles.tolist() == expected_roles
    assert ready.tolist() == expected_ready
    assert scope.raw[2:4].tolist() == [2162688] * 2
    for before, after in zip(original, jax.tree.leaves(bank), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
@pytest.mark.parametrize(
    "later_kind, first_word, possible",
    (
        (0, 2099200, True), (2, 2099200, True), (3, 2099200, True),
        (0, 2048, False), (2, 2048, False), (3, 2048, False),
        (0, 2050, True), (3, 2050, True),
    ),
    ids=("terminal-gb", "prompt-gb", "finesse-gb", "terminal-gg",
         "prompt-gg", "finesse-gg", "terminal-rg", "finesse-rg"),
)
def test_original_prefix_safety_depends_on_its_readers_before_any_later_kind(
    later_kind, first_word, possible,
):
    """Keep terminal and later-stage safety without an invented outcome guard.

    Args:
        later_kind: No later stage0, original Prompt2 or original Finesse3.
        first_word: Original G2/B2, forced G2 or original R2/G2 reader word.
        possible: Independently specified bounded original-route compatibility.
    """
    # Sources prefix_proofs101 and retained_prompt_prefix316 share this local
    # reader law. Their old terminal acceptance of two successive G2 plays and
    # exhaustive intermediate colour-outcome guard are explicitly retired.
    bank, scope, _ = _original_conditioned_prefix_readers(2, 1)
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    assert bool(accepted) and int(focus) == 8
    identity = 3 if later_kind else 2
    routes = records.make_play_routes(
        routes.identities.at[0].set(jnp.int8(identity)), routes.alive,
        routes.stage_identity_masks.at[0, 1].set(jnp.uint32(4 if later_kind else 0)),
        routes.stage_roles.at[0, 1].set(jnp.uint8(later_kind)),
        routes.candidate_ids.at[0, 1, 0].set(6 if later_kind else -1),
        routes.conditional)
    words = scope.raw.at[:2].set(jnp.uint32(first_word)).at[8].set(1 << identity)
    scope = scope._replace(raw=words, ground=words)
    assert routes.candidate_ids[0, 0].tolist() == [0, 1, 4, -1, -1]
    assert routes.stage_roles[0].tolist() == [2, later_kind, 0, 0]

    # Two literal G2 copies fit in every control. A Prompt must nevertheless
    # reject certainly attempting both in sequence. R2/G2 can stop at an early
    # R2, while G2/B2 retains a safe incidental-colour alternative.
    oracle = matching_oracle.support(
        tuple(words.tolist()), tuple(scope.hidden.tolist()),
        tuple(scope.capacity.tolist()))
    assert oracle.feasible
    witness = (11, 11, 16, 16, 1, 6, 2, 7, identity, 8)
    assert all(int(word) & (1 << value)
               for word, value in zip(words, witness, strict=True))
    assert all(witness.count(value) <= int(scope.capacity[value]) for value in range(25))
    local = scope_records.views(routes, saves, focus, words,
                                scope.original_dependencies, scope)
    assert local.possible.tolist() == [possible] + [False] * 9
    if possible:
        assert int(local.domains[0, 8]) == 1 << identity
    assert scope.raw[:2].tolist() == [first_word] * 2
    assert routes.candidate_ids[0, 0].tolist() == [0, 1, 4, -1, -1]


def _original_completed_prefix_before_later_prompt(incidental):
    """Retain public G2 before the original later G3/R3 and G3/Y3 windows.

    Args:
        incidental: Visible G3, or the independently unsafe premature G4 control.

    Returns:
        The original two completed groups and their extended current reader scope.
    """
    # This fixture supplies public progress and original records as component
    # premises. Reuse that progress without claiming new public clue admission.
    bank, scope = _original_completed_prefix_before_finesse()
    old = bank.play_routes
    candidates = old.candidate_ids.at[0, :, :2, 0, 1, :2].set(
        jnp.asarray(((15, 6), (15, 7)), jnp.int32))
    routes = records.make_play_routes(
        old.identities, old.alive, old.stage_identity_masks,
        old.stage_roles.at[0, :, :2, 0, 1].set(jnp.uint8(2)),
        candidates, old.conditional)
    routes = routes.replace(done=old.done, stage_retired=old.stage_retired,
                             fulfilled_by=old.fulfilled_by)
    bank = bank.replace(play_routes=routes)

    # Both later windows read the same visible original, so one public G3
    # attempt can serve them both. Its physical copy is charged exactly once.
    cards = jnp.concatenate((scope.cards, jnp.asarray((15,), jnp.int32)))
    word = jnp.asarray((1 << incidental,), jnp.uint32)
    words = jnp.concatenate((scope.raw, word))
    scope = scope._replace(
        cards=cards, raw=words, ground=words,
        positive=jnp.concatenate((scope.positive, jnp.zeros(1, jnp.uint32))),
        strong=jnp.concatenate((scope.strong, jnp.zeros(1, jnp.bool_))),
        original_dependencies=jnp.concatenate(
            (scope.original_dependencies, jnp.zeros((1, 2), jnp.uint32))),
        hidden=jnp.concatenate((scope.hidden, jnp.zeros(1, jnp.bool_))),
        owned=jnp.concatenate((scope.owned, jnp.zeros(1, jnp.bool_))),
        capacity=scope.capacity.at[incidental].add(-1), bits=provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("incidental,possible", ((12, True), (13, False)),
                         ids=("green-three-after-green-two", "green-four-too-early"))
def test_completed_incidental_green_two_enables_original_later_prompt_order(incidental, possible):
    """Read the successful incidental colour before each later Prompt.

    Args:
        incidental: Original visible G3 or a premature G4 attempt.
        possible: Independently specified compatibility of each local window.
    """
    # The retained assertion concerns actual bounded local order. Exhaustive
    # equality to all 576 historical cross-group assignments remains retired.
    bank, scope = _original_completed_prefix_before_later_prompt(incidental)
    original = [np.asarray(value).copy() for value in jax.tree.leaves(bank)]
    assert int(scope.revealed[0]) == 11
    assert int(scope.playable) & 4096
    assert not int(scope.playable) & 8192
    assert int(scope.cards[-1]) == 15 and not bool(scope.hidden[-1])
    # Visible originals have already reduced capacity; fit only the hidden
    # cards rather than passing padded scope slots to the tiny oracle.
    hidden = tuple(scope.raw[scope.hidden].tolist())
    physical = matching_oracle.support(hidden, (True,) * len(hidden),
                                       tuple(scope.capacity.tolist()))
    assert physical.feasible
    for group in range(2):
        routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, group)
        assert bool(accepted) and int(focus) == 8 + group
        assert routes.stage_roles[0, :2].tolist() == [2, 2]
        assert routes.done[0, :2].tolist() == [True, False]
        assert int(routes.fulfilled_by[0, 0]) == 4 + group
        assert routes.candidate_ids[0, 1].tolist() == [15, 6 + group, -1, -1, -1]
        local = scope_records.views(routes, saves, focus, scope.raw,
                                    scope.original_dependencies, scope)
        assert local.possible.tolist() == [possible] + [False] * 9
        if possible:
            assert int(local.domains[0, -1]) == 4096

    # A single current projection reads both original groups. It cannot replace
    # either later Prompt with a Finesse or give the incidental card a new role.
    roles, ready, _ = scope_records.project_clues(
        scope.raw, scope.original_dependencies, clue_sources.empty(11), bank, 0, 0, scope)
    for source, focus, identity in ((6, 8, 2), (7, 9, 7)):
        assert int(roles[source, 1]) == (1 << identity if possible else 0)
        assert int(ready[source, 1]) == (1 << identity if possible else 0)
        assert int(roles[focus, 0]) == (1 << (identity + 1) if possible else 0)
        assert int(roles[source, 2]) == 0
    assert not bool(roles[-1].any()) and not bool(ready[-1].any())
    for before, after in zip(original, jax.tree.leaves(bank), strict=True):
        np.testing.assert_array_equal(before, after)
