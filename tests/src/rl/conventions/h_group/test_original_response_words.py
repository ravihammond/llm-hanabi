"""Keep original mask-valued response relationships separate from play permission."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    clue_sources, provenance, records, role_projection, scope_records, support_lanes)
from rl.conventions.h_group.game_topology import Topology


_project_response_words = jax.jit(scope_records.project_clues, static_argnames=("diagnostics",))


def _multibit_response_group(words):
    """Declare the original two-position response without supplied output notes.

    Args:
        words: Explicit domains on three originals, a foreign focus and padding.

    Returns:
        Current conditional Finesse records, stable IDs and independent domains.
    """
    # Focus10 is outside the supplier hand. The source's arbitrary R1/R2 mask
    # stays a uint32 relationship, without implying both ranks can play at once.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(3), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, 0].set(jnp.uint32(3)),
        empty.stage_roles.at[0, 0].set(jnp.uint8(3)),
        empty.candidate_ids.at[0, 0, :2].set(jnp.asarray((0, 1), jnp.int32)),
        empty.conditional.at[0, 0].set(True))
    return routes, jnp.asarray((0, 1, 2, 10, -1), jnp.int32), jnp.asarray(words, jnp.uint32)


def _response_views(routes, cards, support):
    """Read the supplied original response through the actual bounded lane core.

    Args:
        routes: One current conditional relationship with its original positions.
        cards: Original card IDs and explicit absent-slot sentinel.
        support: Independent current domains for those original cards.

    Returns:
        Actual local compatibility, necessary identity words and certificates.
    """
    # All declared cards fit standard physical capacities. No selected matching
    # or identity choice supplies the expected conditional annotation.
    count = cards.shape[0]
    return support_lanes.group_views(
        routes, records.empty_save_routes(()), 10, cards,
        jnp.full(50, -1, jnp.int32), support, jnp.zeros((count, 2), jnp.uint32),
        jnp.zeros(count, jnp.bool_), jnp.ones(count, jnp.bool_),
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32(0), jnp.uint32(1082401))


def _independent_response_scope():
    """Declare original supplier domains separately from two foreign focuses.

    Returns:
        Current immutable reader scope and empty independent source certificates.
    """
    # The first three originals belong to the supplier hand. Two different
    # focus IDs keep the original groups distinct without complete-world choices.
    cards = jnp.asarray((0, 1, 2, 10, 11, -1), jnp.int32)
    words = jnp.asarray((3, 4, 7, 8, 64, 0), jnp.uint32)
    zeros = jnp.zeros(6, jnp.uint32)
    evidence = jnp.zeros((6, 2), jnp.uint32)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words, zeros,
        jnp.zeros(6, jnp.bool_), evidence, cards >= 0,
        jnp.asarray((True, True, True, False, False, False)),
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32(0), jnp.uint32(1082401), provenance.card_bits(cards))
    return scope, clue_sources.SourceProofs(zeros, evidence, evidence, zeros != 0)


def _independent_response_records(condition_mask):
    """Supply independent necessary and conditional original relationships.

    Args:
        condition_mask: Keep the unsupported old mask3 or the compatible mask7.

    Returns:
        Native original records, unchanged supplier domains and empty source inputs.
    """
    # Original0 is the sole source for R1/R2 in the first relationship. The
    # second original group may separately condition original1 on original0.
    first, _, _ = _multibit_response_group((3, 4, 7, 8, 0))
    second = first.replace(identities=first.identities.at[0].set(6),
        stage_identity_masks=first.stage_identity_masks.at[0, 0].set(jnp.uint32(condition_mask)))
    bank = records.empty(1, Topology.standard(2))
    routes = jax.tree.map(
        lambda old, needed, waiting: old.at[0, 0, 0].set(needed).at[0, 0, 1].set(waiting),
        bank.play_routes, first, second)
    bank = bank.replace(count=bank.count.at[0].set(2),
        giver=bank.giver.at[0, :2].set(0), target=bank.target.at[0, :2].set(1),
        accepted=bank.accepted.at[0, 0, :2].set(True), play_routes=routes,
        focus_card_ids=bank.focus_card_ids.at[0, 0, :2].set(jnp.asarray((10, 11))))
    scope, sources = _independent_response_scope()
    return bank, scope, sources


@pytest.mark.jax
def test_original_conditional_response_keeps_the_whole_multibit_requirement():
    """Retain the uint32 R1/R2 relationship without choosing an identity."""
    # The original source directly supplies an arbitrary mask-valued stage.
    # This current component contract does not claim public clue admission of it.
    routes, cards, support = _multibit_response_group((3, 7, 16, 8, 0))
    local = _response_views(routes, cards, support)
    windows = jnp.broadcast_to(support, local.domains.shape)
    words = role_projection.group_condition_words(
        routes, records.empty_save_routes(()), 10, cards, support,
        local.domains, local.possible, windows, jnp.uint32(0))

    # Both original positions still fit the requirement. The later original1
    # depends on original0, retaining both bits even though neither is singled out.
    assert bool(local.possible[0])
    assert int(words[1, 0]) == 3
    assert words.dtype == jnp.uint32
    assert np.unique(np.asarray(words)).tolist() == [0, 3]
    roles, ready = role_projection.group_laws(
        routes, records.empty_save_routes(()), 10, cards, support,
        local.domains, local.possible, windows, jnp.uint32(1082401))
    assert roles[:3, 2].tolist() == [0, 0, 0]
    assert not bool(ready[:3].any())
    assert routes.candidate_ids[0, 0].tolist() == [0, 1, -1, -1, -1]
    assert support.tolist() == [3, 7, 16, 8, 0]


@pytest.mark.jax
@pytest.mark.parametrize(
    "completed,fulfilled,possible", ((False, -1, False), (True, 0, True),
                                    (True, 49, False)),
    ids=("absent-pending", "original-completed", "another-copy-completed"))
def test_absent_original_requires_its_own_completed_response(completed, fulfilled, possible):
    """Keep an empty hand from satisfying an unfulfilled original stage.

    Args:
        completed: Public completion marker supplied as a component premise.
        fulfilled: Original certificate, or an unrelated copy of the same rank.
        possible: Independently expected compatibility of the original meaning.
    """
    # Source occurrence249's empty-frame distinction is now an original-stage
    # contract. The focus is publicly revealed; every current hand slot is absent.
    routes, _, _ = _multibit_response_group((0,) * 5)
    routes = routes.replace(
        stage_identity_masks=routes.stage_identity_masks.at[0, 0].set(jnp.uint32(1)),
        candidate_ids=routes.candidate_ids.at[0, 0, 1].set(-1),
        conditional=routes.conditional.at[0, 0].set(False),
        done=routes.done.at[0, 0].set(completed),
        fulfilled_by=routes.fulfilled_by.at[0, 0].set(fulfilled))
    cards = jnp.full(5, -1, jnp.int32)
    support = jnp.zeros(5, jnp.uint32)
    revealed = jnp.full(50, -1, jnp.int32).at[10].set(3)
    if fulfilled >= 0:
        revealed = revealed.at[fulfilled].set(0)

    # A real original certificate can discharge the stage after its departure.
    # Merely marking it complete through another copy cannot supply that evidence.
    result = support_lanes.group_views(
        routes, records.empty_save_routes(()), 10, cards, revealed, support,
        jnp.zeros((5, 2), jnp.uint32), jnp.zeros(5, jnp.bool_),
        jnp.zeros(5, jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32(0), jnp.uint32(1082401))
    assert bool(result.possible[0]) is possible
    assert bool(result.certified[0]) is possible
    assert not bool(result.possible[1:].any())
    assert not bool(result.domains.any())
    assert cards.tolist() == [-1] * 5


@pytest.mark.jax
@pytest.mark.parametrize("condition_mask,condition_word", ((3, 0), (7, 4)),
                         ids=("unsupported-original-condition", "compatible-independent-condition"))
def test_required_supplier_and_compatible_condition_remain_independent(
        condition_mask, condition_word):
    """Retain the two kinds of information without stale unsupported bits.

    Args:
        condition_mask: Original incompatible R1/R2 or compatible R1/R2/R3 stage.
        condition_word: Current later supplier's supported condition, zero or R3.
    """
    # Original1 is R3=4 and cannot acquire a condition saying it is R1/R2=3.
    # A separate compatible original relationship can still condition that same
    # card while original0 retains its independent necessary R1/R2 Finesse.
    bank, scope, sources = _independent_response_records(condition_mask)
    arguments = (scope.raw, scope.original_dependencies, sources, bank, 0, 0, scope)
    roles, ready, _ = _project_response_words(*arguments)
    _, _, conditions = _project_response_words(*arguments, diagnostics=True)
    assert roles[:, 2].tolist() == [3, 0, 0, 0, 0, 0]
    assert roles[:3, 0].tolist() == [0, 0, 0]
    assert not bool(roles[-1].any()) and not bool(ready[-1].any())
    assert int(conditions[1, 0]) == condition_word
    assert np.count_nonzero(np.asarray(conditions)) == int(condition_word != 0)
    assert conditions.dtype == jnp.uint32
    assert bank.play_routes.candidate_ids[0, 0, 1, 0, 0].tolist() == [0, 1, -1, -1, -1]
    assert int(bank.play_routes.candidate_enabled[0, 0, 1, 0, 0]) == 3
    assert scope.raw.tolist() == [3, 4, 7, 8, 64, 0]


@pytest.mark.jax
@pytest.mark.parametrize("second_hand", (False, True), ids=("first-hand", "second-hand"))
def test_sole_original_supplier_keeps_its_full_requirement_in_either_hand(second_hand):
    """Retain the whole required word without a removed per-hand report.

    Args:
        second_hand: Locate the same original supplier in either hidden hand half.
    """
    # The original source supplies domains3/4/7 and a requirement3 directly.
    # Current named response words retain that information wherever its stable
    # card is located; the removed required_hand_masks API is not recreated.
    routes, _, _ = _multibit_response_group((3, 4, 7, 8, 0))
    cards = jnp.asarray((0, 1, 2, -1, -1, 10, 11, 12, -1, -1), jnp.int32)
    support = jnp.asarray((3, 4, 7, 0, 0, 8, 32, 1024, 0, 0), jnp.uint32)
    if second_hand:
        cards, support = jnp.roll(cards, 5), jnp.roll(support, 5)
    local = _response_views(routes, cards, support)
    windows = jnp.broadcast_to(support, local.domains.shape)
    roles, ready = role_projection.group_laws(
        routes, records.empty_save_routes(()), 10, cards, support,
        local.domains, local.possible, windows, jnp.uint32(1082401))

    # Original1 cannot supply either bit. Original0 therefore keeps BOTH R1/R2
    # as its named Finesse; a possible R2 is never relabelled currently playable.
    position = 5 if second_hand else 0
    assert bool(local.possible[0])
    assert int(local.domains[0, position]) == 3
    expected = [0] * 10
    expected[position] = 3
    assert roles[:, 2].tolist() == expected
    assert roles.dtype == jnp.uint32
    assert int(ready[position, 2]) & ~1 == 0
    own = roles[position:position + 3]
    assert own[:, 0].tolist() == [0, 0, 0]
    assert not bool(jnp.where((cards < 0)[:, None], roles, 0).any())
    assert routes.candidate_ids[0, 0].tolist() == [0, 1, -1, -1, -1]
