"""Keep necessary local supplier relations separate from ordinary copy counts."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle


def _original_prompt_pair(first_word):
    """Declare one original two-candidate Prompt beside its separate R2 focus.

    Args:
        first_word: Original first supplier's independently supplied identity word.

    Returns:
        Current accepted records and one correctly masked Bob SELF scope.
    """
    # Source relationship_propagation101 originally injected a generic R1
    # coverage clause over R1/R2 cards. A real R2 focus would itself exhaust R2
    # copies in its negative control, so use R1/Y1 to keep that unrelated count
    # proof absent. The same two original ambiguity/exclusion controls remain.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 1, 0, 0].set(1),
        old.alive.at[0, 1, 0, 0].set(True),
        old.stage_identity_masks.at[0, 1, 0, 0, 0].set(1),
        old.stage_roles.at[0, 1, 0, 0, 0].set(2),
        old.candidate_ids.at[0, 1, 0, 0, 0, :2].set(jnp.asarray((5, 6), jnp.int32)),
        old.conditional)
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(0),
        target=bank.target.at[0, 0].set(1),
        accepted=bank.accepted.at[0, 1, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 1, 0].set(7), play_routes=routes)
    cards = jnp.asarray((5, 6, 7, 8, 9, 0, 1, 2, 3, 4), jnp.int32)
    visible = (2, 7, 12, 17, 22)
    words = jnp.asarray((first_word, 33, 2, 2048, 65536)
                        + tuple(1 << identity for identity in visible), jnp.uint32)
    copies = [3, 2, 2, 2, 1] * 5
    for identity in visible:
        copies[identity] -= 1
    hidden = jnp.arange(10) < 5
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words,
        jnp.zeros(10, jnp.uint32).at[2].set(2),
        jnp.zeros(10, jnp.bool_).at[2].set(True),
        jnp.zeros((10, 2), jnp.uint32), hidden, hidden,
        jnp.asarray(copies, jnp.int32), jnp.uint32(0),
        jnp.uint32(sum(1 << identity for identity in range(0, 25, 5))),
        provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("first_word, expected", ((33, (33, 33)), (32, (32, 1))),
                         ids=("both-ambiguous", "first-independently-excluded"))
def test_original_prompt_pair_waits_for_independent_supplier_exclusion(first_word, expected):
    """Retain both original suppliers until evidence forces the last R1.

    Args:
        first_word: Original independent R1/Y1 ambiguity or established Y1.
        expected: Separately expected first and second supplier words.
    """
    # The physical oracle and actual no-group consumer both keep the supplied
    # words. The accepted original Prompt, rather than copy exhaustion, must be
    # responsible for identifying the second candidate in the exclusion case.
    bank, scope = _original_prompt_pair(first_word)
    raw = tuple(scope.raw[:5].tolist())
    ordinary = matching_oracle.support(raw, (True,) * 5, tuple(scope.capacity.tolist()))
    assert ordinary.feasible and ordinary.masks == raw
    unused = bank.replace(accepted=jnp.zeros_like(bank.accepted))
    independent = scope_records.advance(
        scope.raw, scope.original_dependencies, unused, jnp.int32(0), jnp.int32(1), scope)
    assert independent[0][:5].tolist() == list(raw)

    # Both cases read the same original stage and original candidate order.
    # No later replacement card or unrelated clue interpretation is introduced.
    support, _, sources = scope_records.advance(
        scope.raw, scope.original_dependencies, bank, jnp.int32(0), jnp.int32(1), scope)
    assert support[:2].tolist() == list(expected)
    assert support[2:5].tolist() == [2, 2048, 65536]
    assert sources.masks[:2].tolist() == ([0, 0] if first_word == 33 else [0, 1])
    assert scope.raw[:2].tolist() == [first_word, 33]
    assert bank.play_routes.candidate_ids[0, 1, 0, 0, 0, :2].tolist() == [5, 6]
    assert bank.play_routes.cursor[0, 1, 0, 0, 0].item() == 0


def _owner_local_focus_options(alternate):
    """Declare the original R1 belief beside an optional same-clue R2 sibling.

    Args:
        alternate: Keep the original sibling matching the foreign-visible R2.

    Returns:
        Typed original records and independently masked Alice/Bob SELF scopes.
    """
    # This fixture supplied historical beliefs directly. Keep its uncertain Red
    # focus and actual R2 while using unrelated singletons for the other cards,
    # so neither independent physical count can decide Alice's R1/R2 choice.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    identities = old.identities.at[0, :, 0, :2].set(jnp.asarray((0, 1), jnp.int8))
    alive = old.alive.at[0, :, 0, 0].set(True).at[0, :, 0, 1].set(alternate)
    routes = records.make_play_routes(identities, alive, old.stage_identity_masks,
                                      old.stage_roles, old.candidate_ids, old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(1),
        giver=bank.giver.at[0, 0].set(1), target=bank.target.at[0, 0].set(0),
        accepted=bank.accepted.at[0, :, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(0), play_routes=routes)
    cards = jnp.arange(10, dtype=jnp.int32)
    raw = jnp.asarray((3, 32, 1024, 32768, 1048576,
                       4, 128, 4096, 131072, 4194304), jnp.uint32)
    scopes = []
    actual = ((1, 5, 10, 15, 20), (2, 7, 12, 17, 22))
    for observer in range(2):
        capacity = [3, 2, 2, 2, 1] * 5
        for identity in actual[1 - observer]:
            capacity[identity] -= 1
        hidden = (cards < 5) if observer == 0 else (cards >= 5)
        ground = raw if observer == 0 else raw.at[0].set(2)
        scopes.append(scope_records.ScopeInputs(
            cards, jnp.full(50, -1, jnp.int32), raw, ground,
            jnp.zeros(10, jnp.uint32), jnp.zeros(10, jnp.bool_),
            jnp.zeros((10, 2), jnp.uint32), hidden, hidden,
            jnp.asarray(capacity, jnp.int32), jnp.uint32(0),
            jnp.uint32(sum(1 << identity for identity in range(0, 25, 5))),
            provenance.card_bits(cards)))
    return bank, scopes


def _local_focus_result(bank, observer, scope):
    """Read actual local lane, support and named Play outputs for one SELF scope.

    Args:
        bank: The same original declared clue records for both readers.
        observer: Actual reader whose own immutable record row is inspected.
        scope: Independently masked card-count and literal premises.

    Returns:
        Compatible first two lanes, supported focus and projected named Play.
    """
    # A visible physical card restricts this reader, never another reader's row.
    initial = scope.raw & scope.ground
    routes, saves, focus, _ = scope_records.group_at(bank, 0, observer, 0)
    local = scope_records.views(routes, saves, focus, initial,
                                 scope.original_dependencies, scope)
    support, proof, sources = scope_records.advance(
        initial, scope.original_dependencies, bank, jnp.int32(0),
        jnp.int32(observer), scope)
    roles, _, _ = scope_records.project_clues(
        support, proof, sources, bank, jnp.int32(0), jnp.int32(observer), scope)
    return local.possible[:2].tolist(), int(support[0]), int(roles[0, 0])


@pytest.mark.jax
@pytest.mark.parametrize("alternate", (False, True), ids=("only-r1", "r1-or-r2"))
def test_foreign_visible_focus_does_not_erase_owner_compatible_meanings(alternate):
    """Preserve both original owner-local controls despite foreign-visible R2.

    Args:
        alternate: Keep the same-clue R2 sibling beside the original R1 belief.
    """
    # The owner can physically hold either Red identity before reading the clue.
    # These are declared record consumers, not a claim that a Following public
    # clue creates a factually incorrect R1-only interpretation.
    bank, scopes = _owner_local_focus_options(alternate)
    owner_words = tuple(scopes[0].raw[:5].tolist())
    ordinary = matching_oracle.support(
        owner_words, (True,) * 5, tuple(scopes[0].capacity.tolist()))
    assert ordinary.feasible and ordinary.masks == owner_words
    owner_before = _local_focus_result(bank, 0, scopes[0])

    # Bob rejects the incompatible R1 locally; Alice must still retain it.
    # Assert the actual consumed lane, support and role projections rather than
    # treating unchanged storage bytes as evidence of observer isolation.
    foreign = _local_focus_result(bank, 1, scopes[1])
    owner_after = _local_focus_result(bank, 0, scopes[0])
    assert foreign == ([False, alternate], 2, 2 if alternate else 0)
    assert owner_before == ([True, alternate], 3 if alternate else 1,
                            3 if alternate else 1)
    assert owner_after == owner_before
