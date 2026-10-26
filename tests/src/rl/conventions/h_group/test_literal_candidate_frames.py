"""Preserve original ordinary readers beneath candidate literal restrictions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    authority, hsm_types, knowledge, matching, provenance, records, scope_records)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support, scenario_support


def _original_literal_candidate_context(clue):
    """Prepare the original two uncertain readers on a copy-consistent board.

    Args:
        clue: Original recipient Y1 or R1 literal hypothesis.

    Returns:
        Current records, genuine authority, original context and candidate clue.
    """
    # Cathy visibly holds two R1 and two Y1. Hiding Alpha and Bob therefore
    # leaves one physical copy of each, exactly the original tiny copy palette.
    physical = scenario_support.arranged_authority(3, {
        0: (0, 11, 12, 13, 14), 1: (5, 20, 21, 22, 23),
        2: (0, 0, 5, 5, 10)})
    before = jax.tree.map(lambda value: value[None], physical)
    state = record_support.prepared_state(3)
    words = jnp.asarray((33, 2048, 4096, 8192, 16384,
                         33, 1048576, 2097152, 4194304, 8388608,
                         1, 1, 32, 32, 1024), jnp.uint32)
    state = state.replace(literal_masks=state.literal_masks.at[0, :15].set(words))
    original = knowledge.prepare_context(
        state, before, Topology.standard(3), observer_ids=jnp.zeros((1, 1), jnp.int32))

    # The archive supplies candidate restrictions, including a contradiction;
    # neither this component nor its R1 control claims actual clue admission.
    # A color word has the same intersection with each original33 reader.
    color = int(clue == 32)
    recipients = state.hand_card_ids[:, 1]
    touched = jnp.asarray(((True, False, False, False, False),), jnp.bool_)
    candidate = hsm_types.PublicClue(
        jnp.asarray((0,), jnp.int32), jnp.asarray((1,), jnp.int32),
        jnp.asarray((0,), jnp.int8), jnp.asarray((color,), jnp.int8),
        jnp.asarray((31 << (5 * color),), jnp.uint32), recipients, touched,
        jnp.where(touched, recipients, -1), jnp.asarray((True,), jnp.bool_))
    return state, before, original, candidate


def _original_restricted_literal_scope(ordinary):
    """Declare the source's original group and synthetic physical reader palette.

    Args:
        ordinary: Disable accepted local evidence while retaining its payload.

    Returns:
        Native clue records and the source's immutable original scope inputs.
    """
    # The archive supplies both Prompt interpretations directly. Each names
    # original candidates0/1 before the same visible Y1 focus5; no public clue
    # admission is claimed for these independently declared component premises.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, :2].set(jnp.int8(5)),
        old.alive.at[0, 0, 0, :2].set(True),
        old.stage_identity_masks.at[0, 0, 0, :2, 0].set(
            jnp.asarray((1, 2), jnp.uint32)),
        old.stage_roles.at[0, 0, 0, :2, 0].set(jnp.uint8(2)),
        old.candidate_ids.at[0, 0, 0, :2, 0, :2].set(
            jnp.asarray((0, 1), jnp.int32)), old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(1),
        giver=bank.giver.at[0, 0].set(0), target=bank.target.at[0, 0].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(5),
        accepted=bank.accepted.at[0, 0, 0].set(not ordinary), play_routes=routes)

    # Preserve the original reduced copies as explicit scope data rather than
    # manufacturing a real authority with those nonstandard public counts.
    cards = jnp.arange(10, dtype=jnp.int32)
    words = jnp.asarray((7, 7, 7, 8, 16, 32, 64, 128, 256, 512), jnp.uint32)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32), raw=words, ground=words,
        positive=jnp.zeros(10, jnp.uint32), strong=jnp.zeros(10, jnp.bool_),
        original_dependencies=jnp.zeros((10, 2), jnp.uint32),
        hidden=cards < 5, owned=cards < 5,
        capacity=jnp.asarray((2, 2, 2, 1, 1) + (0,) * 20, jnp.int32),
        dead=jnp.uint32(0), playable=jnp.uint32(1 | 32 | 1024 | 32768 | 1048576),
        bits=provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("clue,expected", ((32, (1, 32)), (1, (0, 0))))
def test_literal_candidate_keeps_both_hidden_hands_and_original_readers(clue, expected):
    """Keep the exact copy support without overwriting original knowledge.

    Args:
        clue: Original recipient Y1 or R1 restriction from the source component.
        expected: Hand-worked observer and recipient first-card support words.
    """
    # The two original readers remain R1/Y1, with one copy of each available.
    # The original component independently supplies Alpha's R1 prerequisite;
    # it is separate from the immutable ordinary reader and candidate overlay.
    state, before, original, candidate = _original_literal_candidate_context(clue)
    raw = np.asarray(original.inputs.raw).copy()
    assert raw[0, 0, 1, (0, 5)].tolist() == [33, 33]
    assert original.inputs.hidden[0, 0, 1].tolist() == [True] * 10 + [False] * 5
    assert original.inputs.capacity[0, 0, 1, (0, 5)].tolist() == [1, 1]
    assert bool(original.feasible[0, 0, 1])

    # The current literal producer owns positive and negative clue changes.
    # Matching then consumes that overlay and the separately declared R1
    # prerequisite, rather than borrowing a SELF deduction from visible Bob.
    scope = knowledge.select_inputs(original.inputs, (0, 0, 1))
    ledger = authority.condition_literals(state, candidate)
    domains = ledger[0, scope.cards]
    prerequisite = jnp.uint32(1)
    domains = domains.at[0].set(domains[0] & prerequisite)
    answer = matching.support(domains, scope.hidden, scope.capacity)
    actual = (int(answer.masks[0]), int(answer.masks[5]))
    assert actual == expected
    assert bool(answer.feasible) is bool(expected[0])
    np.testing.assert_array_equal(original.inputs.raw, raw)
    assert state.literal_masks[0, (0, 5)].tolist() == [33, 33]


@pytest.mark.jax
@pytest.mark.parametrize("ordinary", (False, True), ids=("alternatives", "ordinary"))
def test_restricted_literal_hypotheses_keep_ordinary_and_local_feasibility(ordinary):
    """Keep the original physical and local supplier questions distinct.

    Args:
        ordinary: Remove the supplied local meaning and ask physical support only.
    """
    # The source supplies one group with alternative R1/R2 Prompt stages.
    # Raw readers remain7/7/7 even when a candidate restricts the first pair.
    bank, scope = _original_restricted_literal_scope(ordinary)
    raw = np.asarray(scope.raw).copy()
    assert raw[:3].tolist() == [7, 7, 7]
    assert scope.hidden.tolist() == [True] * 5 + [False] * 5
    assert scope.capacity[:5].tolist() == [2, 2, 2, 1, 1]
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    assert int(focus) == 5 and bool(accepted) is not ordinary
    assert routes.identities[:2].tolist() == [5, 5]
    assert routes.stage_identity_masks[:2, 0].tolist() == [1, 2]
    assert routes.stage_roles[:2, 0].tolist() == [2, 2]
    assert routes.candidate_ids[:2, 0, :2].tolist() == [[0, 1]] * 2

    # R3/R3 is physically possible beside the third R1/R2/R3 card, but cannot
    # supply either original stage. This is local admissibility, not a complete
    # search across clues or a demand to choose a particular matching witness.
    possible = []
    for restriction in (7, 6, 4):
        domains = scope.raw.at[:2].set(jnp.uint32(restriction))
        physical = matching.support(domains, scope.hidden, scope.capacity)
        assert bool(physical.feasible)
        if ordinary:
            possible.append(bool(physical.feasible))
        else:
            local = scope_records.views(
                routes, saves, focus, domains, scope.original_dependencies, scope)
            possible.append(bool(local.possible.any()))
    assert possible == [True, True, ordinary]
    np.testing.assert_array_equal(scope.raw, raw)

    # The fourth source row repeats restriction7 with its request disabled;
    # it is not physically impossible. Its retained consumer law is exercised
    # by tests/src/rl/conventions/h_group/test_tracker_scope_batches.py::
    # test_mixed_owner_facts_feed_independent_masked_play_profiles, including
    # both original masks (whole-file exit0, session66422, chunkdc0a21).
