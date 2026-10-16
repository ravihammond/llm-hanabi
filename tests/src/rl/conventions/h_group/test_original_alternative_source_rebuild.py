"""Rebuild original alternative supplier proofs after a declared retraction.

The records are component premises, not public clue admission. Its old
zero guard is represented by conflicting weak native facts on original2. The
current two-hand scope observes shared certificates without an omitted solve.
"""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, matching, provenance, records, scope_records
from tests.src.rl.conventions.h_group import record_support


def _original_alternative_source_state(scenario, omit_guard):
    """Keep both original Prompt meanings and the third card's own restriction.

    Args:
        scenario: Original alternatives or originally failed reopened control.
        omit_guard: Retract only original2's declared contradictory evidence.

    Returns:
        Current original registry and native supplied source records.
    """
    # The original same-group alternatives share focus5 Yellow1 and original
    # candidates0/1, while requiring Red1 or Red2 separately. No public history
    # is claimed for these deliberately supplied component relationships.
    state = record_support.prepared_state(2)
    bank = state.clues
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, :2].set(5),
        old.alive.at[0, 0, 0, :2].set(True),
        old.stage_identity_masks.at[0, 0, 0, :2, 0].set(jnp.asarray((1, 2), jnp.uint32)),
        old.stage_roles.at[0, 0, 0, :2, 0].set(2),
        old.candidate_ids.at[0, 0, 0, :2, 0, :2].set(
            jnp.asarray((0, 1), jnp.int32)), old.conditional)
    guarded = scenario == "reopened" and not omit_guard

    # Conflicting weak Red1/Red2 inputs express the source's zero own guard.
    # Their original2 evidence and nonempty payloads survive the retraction.
    bank = bank.replace(count=bank.count.at[0].set(3),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(5),
        accepted=bank.accepted.at[0, 0, :3].set(jnp.asarray((True, guarded, guarded))),
        play_routes=routes, touched_card_ids=bank.touched_card_ids.at[0, 1:3, 0].set(2),
        touch_masks=bank.touch_masks.at[0, 0, 1:3, 0].set(jnp.asarray((1, 2), jnp.uint32)),
        touch_strength=bank.touch_strength.at[0, 0, 1:3, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, 0, 1:3, 0].set(
            provenance.card_bits(jnp.int32(2))))
    words = jnp.asarray((7, 7, 7, 8, 16, 32, 64, 128, 256, 512), jnp.uint32)
    return state.replace(clues=bank, literal_masks=state.literal_masks.at[0, :10].set(words))


def _project_original_alternative_sources(state):
    """Produce current support and the group's one common source packet.

    Args:
        state: Original supplied records, separate from all produced answers.

    Returns:
        Scope, support, fixed sources, possible lanes, shared packet and feasibility.
    """
    # These are the original physical capacities. Both current concealed hands
    # enter one ordinary calculation; original public words remain immutable.
    cards = jnp.arange(10, dtype=jnp.int32)
    counts = jnp.asarray((2, 2, 2, 1, 1, 1, 1, 1, 1, 1) + (0,) * 15, jnp.int32)
    base = knowledge._base_facts(state, jnp.asarray(((0,),), jnp.int32))
    raw = base.raw[0, 0]
    scope = scope_records.ScopeInputs(
        cards, state.revealed_identities[0], raw, state.literal_masks[0, :10],
        base.positive[0, 0], base.strong[0, 0], base.dependencies[0, 0],
        jnp.ones(10, jnp.bool_), cards >= 5, counts, jnp.uint32(0),
        jnp.uint32(1082401), provenance.card_bits(cards))
    support, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, state.clues, 0, 0, scope)
    routes, saves, focus, _ = scope_records.group_at(state.clues, 0, 0, 0)
    local = scope_records.views(routes, saves, focus, support, proof, scope)
    _, _, _, reserved, dependencies = scope_records.project_clues(
        support, proof, sources, state.clues, 0, 0, scope, include_guarantees=True)
    physical = matching.support(support, scope.hidden, scope.capacity)
    return scope, support, sources, local.possible, reserved, dependencies, physical.feasible


@pytest.mark.jax
@pytest.mark.parametrize("scenario,omit_guard,coherent", (
    ("alternatives", False, True), ("reopened", False, False), ("reopened", True, True)))
def test_original_alternative_sources_rebuild_without_borrowing_failed_support(
        scenario, omit_guard, coherent):
    """Retain the alternatives and two original retraction controls.

    Args:
        scenario: Original alternative group or contradictory own restriction.
        omit_guard: Retract original2's supplied contradictory records when true.
        coherent: Whether the current native component has nonempty support.
    """
    # Reopened controls start from a real failed current producer answer. Its
    # empty word and absent shared packet cannot become the fresh answer cache.
    failed = _project_original_alternative_sources(
        _original_alternative_source_state("reopened", False))
    assert not bool(failed[-1]) and int(failed[1][2]) == 0
    assert int(failed[4]) == 0
    state = _original_alternative_source_state(scenario, omit_guard)
    scope, support, sources, possible, reserved, dependencies, feasible = (
        _project_original_alternative_sources(state))
    assert state.literal_masks[0, :10].tolist() == [7, 7, 7, 8, 16, 32, 64, 128, 256, 512]
    assert state.clues.play_routes.stage_identity_masks[0, 0, 0, :2, 0].tolist() == [1, 2]
    assert state.clues.play_routes.candidate_ids[0, 0, 0, :2, 0, :2].tolist() == [[0, 1], [0, 1]]
    assert state.clues.touch_masks[0, 0, 1:3, 0].tolist() == [1, 2]
    assert state.clues.touch_dependencies[0, 0, 1:3, 0].tolist() == [[4, 0], [4, 0]]
    assert bool(feasible) is coherent
    assert possible[:2].tolist() == [coherent, coherent]
    assert sources.masks[:2].tolist() == [0, 0]
    assert int(reserved) == (32 if coherent else 0)
    assert int(reserved) & 3 == 0
    if coherent:
        # Yellow1 is common to these meanings; Red1 and Red2 remain competing
        # original supplier identities, rather than simultaneous requirements.
        assert dependencies[5].tolist() == [35, 0]
        assert not bool(provenance.intersects(dependencies[5], scope.bits[2]))
        assert int(support[2]) != 0
        assert int(failed[1][2]) == 0
