"""Exact solver tests over compiled production HSM programs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
import pytest

from obl.obl_train import hsm
from obl.obl_train.hsm.solver import (
    GuardStatus,
    enforce_copy_feasibility,
    empty_knowledge_query_cache,
    initialize_solver_state,
    narrow_decision,
    query_cache_lookup,
    query_cache_store,
    solve_knowledge_frame,
    solve_knowledge_queries,
    validate_query_dependencies,
    verify_candidate,
)


def _three_card_program():
    manifest = hsm.generate_capacity_manifest(2)
    program = hsm.empty_constraint_program(manifest)
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(3, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:3].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:3].set(0),
        card_id=program.identity_restrictions.card_id.at[:3].set(
            jnp.asarray((0, 1, 2), dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :3
        ].set(jnp.asarray((1, 3, 3), dtype=jnp.uint32)),
    )
    return program.replace(identity_restrictions=restrictions)


def test_exact_upper_cardinality_forces_non_membership() -> None:
    """A saturated upper bound removes membership from every other card."""

    program = _three_card_program()
    cardinalities = program.cardinalities.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.cardinalities.valid.at[0].set(True),
        frame_id=program.cardinalities.frame_id.at[0].set(0),
        member_count=program.cardinalities.member_count.at[0].set(3),
        member_card_ids=program.cardinalities.member_card_ids.at[0, :3].set(
            jnp.asarray((0, 1, 2), dtype=jnp.int32)
        ),
        minimum_count=program.cardinalities.minimum_count.at[0].set(0),
        maximum_count=program.cardinalities.maximum_count.at[0].set(1),
        identity_mask=program.cardinalities.identity_mask.at[0].set(1),
    )

    solution = solve_knowledge_frame(
        program.replace(cardinalities=cardinalities),
        jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(solution.satisfiable)
    assert solution.identity_domains[:3].tolist() == [1, 2, 2]


def test_decision_narrowing_restores_by_explicit_state_threading() -> None:
    """Sibling search nodes retain independent monotone domains and guards."""

    program = hsm.empty_constraint_program(hsm.generate_capacity_manifest(2))
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(2),
    )
    program = program.replace(decisions=decisions, guards=guards)
    state = initialize_solver_state(program)

    true_child = narrow_decision(state, program, jnp.asarray(0), jnp.asarray(2))
    false_child = narrow_decision(state, program, jnp.asarray(0), jnp.asarray(1))

    assert int(state.decision_domains[0]) == 3
    assert int(state.guard_status[0]) == GuardStatus.UNRESOLVED
    assert int(true_child.decision_domains[0]) == 2
    assert int(true_child.guard_status[0]) == GuardStatus.TRUE
    assert int(false_child.decision_domains[0]) == 1
    assert int(false_child.guard_status[0]) == GuardStatus.IMPOSSIBLE


@pytest.mark.parametrize(
    ("query_kind", "expected_domain"),
    (
        (hsm.KnowledgeQueryKind.POSSIBLE, 2),
        (hsm.KnowledgeQueryKind.KNOWN, 1),
    ),
)
def test_exact_query_uses_complete_relational_frame(
    query_kind: hsm.KnowledgeQueryKind, expected_domain: int
) -> None:
    """POSSIBLE and KNOWN use assumptions against the complete joint frame."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[2].set(False),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(3),
    )
    cardinalities = program.cardinalities.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.cardinalities.valid.at[0].set(True),
        frame_id=program.cardinalities.frame_id.at[0].set(0),
        member_count=program.cardinalities.member_count.at[0].set(2),
        member_card_ids=program.cardinalities.member_card_ids.at[0, :2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        minimum_count=program.cardinalities.minimum_count.at[0].set(1),
        maximum_count=program.cardinalities.maximum_count.at[0].set(1),
        identity_mask=program.cardinalities.identity_mask.at[0].set(1),
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[0].set(True),
        kind=program.knowledge_queries.kind.at[0].set(query_kind),
        frame_id=program.knowledge_queries.frame_id.at[0].set(0),
        card_id=program.knowledge_queries.card_id.at[0].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[0].set(1),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        cardinalities=cardinalities,
        decisions=decisions,
        knowledge_queries=queries,
    )

    state = solve_knowledge_queries(program, initialize_solver_state(program))

    assert bool(state.consistent)
    assert int(state.decision_domains[0]) == expected_domain


def test_exact_query_rejects_a_conflicting_singleton_result() -> None:
    """Required exact work cannot trust a pre-narrowed incorrect answer."""

    program = _three_card_program()
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[0].set(True),
        kind=program.knowledge_queries.kind.at[0].set(hsm.KnowledgeQueryKind.POSSIBLE),
        frame_id=program.knowledge_queries.frame_id.at[0].set(0),
        card_id=program.knowledge_queries.card_id.at[0].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[0].set(1),
    )
    program = program.replace(decisions=decisions, knowledge_queries=queries)
    incorrect_state = narrow_decision(
        initialize_solver_state(program),
        program,
        jnp.asarray(0),
        jnp.asarray(1),
    )

    solved = solve_knowledge_queries(program, incorrect_state)
    solution = solve_knowledge_frame(program, jnp.asarray(0), solved)

    assert not bool(solved.consistent)
    assert not bool(solution.satisfiable)


def test_copy_filter_detects_a_hall_set_missed_by_scalar_counts() -> None:
    """Two singleton-capacity identities reserved by two cards leave a third."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :3
        ].set(
            jnp.asarray(
                ((1 << 4) | (1 << 9), (1 << 4) | (1 << 9), 1 | (1 << 4) | (1 << 9)),
                dtype=jnp.uint32,
            )
        )
    )

    solution = solve_knowledge_frame(
        program.replace(identity_restrictions=restrictions),
        jnp.asarray(0, dtype=jnp.int32),
    )

    assert bool(solution.satisfiable)
    assert solution.identity_domains[:3].tolist() == [528, 528, 1]


def test_query_dependency_cycle_is_an_invariant_defect() -> None:
    """Mutually guarded exact queries cannot silently remain unresolved."""

    program = hsm.empty_constraint_program(hsm.generate_capacity_manifest(2))
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(
            jnp.asarray((1, 0), dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(2),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[:2].set(True),
        kind=program.knowledge_queries.kind.at[:2].set(hsm.KnowledgeQueryKind.POSSIBLE),
        frame_id=program.knowledge_queries.frame_id.at[:2].set(0),
        card_id=program.knowledge_queries.card_id.at[:2].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        guard_id=program.knowledge_queries.guard_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        identity_mask=program.knowledge_queries.identity_mask.at[:2].set(1),
    )

    with pytest.raises(ValueError, match="query dependency cycle"):
        validate_query_dependencies(
            program.replace(
                decisions=decisions, guards=guards, knowledge_queries=queries
            )
        )


def test_query_dependency_cycle_through_frame_constraints_is_a_defect() -> None:
    """Query cycles mediated by guarded frame restrictions are rejected."""

    program = hsm.empty_constraint_program(hsm.generate_capacity_manifest(2))
    decisions = program.decisions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.decisions.valid.at[:2].set(True),
        domain_size=program.decisions.domain_size.at[:2].set(2),
        domain_mask=program.decisions.domain_mask.at[:2].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.guards.valid.at[:2].set(True),
        decision_id=program.guards.decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        allowed_value_mask=program.guards.allowed_value_mask.at[:2].set(2),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[:2].set(True),
        kind=program.knowledge_queries.kind.at[:2].set(hsm.KnowledgeQueryKind.POSSIBLE),
        frame_id=program.knowledge_queries.frame_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        card_id=program.knowledge_queries.card_id.at[:2].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        identity_mask=program.knowledge_queries.identity_mask.at[:2].set(1),
    )
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[:2].set(True),
        frame_id=program.identity_restrictions.frame_id.at[:2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        card_id=program.identity_restrictions.card_id.at[:2].set(0),
        guard_id=program.identity_restrictions.guard_id.at[:2].set(
            jnp.asarray((1, 0), dtype=jnp.int32)
        ),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(1),
    )

    with pytest.raises(ValueError, match="query dependency cycle"):
        validate_query_dependencies(
            program.replace(
                decisions=decisions,
                guards=guards,
                knowledge_queries=queries,
                identity_restrictions=restrictions,
            )
        )


def test_candidate_verification_independently_rechecks_joint_constraints() -> None:
    """A completed assignment is checked against raw cardinality rows."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        count=jnp.asarray(2, dtype=jnp.int32),
        valid=program.identity_restrictions.valid.at[2].set(False),
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            :2
        ].set(3),
    )
    cardinalities = program.cardinalities.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.cardinalities.valid.at[0].set(True),
        frame_id=program.cardinalities.frame_id.at[0].set(0),
        member_count=program.cardinalities.member_count.at[0].set(2),
        member_card_ids=program.cardinalities.member_card_ids.at[0, :2].set(
            jnp.asarray((0, 1), dtype=jnp.int32)
        ),
        minimum_count=program.cardinalities.minimum_count.at[0].set(1),
        maximum_count=program.cardinalities.maximum_count.at[0].set(1),
        identity_mask=program.cardinalities.identity_mask.at[0].set(1),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        cardinalities=cardinalities,
    )
    satisfying = (
        jnp.full((50,), -1, dtype=jnp.int8)
        .at[:2]
        .set(jnp.asarray((0, 1), dtype=jnp.int8))
    )
    violating = satisfying.at[1].set(0)

    assert bool(verify_candidate(program, jnp.asarray(0, dtype=jnp.int32), satisfying))
    assert not bool(
        verify_candidate(program, jnp.asarray(0, dtype=jnp.int32), violating)
    )


def test_candidate_verification_rejects_an_incorrect_query_answer() -> None:
    """Candidate verification independently rechecks exact query decisions."""

    program = _three_card_program()
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    queries = program.knowledge_queries.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.knowledge_queries.valid.at[0].set(True),
        kind=program.knowledge_queries.kind.at[0].set(hsm.KnowledgeQueryKind.POSSIBLE),
        frame_id=program.knowledge_queries.frame_id.at[0].set(0),
        card_id=program.knowledge_queries.card_id.at[0].set(0),
        result_decision_id=program.knowledge_queries.result_decision_id.at[0].set(0),
        identity_mask=program.knowledge_queries.identity_mask.at[0].set(1),
    )
    program = program.replace(decisions=decisions, knowledge_queries=queries)
    incorrect_state = narrow_decision(
        initialize_solver_state(program),
        program,
        jnp.asarray(0),
        jnp.asarray(1),
    )
    candidate = (
        jnp.full((50,), -1, dtype=jnp.int8)
        .at[:3]
        .set(jnp.asarray((0, 1, 1), dtype=jnp.int8))
    )
    correct_state = solve_knowledge_queries(program, initialize_solver_state(program))

    assert not bool(
        verify_candidate(
            program,
            jnp.asarray(0, dtype=jnp.int32),
            candidate,
            incorrect_state,
        )
    )
    assert bool(
        verify_candidate(
            program,
            jnp.asarray(0, dtype=jnp.int32),
            candidate,
            correct_state,
        )
    )


def test_copy_solver_composes_with_jit_vmap_scan_and_while_loop() -> None:
    """Real exact copy control flow remains transform-safe and fixed-shape."""

    domains = (
        jnp.zeros((50,), dtype=jnp.uint32)
        .at[:3]
        .set(jnp.asarray((528, 528, 529), dtype=jnp.uint32))
    )
    valid = jnp.zeros((50,), dtype=jnp.bool_).at[:3].set(True)

    def solve(candidate_domains):
        return enforce_copy_feasibility(candidate_domains, valid).identity_domains

    eager = solve(domains)
    compiled = jax.jit(solve)(domains)
    batched = jax.vmap(solve)(jnp.stack((domains, domains)))
    _, scanned = lax.scan(
        lambda carry, item: (carry, solve(item)),
        jnp.asarray(0, dtype=jnp.int8),
        jnp.stack((domains, domains)),
    )
    _, looped = lax.while_loop(
        lambda state: state[0] < 1,
        lambda state: (state[0] + 1, solve(domains)),
        (jnp.asarray(0, dtype=jnp.int8), jnp.zeros_like(domains)),
    )

    assert eager[:3].tolist() == [528, 528, 1]
    assert jnp.array_equal(compiled, eager)
    assert jnp.array_equal(batched[0], eager)
    assert jnp.array_equal(scanned[1], eager)
    assert jnp.array_equal(looped, eager)


def test_typed_identity_relation_applies_only_when_guard_is_true() -> None:
    """Resolved Play relations narrow identity; unresolved guards infer nothing."""

    program = _three_card_program()
    restrictions = program.identity_restrictions.replace(
        allowed_identity_mask=program.identity_restrictions.allowed_identity_mask.at[
            0
        ].set(3)
    )
    decisions = program.decisions.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.decisions.valid.at[0].set(True),
        domain_size=program.decisions.domain_size.at[0].set(2),
        domain_mask=program.decisions.domain_mask.at[0].set(3),
    )
    guards = program.guards.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.guards.valid.at[0].set(True),
        decision_id=program.guards.decision_id.at[0].set(0),
        allowed_value_mask=program.guards.allowed_value_mask.at[0].set(2),
    )
    connections = program.play_connections.replace(
        count=jnp.asarray(1, dtype=jnp.int32),
        valid=program.play_connections.valid.at[0].set(True),
        focus_card_id=program.play_connections.focus_card_id.at[0].set(0),
        guard_id=program.play_connections.guard_id.at[0].set(0),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[0].set(1),
    )
    program = program.replace(
        identity_restrictions=restrictions,
        decisions=decisions,
        guards=guards,
        play_connections=connections,
    )
    unresolved = initialize_solver_state(program)
    active = narrow_decision(unresolved, program, jnp.asarray(0), jnp.asarray(2))

    unresolved_solution = solve_knowledge_frame(program, jnp.asarray(0), unresolved)
    active_solution = solve_knowledge_frame(program, jnp.asarray(0), active)

    assert int(unresolved_solution.identity_domains[0]) == 3
    assert int(active_solution.identity_domains[0]) == 1


def test_query_cache_uses_exact_keys_and_full_cache_falls_back() -> None:
    """Cache collisions and capacity never substitute an inexact answer."""

    program = hsm.empty_constraint_program(hsm.generate_capacity_manifest(2))
    state = initialize_solver_state(program)
    cache = empty_knowledge_query_cache(program, capacity=1)
    cache = query_cache_store(
        cache,
        kind=jnp.asarray(hsm.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        answer=jnp.asarray(True),
    )

    exact_hit, exact_answer = query_cache_lookup(
        cache,
        kind=jnp.asarray(hsm.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
    )
    different_context = state.decision_domains.at[0].set(1)
    context_hit, _ = query_cache_lookup(
        cache,
        kind=jnp.asarray(hsm.KnowledgeQueryKind.POSSIBLE, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=different_context,
    )
    full_cache = query_cache_store(
        cache,
        kind=jnp.asarray(hsm.KnowledgeQueryKind.KNOWN, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
        answer=jnp.asarray(False),
    )
    full_hit, _ = query_cache_lookup(
        full_cache,
        kind=jnp.asarray(hsm.KnowledgeQueryKind.KNOWN, dtype=jnp.uint8),
        frame_id=jnp.asarray(3, dtype=jnp.int32),
        card_id=jnp.asarray(4, dtype=jnp.int32),
        identity_mask=jnp.asarray(8, dtype=jnp.uint32),
        decision_domains=state.decision_domains,
    )

    assert bool(exact_hit) and bool(exact_answer)
    assert not bool(context_hit)
    assert not bool(full_hit)
