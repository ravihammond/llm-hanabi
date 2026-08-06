"""Bounded physical-CSP characterization through durable HSM workflows."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from tests.obl.obl_train.conventions.h_group.physical_csp_oracle import (
    CardinalityRelation,
    KnowledgeQuery,
    PhysicalCSPCase,
    SignedRestriction,
    enumerate_feasible_assignments,
    evaluate_query,
    supported_identities,
)


@dataclass(frozen=True)
class SelectedActionOracleCase:
    """Valid training-workflow input paired with one tiny physical oracle."""

    physical: PhysicalCSPCase
    visible_identities: tuple[int, ...]
    target_identities: tuple[int, ...]
    repairs: tuple[tuple[int, tuple[int, ...]], ...]
    expected_follow: bool
    expected_violation: bool


UNSATISFIABLE_SELF_CHECK = PhysicalCSPCase(
    name="globally-unsatisfiable-matching",
    identity_copy_counts=(1,),
    cell_domains=((0,), (0,)),
    expected_assignments=(),
    expected_supported_identities=((), ()),
    queries=(
        KnowledgeQuery(cell=0, identities=(0,), possible=False, known=False),
    ),
)


SELECTED_ACTION_CASES = (
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="ambiguous-playable-focus",
            identity_copy_counts=(3, 2, 2, 2, 1),
            cell_domains=((0, 4),),
            expected_assignments=((0,), (4,)),
            expected_supported_identities=((0, 4),),
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=True, known=False),
            ),
        ),
        visible_identities=(10, 11, 12, 13, 14),
        target_identities=(5, 6, 7, 8, 0),
        repairs=((9, (0, 4)),),
        expected_follow=False,
        expected_violation=True,
    ),
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="exhausted-rank-five-edge",
            identity_copy_counts=(3, 2, 2, 2, 0),
            cell_domains=((0, 4),),
            expected_assignments=((0,),),
            expected_supported_identities=((0,),),
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=True, known=True),
                KnowledgeQuery(cell=0, identities=(4,), possible=False, known=False),
            ),
        ),
        visible_identities=(4, 10, 11, 12, 13),
        target_identities=(5, 6, 7, 8, 0),
        repairs=((9, (0, 4)),),
        expected_follow=True,
        expected_violation=False,
    ),
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="exhausted-playable-edge",
            identity_copy_counts=(0, 2),
            cell_domains=((0, 1),),
            expected_assignments=((1,),),
            expected_supported_identities=((1,),),
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=False, known=False),
            ),
        ),
        visible_identities=(0, 0, 0, 10, 11),
        target_identities=(5, 6, 7, 8, 1),
        repairs=((9, (0, 1)),),
        expected_follow=False,
        expected_violation=True,
    ),
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="duplicate-copy-correlation-at-focus",
            identity_copy_counts=(3, 2, 2, 2, 1),
            cell_domains=((0, 4), (0, 4)),
            expected_assignments=((0, 0), (0, 4), (4, 0)),
            expected_supported_identities=((0, 4), (0, 4)),
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=True, known=False),
            ),
        ),
        visible_identities=(10, 11, 12, 13, 14),
        target_identities=(5, 6, 7, 4, 0),
        repairs=((9, (0, 4)), (8, (0, 4))),
        expected_follow=False,
        expected_violation=True,
    ),
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="matching-removes-focus-edge",
            identity_copy_counts=(3, 2, 2, 2, 1),
            cell_domains=((0, 4), (4,)),
            expected_assignments=((0, 4),),
            expected_supported_identities=((0,), (4,)),
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=True, known=True),
                KnowledgeQuery(cell=0, identities=(4,), possible=False, known=False),
            ),
        ),
        visible_identities=(10, 11, 12, 13, 14),
        target_identities=(5, 6, 7, 4, 0),
        repairs=((9, (0, 4)), (8, (4,))),
        expected_follow=True,
        expected_violation=False,
    ),
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="named-set-minimum-and-maximum",
            identity_copy_counts=(1, 2),
            cell_domains=((0, 1), (0, 1), (0, 1)),
            cardinalities=(
                CardinalityRelation(
                    cells=(0, 1, 2),
                    identities=(0,),
                    minimum=1,
                    maximum=1,
                ),
            ),
            expected_assignments=((0, 1, 1), (1, 0, 1), (1, 1, 0)),
            expected_supported_identities=((0, 1), (0, 1), (0, 1)),
            exact_copy_usage=True,
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=True, known=False),
            ),
        ),
        visible_identities=(0, 0, 10, 11, 12),
        target_identities=(5, 6, 1, 1, 0),
        repairs=((9, (0, 1)), (8, (0, 1)), (7, (0, 1))),
        expected_follow=False,
        expected_violation=True,
    ),
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="signed-clue-restrictions",
            identity_copy_counts=(3, 0, 0, 0, 0, 3),
            cell_domains=((0, 5), (0, 5)),
            restrictions=(
                SignedRestriction(cell=0, identities=(0,), positive=True),
                SignedRestriction(cell=1, identities=(0,), positive=False),
            ),
            expected_assignments=((0, 5),),
            expected_supported_identities=((0,), (5,)),
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=True, known=True),
            ),
        ),
        visible_identities=(10, 11, 12, 13, 14),
        target_identities=(6, 7, 8, 5, 0),
        repairs=((9, (0, 5)), (8, (0, 5))),
        expected_follow=True,
        expected_violation=False,
    ),
)


def _standard_deck_with_initial_identities(
    identities: tuple[int, ...],
) -> list[tuple[int, int]]:
    """Build a standard physical Deck Order with one requested initial deal."""

    deck = [
        color * 5 + rank
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]
    for destination, identity in enumerate(identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    return [divmod(identity, 5) for identity in deck]


def test_unsatisfiable_oracle_queries_are_not_vacuously_known() -> None:
    """Empty physical feasibility has no supported, possible, or known value."""

    assignments = enumerate_feasible_assignments(UNSATISFIABLE_SELF_CHECK)
    assert assignments == ()
    assert supported_identities(UNSATISFIABLE_SELF_CHECK, assignments) == ((), ())
    assert evaluate_query(
        assignments,
        UNSATISFIABLE_SELF_CHECK.queries[0],
    ) == (False, False)


def test_selected_action_inputs_retain_literal_oracle_results() -> None:
    """Every workflow case has independently enumerated worlds and queries."""

    for workflow_case in SELECTED_ACTION_CASES:
        case = workflow_case.physical
        assignments = enumerate_feasible_assignments(case)
        assert assignments == case.expected_assignments
        assert supported_identities(case, assignments) == (
            case.expected_supported_identities
        )
        for query in case.queries:
            assert evaluate_query(assignments, query) == (
                query.possible,
                query.known,
            )
    assert all(
        len(workflow_case.physical.cell_domains) <= 3
        for workflow_case in SELECTED_ACTION_CASES
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    "case",
    SELECTED_ACTION_CASES,
    ids=lambda case: case.physical.name,
)
def test_selected_action_training_matches_bounded_physical_oracle(
    case: SelectedActionOracleCase,
) -> None:
    """Training Follow/Violation observes exact globally supported identities."""

    assignments = enumerate_feasible_assignments(case.physical)
    assert assignments == case.physical.expected_assignments
    for query in case.physical.queries:
        assert evaluate_query(assignments, query) == (query.possible, query.known)

    adapter = h_group.JAXMARLHSMAdapter()
    history = adapter.initialize_history(
        generation_id=189,
        deck_order=_standard_deck_with_initial_identities(
            case.visible_identities + case.target_identities
        ),
        num_players=2,
        source_id=f"physical-csp-oracle:{case.physical.name}",
    )
    history = adapter.record_action(history, action_id=10)
    for card_id, domain in case.repairs:
        history = adapter.admit_grounded_repair(
            history,
            h_group.GroundedRepair(
                generation_id=jnp.asarray(189, dtype=jnp.uint32),
                available_from_boundary=jnp.asarray(1, dtype=jnp.int16),
                card_id=jnp.asarray(card_id, dtype=jnp.int8),
                allowed_identity_mask=jnp.asarray(
                    sum(1 << identity for identity in domain),
                    dtype=jnp.uint32,
                ),
                excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
            ),
        )
    legal = jnp.zeros((21,), dtype=jnp.bool_).at[9].set(True)

    outcome = adapter.evaluate_selected_action(
        history,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
        selected_action_id=9,
    )

    assert bool(outcome.success_valid)
    assert not bool(outcome.failure_valid)
    assert bool(outcome.success.final_follow) is case.expected_follow
    assert bool(outcome.success.final_violation) is case.expected_violation


@pytest.mark.jax
def test_installed_profiler_beliefs_match_bounded_physical_oracle() -> None:
    """The installed command publishes exactly globally supported identities."""

    # Game Seed 0 has a separately fixed five-player initial layout. Alice's
    # four hidden cards are excluded while the other sixteen dealt cards are
    # observer-visible inputs to this test-owned physical enumeration.
    initial_deal = (
        17,
        14,
        13,
        10,
        6,
        2,
        20,
        10,
        3,
        18,
        17,
        16,
        5,
        21,
        7,
        22,
        8,
        3,
        12,
        22,
    )
    standard_copies = tuple(
        copies
        for _color in range(5)
        for copies in (3, 2, 2, 2, 1)
    )
    visible_counts = tuple(
        initial_deal[4:].count(identity) for identity in range(25)
    )
    remaining = tuple(
        copies - visible
        for copies, visible in zip(standard_copies, visible_counts, strict=True)
    )
    local_domain = tuple(
        identity for identity, copies in enumerate(remaining) if copies > 0
    )
    oracle_case = PhysicalCSPCase(
        name="game-seed-zero-alice-boundary-zero",
        identity_copy_counts=remaining,
        cell_domains=(local_domain,) * 4,
        expected_assignments=(),
    )
    assignments = enumerate_feasible_assignments(oracle_case)
    expected_beliefs = supported_identities(oracle_case, assignments)

    completed = subprocess.run(
        (
            "uv",
            "run",
            "hsm-profiler",
            "--run-seed",
            "0",
            "--game-index",
            "0",
            "--num-players",
            "5",
            "--replay-boundary",
            "0",
            "--preset-actions",
            "",
            "--timeout-seconds",
            "300",
        ),
        check=False,
        capture_output=True,
        text=True,
        timeout=310,
    )

    assert completed.returncode == 0, completed.stderr
    alice = completed.stdout.split("Hand: Alice", 1)[1].split("Hand:", 1)[0]
    rendered_beliefs = re.findall(r"^  Belief: (.+)$", alice, re.MULTILINE)
    color_ids = {color: index for index, color in enumerate("RYGWB")}
    observed_beliefs = tuple(
        tuple(
            color_ids[identity[0]] * 5 + int(identity[1]) - 1
            for identity in rendered.split(",")
        )
        for rendered in rendered_beliefs
    )

    assert len(observed_beliefs) == 4
    assert observed_beliefs == expected_beliefs
    assert "ACTIONS" in completed.stdout
    assert "✓ FOLLOWS" in completed.stdout or "✗ VIOLATES" in completed.stdout
