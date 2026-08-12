"""Bounded physical-CSP characterization through durable HSM workflows."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, replace

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.replay.archive import ArchiveReplay
from obl.obl_train.conventions.h_group.replay.state import GroundedRepair
from obl.obl_train.conventions.h_group import runtime as h_group_runtime
from tests.obl.obl_train.conventions.h_group.physical_csp_oracle import (
    CardinalityRelation,
    KnowledgeQuery,
    PhysicalCSPCase,
    SignedRestriction,
    enumerate_feasible_assignments,
    evaluate_query,
    supported_identities,
)
from tests.obl.obl_train.conventions.h_group.replay_fixtures import (
    ReplayScenarioBuilder as JAXMARLHSMAdapter,
)


@dataclass(frozen=True)
class SelectedActionOracleCase:
    """Valid training-workflow input paired with one tiny physical oracle.

    Attributes:
        physical: Action-conditioned bounded physical feasibility problem. Its
            domains may include the selected action's required identity set in
            addition to evidence supplied through `repairs`.
        visible_identities: Initial identities visible to the acting observer.
        target_identities: Initial identities in the observer's hidden hand.
        repairs: Stable Card IDs paired with grounded local identity domains.
        expected_follow: Expected selected-action Follow classification.
        expected_violation: Expected selected-action Violation classification.
    """

    physical: PhysicalCSPCase
    visible_identities: tuple[int, ...]
    target_identities: tuple[int, ...]
    repairs: tuple[tuple[int, tuple[int, ...]], ...]
    expected_follow: bool
    expected_violation: bool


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
            name="unsatisfiable-playable-focus",
            identity_copy_counts=(0, 2),
            cell_domains=((0,),),
            expected_assignments=(),
            expected_supported_identities=((),),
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
            name="matching-removes-focus-edge",
            # The selected Play conditions the focus to playable identity 0;
            # the second grounded card already consumes its only remaining copy.
            identity_copy_counts=(1,),
            cell_domains=((0,), (0,)),
            expected_assignments=(),
            expected_supported_identities=((), ()),
            queries=(
                KnowledgeQuery(cell=0, identities=(0,), possible=False, known=False),
            ),
        ),
        visible_identities=(0, 0, 10, 11, 12),
        target_identities=(5, 6, 7, 0, 4),
        repairs=((9, (0, 4)), (8, (0,))),
        expected_follow=False,
        expected_violation=True,
    ),
    SelectedActionOracleCase(
        physical=PhysicalCSPCase(
            name="named-set-minimum-and-maximum",
            # Keep the base multiplicity deliberately loose so this explicit
            # relation independently models production's one-copy rank-five row.
            identity_copy_counts=(3, 2, 2, 2, 2),
            cell_domains=((0, 4), (4,)),
            cardinalities=(
                CardinalityRelation(
                    cells=(0, 1),
                    identities=(4,),
                    minimum=1,
                    maximum=1,
                ),
            ),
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
        # Restricting the search to the unplaced suffix preserves every identity
        # already fixed in the requested initial-deal prefix.
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    return [divmod(identity, 5) for identity in deck]


def _assert_oracle_case(case: PhysicalCSPCase) -> None:
    """Assert literal worlds, support, and knowledge for one bounded case."""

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


def test_selected_action_inputs_retain_literal_oracle_results() -> None:
    """Every workflow case has independently enumerated worlds and queries."""

    for workflow_case in SELECTED_ACTION_CASES:
        _assert_oracle_case(workflow_case.physical)
    assert all(
        len(workflow_case.physical.cell_domains) <= 3
        for workflow_case in SELECTED_ACTION_CASES
    )


def test_global_constraint_cases_remove_a_locally_plausible_focus_edge() -> None:
    """Global-constraint fixtures distinguish local from exact support."""

    discriminating_case_names = {
        "duplicate-copy-correlation-at-focus",
        "matching-removes-focus-edge",
        "named-set-minimum-and-maximum",
    }
    cases = {
        workflow_case.physical.name: workflow_case.physical
        for workflow_case in SELECTED_ACTION_CASES
        if workflow_case.physical.name in discriminating_case_names
    }

    assert cases.keys() == discriminating_case_names
    for case in cases.values():
        assignments = enumerate_feasible_assignments(case)
        assert supported_identities(case, assignments)[0] != case.cell_domains[0]

    cardinality_case = cases["named-set-minimum-and-maximum"]
    assert enumerate_feasible_assignments(
        replace(cardinality_case, cardinalities=())
    ) != cardinality_case.expected_assignments


def test_unsatisfiable_oracle_case_has_a_selected_action_outcome() -> None:
    """Empty action-conditioned feasibility reaches the training workflow."""

    unsatisfiable_cases = [
        workflow_case
        for workflow_case in SELECTED_ACTION_CASES
        if not workflow_case.physical.expected_assignments
    ]

    assert unsatisfiable_cases
    assert all(not case.expected_follow for case in unsatisfiable_cases)
    assert all(case.expected_violation for case in unsatisfiable_cases)
    assert any(
        len(case.physical.cell_domains) > 1
        and all(case.physical.cell_domains)
        for case in unsatisfiable_cases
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

    _assert_oracle_case(case.physical)

    implementation = ArchiveReplay()
    adapter = JAXMARLHSMAdapter(implementation)
    history = adapter.initialize_history(
        generation_id=189,
        deck_order=_standard_deck_with_initial_identities(
            case.visible_identities + case.target_identities
        ),
        num_players=2,
        source_id=f"physical-csp-oracle:{case.physical.name}",
    )
    # Canonical Action ID 10 is the ordinary red clue. Its public touch geometry
    # supplies positive restrictions to touched cards and negative restrictions
    # to untouched cards without any production-only oracle hook.
    history = adapter.record_action(history, action_id=10)
    for card_id, domain in case.repairs:
        # Identity values are bit positions in the production Candidate Identity
        # Mask, so summing distinct powers of two encodes the oracle domain.
        history = adapter.admit_grounded_repair(
            history,
            GroundedRepair(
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
    outcome = h_group_runtime.evaluate_h_group_selected_action(
        h_group_runtime.HGroupLaneState(archive=history.archive),
        selected_action_id=jnp.asarray(9, dtype=jnp.int8),
        num_players=2,
    )

    assert bool(outcome.follows) is case.expected_follow
    assert bool(outcome.violates) is case.expected_violation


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
