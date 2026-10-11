"""Keep complete proof results separate from optional notes and observations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import grouped_query_cache
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import batching
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import query_frames
from tests.src.rl.conventions.h_group import test_grouped_omission_reuse as cases
from tests.src.rl.conventions.h_group import test_redundancy_projection as projection_cases


def _owner_phase_inputs():
    """Prepare two games whose first-card meanings deliberately disagree.

    Returns:
        Original banks, both owner frames, witnesses and physical facts.
    """
    # The first card can literally be R1 or R2, beside a fixed R1. Only the
    # first game's retained Play says R2; its neighbour retains both possibilities.
    case = projection_cases._Case(
        "owner-phases", domains=(3, 1, 4), records=((0, 2, "play"),),
    )
    # Both R1 and R2 fit beside the fixed R1; every other card is fixed. Supply
    # that known literal proof so setup does not compile another exact solver.
    literal = copy_grounding.GroundedDomains(
        jnp.asarray([[[[3, 1, 4, 8, 16, 0, 0, 0, 0, 0],
                       [3, 1, 4, 8, 16, 32, 64, 128, 256, 512]]]], jnp.uint32),
        jnp.ones((1, 1, 2), jnp.bool_),
        jnp.asarray([[[[0, 0, 2, 3, 4, -1, -1, -1, -1, -1],
                       [0, 0, 2, 3, 4, 5, 6, 7, 8, 9]]]], jnp.int8),
    )
    inputs = projection_cases._projection_inputs(case, literal=literal)
    inputs = jax.tree.map(lambda value: jnp.concatenate((value, value)), inputs)
    state = inputs[0].replace(
        route_variant_bits=inputs[0].route_variant_bits.at[1].set(0),
    )
    return (state, *inputs[1:])


def _query_owner_phases(state, grid, literal, physical, unreachable):
    """Ask own-hand and foreign-hand questions in a common local schedule.

    Args:
        state: One game's retained original meanings.
        grid: The original observer's two semantic owner frames.
        literal: Complete literal support before either question.
        physical: Exact visible card identities.
        unreachable: Publicly unavailable identities.

    Returns:
        Both exact answers, retaining the singleton game axis.
    """
    bank = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))

    def ask(position):
        """Keep both hands for a foreign question and one for the SELF phase.

        Args:
            position: Owner offset shared by every parallel game.

        Returns:
            Complete support and an exact assignment on semantic coordinates.
        """
        # The phase comes from the local schedule, never from game-specific data.
        frame, witness = query_frames.select_query(grid, literal, (0, 0, position))
        return grouped_grounding.repair_query_frame(
            bank, frame, witness, physical, unreachable, position,
            demand=grouped_query_cache.QueryDemand.SELF_SUPPORT,
            self_hand_size=5, self_question=position == 0,
        )

    results = jax.lax.map(ask, jnp.arange(2, dtype=jnp.int32))
    return jax.tree.map(lambda value: value[None], results)


@pytest.mark.jax
def test_shared_owner_phases_keep_each_games_both_hidden_hands():
    """Preserve each game's exact answers through both numerical geometries."""
    inputs = jax.jit(_owner_phase_inputs)()
    operation = jax.jit(lambda *values: batching.map_games(_query_owner_phases, *values))
    result = jax.block_until_ready(operation(*inputs))

    # The foreign phase must keep its five actual cards. The SELF phase has five
    # absent semantic positions; the other game's weaker meaning cannot leak in.
    expected = np.asarray([
        [[2, 1, 4, 8, 16, 0, 0, 0, 0, 0], [2, 1, 4, 8, 16, 32, 64, 128, 256, 512]],
        [[3, 1, 4, 8, 16, 0, 0, 0, 0, 0], [3, 1, 4, 8, 16, 32, 64, 128, 256, 512]],
    ], dtype=np.uint32)
    matching = np.asarray([
        [[1, 0, 2, 3, 4, -1, -1, -1, -1, -1], [1, 0, 2, 3, 4, 5, 6, 7, 8, 9]],
        [[0, 0, 2, 3, 4, -1, -1, -1, -1, -1], [0, 0, 2, 3, 4, 5, 6, 7, 8, 9]],
    ], dtype=np.int32)
    np.testing.assert_array_equal(result.grounding.identity_masks, expected)
    np.testing.assert_array_equal(result.grounding.matching, matching)
    np.testing.assert_array_equal(result.grounding.feasible, True)
    np.testing.assert_array_equal(result.overflow, False)
    reordered = jax.block_until_ready(operation(*jax.tree.map(lambda value: value[::-1], inputs)))
    for observed, original in zip(jax.tree.leaves(reordered), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(observed, original[::-1])


@pytest.mark.jax
@pytest.mark.parametrize(
    ("scenario", "omit_guard", "expected", "overflow"),
    [("alternatives", False, True, False), ("reopened", False, False, False),
     ("reopened", True, True, False), ("overflow", False, False, True)],
)
def test_existence_keeps_original_premises_and_complete_admission(
    scenario, omit_guard, expected, overflow, monkeypatch,
):
    """A yes-or-no query preserves omitted guards and whole-plan capacity.

    Args:
        scenario: Original competing explanations, impossible guard, or low capacity.
        omit_guard: Whether the third card's own claim is removed for this question.
        expected: Independently known complete explanation feasibility.
        overflow: Whether two alternatives exceed the configured one-choice limit.
        monkeypatch: Fixture applying the existing capacity boundary to this test.
    """
    # The two alternatives are possible until a zero guard rejects the third
    # card. Omitting that exact guard reopens the original explanation.
    if overflow:
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
    jax.clear_caches()
    try:
        inputs = jax.jit(lambda: cases._alternative_inputs(scenario))()[:5]

        def ask(state, frame, literal, physical, unreachable):
            """Ask the public query interface about these original facts.

            Args:
                state: The original game's retained explanations.
                frame: Literal observer and owner card geometry.
                literal: Complete literal support before any question.
                physical: The actual visible hand identities.
                unreachable: Publicly unusable identities.

            Returns:
                Complete existence and capacity-overflow answers.
            """
            # Keep the normal and omitted queries on the same original literal
            # premises; do not carry a previous query's failed result forward.
            bank = grouped_grounding.prepare_query_bank(state, jnp.int32(0), jnp.int32(0))
            frame, literal = jax.tree.map(lambda value: value[:, :, :1], (frame, literal))
            return grouped_grounding.repair_query_frame(
                bank, frame, literal, physical, unreachable, 0,
                demand=grouped_query_cache.QueryDemand.EXISTS, self_hand_size=5,
                omitted_card_id=state.hand_card_ids[0, 0, 2] if omit_guard else None,
            )

        feasible, exceeded = jax.block_until_ready(jax.jit(ask)(*inputs))
        assert bool(feasible) is expected
        assert bool(exceeded) is overflow
    finally:
        # The smaller capacity must never leak into the next compiled question.
        jax.clear_caches()


@pytest.mark.jax
@pytest.mark.parametrize("report", (False, True))
def test_owner_question_family_keeps_self_evidence_without_card_notes(report):
    """Retain physical possibilities when a later owner needs only SELF evidence.

    Args:
        report: Whether this query retains the report's admission requirements.
    """
    # The shared owner schedule must support the same intermediate question as
    # the standalone SELF query. A visible useful copy cannot remove physical
    # possibilities, and this phase has no card-note or target-answer consumer.
    kind = grouped_query_cache.OwnerQuestionKind.SELF_SUPPORT
    demand = (grouped_query_cache.QueryDemand.REPORT_OWNER_QUESTIONS if report
              else grouped_query_cache.QueryDemand.OWNER_QUESTIONS)
    inputs = jax.jit(lambda: cases._literal_choice_inputs("visible"))()
    width = inputs[0].hand_card_ids.shape[-1]
    result = jax.block_until_ready(jax.jit(
        lambda *arguments: grouped_grounding.repair_query_frame(
            *arguments, demand=demand,
            question_kind=jnp.int32(kind), self_hand_size=width,
            target_positions=jnp.arange(width, dtype=jnp.int32),
        )
    )(*inputs))

    # Identity five is physically possible beside its visible copy. Only useful
    # support excludes that duplicate; this prerequisite must retain it.
    np.testing.assert_array_equal(result.normal.grounding.identity_masks[:3], [39, 39, 39])
    assert bool(result.normal.grounding.feasible)
    assert bool(result.normal.complete)
    assert not bool(result.normal.overflow)
    np.testing.assert_array_equal(result.normal.focus_masks, 0)
    np.testing.assert_array_equal(result.normal.candidate_bits, 0)
    np.testing.assert_array_equal(result.normal.useful_masks, 0)
    np.testing.assert_array_equal(result.normal.established_live, False)
    if report:
        np.testing.assert_array_equal(result.normal.observation_masks, 0)
    else:
        assert result.normal.observation_masks is None
    assert int(result.omitted.possible) == 0
    assert int(result.omitted.useful) == 0
    assert not bool(result.omitted.overflow)


@pytest.mark.jax
def test_self_support_returns_complete_identities_without_optional_notes():
    """Give the next owner stage its complete premise without unrelated outputs."""
    # The hidden hand still permits Y1, despite the strong visible Y1 supplier.
    result = grouped_grounding.repair_query_frame(
        *cases._literal_choice_inputs("visible"),
        demand=grouped_query_cache.QueryDemand.SELF_SUPPORT,
    )

    # Self support is about physical possibility. Supplier absence and card notes
    # are separate questions, and absent outputs must not look like empty proofs.
    np.testing.assert_array_equal(result.grounding.identity_masks[:3], [39, 39, 39])
    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert result.focus_masks is None
    assert result.candidate_bits is None
    assert result.useful_masks is None
    assert result.observation_masks is None
    assert result.deferred_candidates is None
    assert result.established_live is None


@pytest.mark.jax
def test_first_witness_is_explicitly_distinct_from_complete_support():
    """Mark an early witness as incomplete even though its explanation is valid."""
    # This fixture needs the game engine; ordinary numerical queries do not.
    from tests.src.rl.conventions.h_group import test_finesse_observation_query_modes as observations

    # Two explanations compete for one clue. The first establishes existence but
    # cannot describe all supported cards or agreement across both explanations.
    inputs = observations._ambiguous_inputs()
    result = grouped_grounding.repair_query_frame(
        *inputs, 0, demand=grouped_query_cache.QueryDemand.OWNER_NOTES,
        stop_after_first=True,
    )

    assert bool(result.grounding.feasible)
    assert not bool(result.overflow)
    assert not bool(result.complete)
