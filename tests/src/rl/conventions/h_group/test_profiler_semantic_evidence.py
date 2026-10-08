# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Expose the semantic outcomes already used by the shared classifier."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import game_topology
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import snapshot
from tests.src.rl.conventions.h_group import test_discard_semantics
from tests.src.rl.conventions.h_group import test_finesse_responses
from tests.src.rl.conventions.h_group import (
    finesse_boundary_test_support as test_profiler_finesse,
)
from tests.src.rl.conventions.h_group import focus_test_support as test_profiler_focus
from tests.src.rl.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


@pytest.mark.jax
def test_required_finesse_evidence_preserves_deferred_cards_and_slot_priority() -> None:
    """Keep both required cards while prioritizing the highest current slot."""
    # Give the actor independent white and blue obligations, then exchange
    # their slots so the smaller Stable Card ID becomes the leftmost response.
    authority, state = test_discard_semantics._response_boundary()
    state = test_finesse_responses._add_white_response(
        state, hsm_types.RouteKind.FINESSE
    )
    authority, state = test_profiler_finesse._reorder_current_hand(
        authority, state, 0, (0, 1, 2, 4, 3)
    )
    actions = jnp.asarray([[8, 9]], dtype=jnp.int32)

    # Inspect the actual current HSM rather than inferring duty from note unions.
    profiled = semantic_model.evaluate_actions_profiled(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_),
        game_topology.Topology.standard(2),
    )
    assert profiled.result.follows.tolist() == [[False, True]]
    assert profiled.evidence.required_finesse_card_ids.tolist() == [
        [-1, -1, -1, 4, 3]
    ]
    assert profiled.evidence.prioritized_finesse_card_id.tolist() == [3]

    # The canonical snapshot carries the same stable references in their new slots.
    actual = snapshot.project_snapshot(
        jax.tree.map(lambda value: value[0], authority), state, profiled,
        jnp.array([True, True]), boundary=0,
    )
    assert actual["required_finesse_cards"] == [
        {"card_id": 4, "seat": 0, "hand_slot": 3},
        {"card_id": 3, "seat": 0, "hand_slot": 4},
    ]
    assert actual["prioritized_finesse_card_id"] == 3


@pytest.mark.jax
def test_known_playability_remains_visible_when_a_finesse_blocks_the_play() -> None:
    """Keep literal R1 playability even while the actor must play B1 first."""
    # Add literal certainty to an unrelated card beside the required finesse.
    authority, state = test_discard_semantics._response_boundary()
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(0, 25, dtype=jnp.float32)
        ),
        colors_revealed=authority.colors_revealed.at[0, 0, 0, 0].set(1),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )
    actions = jnp.asarray([[5, 9]], dtype=jnp.int32)

    # The final veto must not erase the independently calculated play reason.
    profiled = semantic_model.evaluate_actions_profiled(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_),
        game_topology.Topology.standard(2),
    )
    assert profiled.result.follows.tolist() == [[False, True]]
    assert profiled.result.violations.tolist() == [[True, False]]
    assert bool(profiled.evidence.known_playable[0, 0])
    assert not bool(profiled.evidence.good_touch_playable[0, 0])


@pytest.mark.jax
def test_possible_finesse_does_not_establish_a_required_response() -> None:
    """Require agreement across actor interpretations before requiring a finesse."""
    # Retain an actor interpretation without the blue finesse beside one with it.
    authority, state = test_discard_semantics._response_boundary()
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
    )
    profiled = semantic_model.evaluate_actions_profiled(
        state, authority, jnp.asarray([[5]]), jnp.asarray([[True]]),
        game_topology.Topology.standard(2),
    )

    # A possible finesse cannot establish an unconditional response obligation.
    assert profiled.evidence.required_finesse_card_ids.tolist() == [[-1] * 5]
    assert profiled.evidence.prioritized_finesse_card_id.tolist() == [-1]


@pytest.mark.jax
def test_save_exception_preserves_the_specific_bad_side_touch() -> None:
    """Expose why only one of two following Saves needs the exception."""
    # The same two-Save example differs only in the side card's prior knowledge.
    machine, authority, state = semantic_cases.double_chop_twos()
    profiled = semantic_model.evaluate_actions_profiled(
        state, authority, jnp.asarray([[21, 26]]),
        jnp.asarray([[True, True]]), machine.topology,
    )

    # Both clues follow; the second still records the bad side and its exception.
    assert profiled.result.follows.tolist() == [[True, True]]
    assert profiled.evidence.good_touch.tolist() == [[True, False]]
    assert profiled.evidence.focus_good_touch.tolist() == [[True, True]]
    assert profiled.evidence.focus_bad_touch.tolist() == [[False, False]]
    assert profiled.evidence.side_bad_touch_card_ids.tolist() == [
        [[-1, -1, -1, -1, -1], [-1, 11, -1, -1, -1]]
    ]
    assert profiled.evidence.necessary_save_exception.tolist() == [[False, True]]
    assert bool(jnp.all(profiled.evidence.focus_bad_touch_card_ids == -1))


@pytest.mark.jax
def test_explanation_reductions_preserve_cards_and_ignore_other_observers() -> None:
    """Keep adverse evidence paired while excluding foreign and inactive views."""
    # Prepare two actor alternatives beside one foreign and one inactive view.
    work = test_profiler_focus._completed_focus_work()
    analysis = work.variants.analysis
    analysis.good_touch.focus_bad = jnp.array([True, False, True, True])
    analysis.good_touch.side_bad_by_card = jnp.array([
        [False, True, False, False, False],
        [False, False, False, False, True],
        [False, False, False, True, False],
        [False, False, True, False, False],
    ])
    analysis.side_bad_save_override = jnp.array([False, False, True, True])

    # The bad focus is ID nine; ID two remains a different clean alternative.
    evidence = profiler_evidence.profile_evidence(
        work, jnp.zeros_like(work.discard.known_trash_by_card)
    )
    assert evidence.focus_bad_touch.tolist() == [[True]]
    assert evidence.focus_bad_touch_card_ids.tolist() == [[[9, -1, -1, -1]]]
    assert evidence.side_bad_touch_card_ids.tolist() == [[[-1, 2, -1, -1, 3]]]
    assert evidence.necessary_save_exception.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("focus_good", "active", "expected"),
    [
        ([True, True, False, False], [True, True, True, False], True),
        ([True, False, True, True], [True, True, True, False], False),
        ([True, True, True, True], [False, False, True, False], False),
    ],
    ids=("ignores-foreign-and-inactive", "requires-every-actor", "no-actor"),
)
def test_focus_good_touch_requires_all_active_actor_interpretations(
    focus_good: list[bool], active: list[bool], expected: bool,
) -> None:
    """Keep positive focus evidence separate from the absence of bad evidence.

    Args:
        focus_good: Completed focus checks for each observer interpretation.
        active: Interpretations available at this boundary.
        expected: Whether the acting observer establishes a good focus.
    """
    # Supply completed checks for two actor views and two irrelevant views.
    work = test_profiler_focus._completed_focus_work()
    work.variants.pre.active = jnp.array(active)
    work.variants.analysis.good_touch.focus_good = jnp.array(focus_good)

    # Missing positive agreement must not become a tick just because bad is false.
    evidence = profiler_evidence.profile_evidence(
        work, jnp.zeros_like(work.discard.known_trash_by_card)
    )
    assert evidence.focus_good_touch.tolist() == [[expected]]
    assert evidence.focus_bad_touch.tolist() == [[False]]


@pytest.mark.jax
def test_incomplete_good_touch_does_not_establish_a_good_focus(monkeypatch) -> None:
    """Reject positive focus evidence when the shared giver frame is incomplete.

    Args:
        monkeypatch: Fixture replacing feasibility at the shared calculation seam.
    """
    # Keep the real clue and identity calculations, but remove their feasibility.
    original_context = good_touch_semantics.good_touch_context

    def incomplete_context(*args, **kwargs):
        """Return the original context with its giver feasibility cleared.

        Args:
            *args: Original shared context inputs.
            **kwargs: Original context grouping options.

        Returns:
            Context retaining its card identities but no complete giver frame.
        """
        # This isolates missing support from an actual bad focus identity.
        context = original_context(*args, **kwargs)
        return context.replace(base_feasible=jnp.zeros_like(context.base_feasible))

    monkeypatch.setattr(good_touch_semantics, "good_touch_context", incomplete_context)
    machine, authority, state = semantic_cases.double_chop_twos()
    profiled = semantic_model.evaluate_actions_profiled(
        state, authority, jnp.asarray([[21]]), jnp.asarray([[True]]),
        machine.topology,
    )

    # Neither polarity is justified by an incomplete calculation.
    assert profiled.evidence.focus_good_touch.tolist() == [[False]]
    assert profiled.evidence.focus_bad_touch.tolist() == [[False]]
