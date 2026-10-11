# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare stored-meaning Trash calculations with direct assignments.

Describe small hands with independent Good Touch, Play, Save, Finesse, and
Prompt records. Translate them into production state and compare each card's
possible and useful identities after removing that card's own restrictions.
"""

from __future__ import annotations

import dataclasses
import itertools
import types

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import convention_trash
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import owner_grounding
from rl.conventions.h_group import hsm_types


@dataclasses.dataclass(frozen=True)
class _Case:
    """Store a three-card hand and its independent convention records.

    Keep literal possibilities, hand restrictions, copy counts, and named card
    meanings. Add candidate groups that must contain a required identity so the
    same case can drive enumeration and production-state construction.

    Attributes:
        name: Readable case name used in pytest parameter IDs.
        domains: Literal identity masks for the three variable cards.
        records: Tuples of card position, allowed identity mask, and meaning
            name. The weak_good_touch meaning retains positive information
            without requiring a distinct useful copy.
        groups: Tuples of candidate card positions and their required identity
            index.
        guards: Allowed identity masks from the observer interpretation.
        capacities: Physical copy limits for the three variable identities.
    """

    name: str
    domains: tuple[int, ...] = (7, 7, 7)
    records: tuple[tuple[int, int, str], ...] = ()
    groups: tuple[tuple[tuple[int, ...], int], ...] = ()
    guards: tuple[int, ...] = (7, 7, 7)
    capacities: tuple[int, ...] = (2, 2, 2)


_CASES = (
    _Case("direct", records=((0, 1, "play"), (1, 2, "good_touch"))),
    _Case("finesse", records=((0, 1, "finesse"), (1, 2, "good_touch"))),
    _Case("good-touch", records=((0, 1, "good_touch"), (1, 2, "good_touch"))),
    _Case("save", records=((0, 1, "save"), (1, 2, "good_touch"))),
    _Case(
        "singleton-prompt", records=((1, 2, "good_touch"),), groups=(((0,), 0),)
    ),
    _Case("own-guard", records=((1, 2, "good_touch"),), guards=(1, 7, 7)),
    _Case("other-guard", records=((1, 7, "good_touch"),), guards=(7, 1, 7)),
    _Case("correlated", records=((0, 3, "good_touch"), (1, 3, "good_touch"))),
    _Case(
        "candidate-usefulness",
        records=((2, 2, "good_touch"),),
        groups=(((0, 1), 0),),
    ),
    _Case("overlapping-groups", groups=(((0, 1), 0), ((1, 2), 0))),
    _Case("unrelated-group", records=((0, 2, "play"),), groups=(((1, 2), 0),)),
    _Case(
        "rebuild-before-inference",
        records=((1, 3, "good_touch"), (2, 4, "good_touch")),
        guards=(1, 7, 7),
    ),
    _Case(
        "physical-exhaustion",
        domains=(3, 1, 4),
        records=((0, 2, "play"),),
        capacities=(1, 2, 2),
    ),
)


def _assignment_follows(
    case: _Case, assignment: tuple[int, ...], target: int | None
) -> bool:
    """Check a complete assignment after omitting one target's meanings.

    Check literal choices and physical copies, then apply the other cards' hand
    restrictions and saved meanings. Require useful promised cards to have
    distinct identities and enforce groups that do not contain the omitted
    target.

    Args:
        case: Named three-card scenario defining literal choices, saved
            meanings, hand restrictions, and copy limits.
        assignment: Three identity indices, one for each variable card.
        target: Card position whose own restrictions and promises are omitted,
            or None to enforce all of them.

    Returns:
        True when the assignment satisfies the literal and remaining convention
        constraints.
    """

    # Omit the target card’s meanings before checking the rest of the complete
    # assignment.
    for card, identity in enumerate(assignment):
        if not case.domains[card] & (1 << identity):
            return False
        if card != target and not case.guards[card] & (1 << identity):
            return False
    if any(
        assignment.count(identity) > copies
        for identity, copies in enumerate(case.capacities)
    ):
        return False
    for card, allowed, _ in case.records:
        if card != target and not allowed & (1 << assignment[card]):
            return False
    # Positive information can share an identity; only strong promises reserve
    # distinct useful copies in a complete assignment.
    promised = {
        card for card, _, meaning in case.records
        if meaning != "weak_good_touch"
    }
    promised.update(
        card for candidates, _ in case.groups for card in candidates
    )
    promised.discard(target)
    identities = [assignment[card] for card in promised]
    if len(set(identities)) != len(identities):
        return False
    for candidates, required in case.groups:
        if target not in candidates and not any(
            assignment[card] == required for card in candidates
        ):
            return False
    return True


def _oracle(case: _Case) -> tuple[list[int], list[int]]:
    """Enumerate possible and useful identities for every target card.

    Try every three-card assignment after removing each target's own meanings in
    turn. Keep its possible identities and mark those that no other independent
    positive or literally identified card already supplies as useful.

    Args:
        case: Named three-card scenario defining literal choices, saved
            meanings, hand restrictions, and copy limits.

    Returns:
        A tuple (possible, useful) of three identity-mask lists, one entry for
        each variable target card.
    """

    # Public singleton knowledge supplies a copy without a positive convention
    # role. It survives target omission, but the target never supplies itself.
    sources = {card for card, _, _ in case.records}
    sources.update(
        card for candidates, _ in case.groups for card in candidates
    )
    sources.update(
        card for card, mask in enumerate(case.domains)
        if mask != 0 and mask & (mask - 1) == 0
    )

    # Enumerate complete assignments independently of production projections.
    possible, useful = [0] * 3, [0] * 3
    for target in range(3):
        for assignment in itertools.product(range(3), repeat=3):
            if not _assignment_follows(case, assignment, target):
                continue
            identity = assignment[target]
            possible[target] |= 1 << identity
            others = {assignment[card] for card in sources if card != target}
            if identity not in others:
                useful[target] |= 1 << identity
    return possible, useful


def _literal_arrays(case: _Case) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build a full two-player hand around the three variable cards.

    Choose one assignment that satisfies every case constraint and append fixed
    filler cards. Create separate literal and physical identity masks for both
    hands and pad the physical copy counts to 25 identities.

    Args:
        case: Named three-card scenario defining literal choices, saved
            meanings, hand restrictions, and copy limits.

    Returns:
        A tuple (owner, physical, capacities): literal and actual identity masks
        shaped [1, 2, 5], plus physical copy counts shaped [1, 25].
    """

    # Place the three variable cards into a complete two-player physical and literal
    # state.
    assignment = next(
        value
        for value in itertools.product(range(3), repeat=3)
        if _assignment_follows(case, value, None)
    )
    visible = tuple(1 << identity for identity in range(5, 10))
    owner = jnp.asarray(
        [[case.domains + (1 << 3, 1 << 4), visible]], dtype=jnp.uint32
    )
    physical = jnp.asarray(
        [
            [
                tuple(1 << identity for identity in assignment)
                + (1 << 3, 1 << 4),
                visible,
            ]
        ],
        dtype=jnp.uint32,
    )
    capacities = jnp.asarray(
        [case.capacities + (1,) * 7 + (0,) * 15], dtype=jnp.int8
    )
    return owner, physical, capacities


def _install_focus(
    state: hsm_types.HSMState,
    row: int,
    card: int,
    mask: int,
    kind: hsm_types.RouteKind,
) -> hsm_types.HSMState:
    """Add a focus meaning for the first observer interpretation.

    Write the given card, identity mask, and Route kind into the selected row.
    Set its membership to the first observer while keeping the remaining Route
    fields unchanged.

    Args:
        state: Size-one batched HSM state being populated for observer zero.
        row: Unused Route row to receive the focus or supplier group.
        card: Stable card ID receiving the focus meaning.
        mask: Identity bits allowed by the focus meaning.
        kind: Route role to assign to the focus or required supplier step.

    Returns:
        A new HSM state containing the requested focus Route fields.
    """

    # Attach the focus meaning to the first observer interpretation.
    return state.replace(
        route_variant_bits=state.route_variant_bits.at[0, row].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, row].set(card),
        route_identity_mask=state.route_identity_mask.at[0, row].set(mask),
        route_final_kind=state.route_final_kind.at[0, row].set(int(kind)),
    )


def _install_group(
    state: hsm_types.HSMState,
    row: int,
    candidates: tuple[int, ...],
    identity: int,
    kind: hsm_types.RouteKind,
) -> hsm_types.HSMState:
    """Add a supplier group before an unrelated visible Play focus.

    Create a Play Route ending at the other player's first card. Fill its first
    required step with the supplied candidates, identity, role, and owner zero,
    and set the step count to one.

    Args:
        state: Size-one batched HSM state being populated for observer zero.
        row: Unused Route row to receive the focus or supplier group.
        candidates: Stable card IDs that may supply the required identity.
        identity: Zero-based identity index required from the candidate group.
        kind: Route role to assign to the focus or required supplier step.

    Returns:
        A new HSM state containing the one-step connection and its visible Play
        focus.
    """

    # Store the supplier group before the unrelated visible Play focus.
    state = _install_focus(state, row, 5, 1 << 5, hsm_types.RouteKind.PLAY)
    prerequisite_masks = state.route_prerequisite_identity_masks
    return candidate_storage.update(state,
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, row, 0, : len(candidates)
        ].set(jnp.asarray(candidates, dtype=jnp.int8)),
        route_candidate_counts=state.route_candidate_counts.at[0, row, 0].set(
            len(candidates)
        ),
        route_prerequisite_identity_masks=prerequisite_masks.at[0, row, 0].set(
            1 << identity
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, row, 0
        ].set(int(kind)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, row, 0
        ].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, row].set(
            1
        ),
    )


def _install_records(
    state: hsm_types.HSMState, case: _Case
) -> hsm_types.HSMState:
    """Translate a case's meanings into Good Touch and Route rows.

    Write Good Touch facts directly and represent Play, Save, and Finesse
    records with the corresponding Route helpers. Append the case's candidate
    groups as Prompt steps after the individual records.

    Args:
        state: Size-one batched HSM state being populated for observer zero.
        case: Named three-card scenario defining literal choices, saved
            meanings, hand restrictions, and copy limits.

    Returns:
        A new HSM state with all individual meanings and candidate groups
        installed.
    """

    # Translate the scenario’s focus and supplier meanings into the existing record
    # tables.
    for row, (card, mask, meaning) in enumerate(case.records):
        if meaning in ("good_touch", "weak_good_touch"):
            state = state.replace(
                good_touch_card_id=state.good_touch_card_id.at[0, row].set(
                    card
                ),
                good_touch_identity_mask=state.good_touch_identity_mask.at[
                    0, row
                ].set(mask),
                good_touch_variant_bits=state.good_touch_variant_bits.at[
                    0, row
                ].set(1),
                good_touch_evidence_kind=(
                    state.good_touch_evidence_kind.at[0, row].set(
                        int(hsm_types.EvidenceKind.STRONG_POSITIVE)
                        if meaning == "good_touch"
                        else int(hsm_types.EvidenceKind.WEAK_POSITIVE)
                    )
                ),
            )
        elif meaning == "finesse":
            state = _install_group(
                state,
                row,
                (card,),
                mask.bit_length() - 1,
                hsm_types.RouteKind.FINESSE,
            )
        else:
            kind = (
                hsm_types.RouteKind.PLAY
                if meaning == "play"
                else hsm_types.RouteKind.SAVE
            )
            state = _install_focus(state, row, card, mask, kind)
    for row, (candidates, identity) in enumerate(
        case.groups, start=len(case.records)
    ):
        state = _install_group(
            state, row, candidates, identity, hsm_types.RouteKind.PROMPT
        )
    return state


def _projection_inputs(case: _Case, *, literal=None) -> tuple[object, ...]:
    """Build production state and literal assignments for one case.

    Construct the literal and physical hands, initialize eight Route slots, and
    install the case's hand restrictions and meanings. Build the first
    observer's hidden-card frames and solve their literal assignments for the
    Trash comparison.

    Args:
        case: Named three-card scenario defining literal choices, saved
            meanings, hand restrictions, and copy limits.
        literal: Optional independently known literal support and assignment on
            both owner frames. Otherwise calculate it with the exact solver.

    Returns:
        A tuple (state, grid, literal, physical, unreachable) accepted by
        the owner-query projection. Keep one game and observer, and use an empty
        public-unreachable mask.
    """

    # Build the production memory and literal assignment inputs for the selected case.
    owner, physical, capacities = _literal_arrays(case)
    authority = types.SimpleNamespace(
        player_hands=physical,
        card_knowledge=(owner[..., None] & hsm_types.IDENTITY_BITS) != 0,
    )
    state = authority_lib.initialize_state(
        authority, game_topology.Topology.standard(2), route_capacity=8
    )
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, :3].set(
            jnp.asarray(case.guards, dtype=jnp.uint32)
        )
    )
    state = _install_records(state, case)
    frames = belief_projection._literal_frame_grid(
        state, owner, physical, capacities
    )
    grid = belief_projection._variant_frames(frames, state.variant_outer[:, :1])
    if literal is None:
        literal = copy_grounding.ground_domains(
            grid.domains, grid.valid, grid.capacities
        )
    return state, grid, literal, physical, jnp.zeros((1,), dtype=jnp.uint32)


def _project_target_comparisons(state, grid, literal, physical, unreachable):
    """Read target support from the shared production owner-query traversal.

    Args:
        state: Current records and hand restrictions for the scenario.
        grid: Original observer-owner matching coordinates.
        literal: Literal support and witnesses before convention restrictions.
        physical: Exact identities in the physical hands.
        unreachable: Public identities no longer useful.

    Returns:
        Possible identities, useful identities, and incomplete-query flags.
    """
    # Only comparisons are observed here; normal-owner baseline notes are unused.
    comparisons = convention_trash.prepare_redundancy_baseline(
        state, grid, literal, physical, unreachable
    )
    grouped, comparisons = owner_grounding.repair_owner_queries(
        state, grid, literal, physical, unreachable, literal, comparisons
    )
    return comparisons[..., 0], comparisons[..., 1], grouped.overflow


_compiled_projection = jax.jit(_project_target_comparisons)


@pytest.mark.jax
def test_weak_positive_duplicates_are_symmetrically_redundant() -> None:
    """Keep both positive copies possible while neither is independently needed."""
    # Two independent weak facts identify the same card value. Each copy has
    # another supplier even after its own positive meaning has been omitted.
    case = _Case(
        "weak-duplicates",
        domains=(1, 1, 4),
        records=((0, 1, "weak_good_touch"), (1, 1, "weak_good_touch")),
    )
    expected_possible, expected_useful = _oracle(case)
    assert expected_possible == [1, 1, 4]
    assert expected_useful == [0, 0, 4]

    # Read the production comparison for every target, so neither stored row
    # can gain precedence merely by being the older positive fact.
    possible, useful, overflow = _compiled_projection(*_projection_inputs(case))
    assert not bool(jnp.any(overflow))
    assert possible[0, 0, 0, :3].tolist() == expected_possible
    assert useful[0, 0, 0, :3].tolist() == expected_useful


@pytest.mark.parametrize(
    "case, expected_possible, expected_useful",
    (
        pytest.param(
            _Case(
                "weak-ambiguity", domains=(3, 3, 4),
                records=((0, 3, "weak_good_touch"), (1, 3, "weak_good_touch")),
            ),
            [3, 3, 4], [3, 3, 4], id="weak-ambiguity",
        ),
        pytest.param(
            _Case(
                "sole-weak-copy", domains=(1, 2, 4),
                records=((0, 1, "weak_good_touch"),),
            ),
            [1, 2, 4], [1, 2, 4], id="sole-weak-copy",
        ),
        pytest.param(
            _Case(
                "mixed-strength-duplicates", domains=(1, 1, 4),
                records=((0, 1, "good_touch"), (1, 1, "weak_good_touch")),
            ),
            [1, 1, 4], [0, 0, 4], id="mixed-strength-duplicates",
        ),
        pytest.param(
            _Case(
                "guarded-weak-coverage", domains=(3, 3, 3), guards=(1, 2, 3),
                records=((0, 3, "weak_good_touch"), (1, 3, "weak_good_touch")),
            ),
            [3, 3, 3], [1, 2, 0], id="guarded-weak-coverage",
        ),
        pytest.param(
            _Case(
                "strong-correlated-coverage", domains=(3, 3, 3),
                records=((0, 3, "good_touch"), (1, 3, "good_touch")),
            ),
            [3, 3, 3], [3, 3, 0], id="strong-correlated-coverage",
        ),
    ),
)
@pytest.mark.jax
def test_positive_coverage_matches_independent_assignments(
    case: _Case, expected_possible: list[int], expected_useful: list[int]
) -> None:
    """Separate certain duplicate coverage from possible or self-supported copies.

    Args:
        case: Complete hand constraints and independent positive records.
        expected_possible: Worked ordinary-support masks after target omission.
        expected_useful: Worked masks without another positive or literal copy.
    """
    # Enumerate all assignments without consulting production support or Trash.
    # Weak ambiguity cannot prove coverage, while retained guards and distinct
    # strong commitments can jointly rule out an identity's absence.
    assert _oracle(case) == (expected_possible, expected_useful)

    # Each target loses its own record and guard during the comparison. This
    # prevents either positive evidence or a previous Trash result proving itself.
    possible, useful, overflow = _compiled_projection(*_projection_inputs(case))
    assert not bool(jnp.any(overflow))
    assert possible[0, 0, 0, :3].tolist() == expected_possible
    assert useful[0, 0, 0, :3].tolist() == expected_useful


@pytest.mark.parametrize(
    "strong_domain, expected_possible, expected_absence",
    (
        pytest.param(2, [1, 2, 1], [0, 2, 0], id="weak-copy-forced"),
        pytest.param(4, [3, 4, 1], [2, 4, 1], id="sole-copy-possible"),
        pytest.param(6, [3, 6, 1], [2, 6, 1], id="alternatives-unioned"),
    ),
)
@pytest.mark.jax
def test_weak_coverage_unions_absence_across_complete_finesse_choices(
    strong_domain, expected_possible, expected_absence,
) -> None:
    """Keep absence witnesses unless another independently known copy covers them.

    Args:
        strong_domain: Literal identities admitting either or both Finesse choices.
        expected_possible: Worked ordinary masks for the three variable cards.
        expected_absence: Worked masks without another positive or literal copy.
    """
    # Card two is literally identity zero, so it always covers identity zero on
    # card zero, even without a positive role. When the strong card consumes
    # identity one, card zero supplies the duplicate in return. A strong choice
    # of identity two lets card zero hold identity one and leaves card two needed.
    case = _Case(
        "weak-complete-alternatives", domains=(3, strong_domain, 1),
        records=((0, 3, "weak_good_touch"), (1, 6, "play")),
        capacities=(2, 1, 1),
    )
    assert _oracle(case) == (expected_possible, expected_absence)
    state, grid, literal, physical, unreachable = _projection_inputs(case)

    # The independent oracle's strong domain is the disjunction of two full
    # production explanations, each requiring its own single Finesse identity.
    for row, identity in ((1, 1), (2, 2)):
        state = _install_group(
            state, row, (1,), identity, hsm_types.RouteKind.FINESSE
        )
    state = state.replace(
        route_group_id=state.route_group_id.at[0, 1:3].set(7)
    )
    possible, absence, overflow = _compiled_projection(
        state, grid, literal, physical, unreachable
    )

    assert not bool(jnp.any(overflow))
    assert possible[0, 0, 0, :3].tolist() == expected_possible
    assert absence[0, 0, 0, :3].tolist() == expected_absence


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
@pytest.mark.jax
def test_redundancy_support_matches_complete_assignments(case: _Case) -> None:
    """Compare production target support with complete enumeration.

    Build the production inputs and independently enumerate each target's
    possible and useful identities. Run both ordinary and compiled projection
    and compare the first three hand slots with those expected masks.

    Args:
        case: Named three-card scenario defining literal choices, saved
            meanings, hand restrictions, and copy limits.
    """

    # Project target support and compare it with independently enumerated complete
    # assignments.
    arguments = _projection_inputs(case)
    expected_possible, expected_useful = _oracle(case)

    for project in (_project_target_comparisons, _compiled_projection):
        possible, useful, overflow = project(*arguments)
        assert not bool(jnp.any(overflow))
        assert possible[0, 0, 0, :3].tolist() == expected_possible
        assert useful[0, 0, 0, :3].tolist() == expected_useful
