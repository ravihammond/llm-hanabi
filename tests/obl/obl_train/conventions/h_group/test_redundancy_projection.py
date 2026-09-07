"""Independent complete-assignment checks for target-relative redundancy."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.authority import _initialize_state
from obl.obl_train.conventions.h_group.belief_projection import (
    _literal_frame_grid,
    _variant_frames,
)
from obl.obl_train.conventions.h_group.copy_grounding import ground_domains
from obl.obl_train.conventions.h_group.redundancy import project_redundancy
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import HSMState, IDENTITY_BITS, RouteKind


@dataclass(frozen=True)
class _Case:
    """Three hidden cards with independent positive records and Prompt groups."""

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
    _Case("singleton-prompt", records=((1, 2, "good_touch"),), groups=(((0,), 0),)),
    _Case("own-guard", records=((1, 2, "good_touch"),), guards=(1, 7, 7)),
    _Case("other-guard", records=((1, 7, "good_touch"),), guards=(7, 1, 7)),
    _Case("correlated", records=((0, 3, "good_touch"), (1, 3, "good_touch"))),
    _Case(
        "candidate-usefulness", records=((2, 2, "good_touch"),), groups=(((0, 1), 0),)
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
    """Check game and retained convention predicates without compiled masks."""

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
    promised = {card for card, _, _ in case.records}
    promised.update(card for candidates, _ in case.groups for card in candidates)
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
    """Enumerate every complete physical assignment for both target roles."""

    promised = {card for card, _, _ in case.records}
    promised.update(card for candidates, _ in case.groups for card in candidates)
    possible, useful = [0] * 3, [0] * 3
    for target in range(3):
        for assignment in itertools.product(range(3), repeat=3):
            if not _assignment_follows(case, assignment, target):
                continue
            identity = assignment[target]
            possible[target] |= 1 << identity
            others = {assignment[card] for card in promised if card != target}
            if identity not in others:
                useful[target] |= 1 << identity
    return possible, useful


def _literal_arrays(case: _Case) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pad three variable cards with physically distinct fixed filler cards."""

    assignment = next(
        value
        for value in itertools.product(range(3), repeat=3)
        if _assignment_follows(case, value, None)
    )
    visible = tuple(1 << identity for identity in range(5, 10))
    owner = jnp.asarray([[case.domains + (1 << 3, 1 << 4), visible]], dtype=jnp.uint32)
    physical = jnp.asarray(
        [[tuple(1 << identity for identity in assignment) + (1 << 3, 1 << 4), visible]],
        dtype=jnp.uint32,
    )
    capacities = jnp.asarray([case.capacities + (1,) * 7 + (0,) * 15], dtype=jnp.int8)
    return owner, physical, capacities


def _install_focus(
    state: HSMState, row: int, card: int, mask: int, kind: RouteKind
) -> HSMState:
    """Store one positive focus record for the only inspected observer variant."""

    return state.replace(
        route_variant_bits=state.route_variant_bits.at[0, row].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, row].set(card),
        route_identity_mask=state.route_identity_mask.at[0, row].set(mask),
        route_final_kind=state.route_final_kind.at[0, row].set(int(kind)),
    )


def _install_group(
    state: HSMState,
    row: int,
    candidates: tuple[int, ...],
    identity: int,
    kind: RouteKind,
) -> HSMState:
    """Store a real prerequisite record connecting to an unrelated visible focus."""

    state = _install_focus(state, row, 5, 1 << 5, RouteKind.PLAY)
    return state.replace(
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, row, 0, : len(candidates)
        ].set(jnp.asarray(candidates, dtype=jnp.int8)),
        route_candidate_counts=state.route_candidate_counts.at[0, row, 0].set(
            len(candidates)
        ),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, row, 0
        ].set(1 << identity),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, row, 0].set(
            int(kind)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, row, 0].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, row].set(1),
    )


def _install_records(state: HSMState, case: _Case) -> HSMState:
    """Encode independent case declarations as production Good Touch and Route records."""

    for row, (card, mask, meaning) in enumerate(case.records):
        if meaning == "good_touch":
            state = state.replace(
                good_touch_card_id=state.good_touch_card_id.at[0, row].set(card),
                good_touch_identity_mask=state.good_touch_identity_mask.at[0, row].set(
                    mask
                ),
                good_touch_variant_bits=state.good_touch_variant_bits.at[0, row].set(1),
            )
        elif meaning == "finesse":
            state = _install_group(
                state, row, (card,), mask.bit_length() - 1, RouteKind.FINESSE
            )
        else:
            kind = RouteKind.PLAY if meaning == "play" else RouteKind.SAVE
            state = _install_focus(state, row, card, mask, kind)
    for row, (candidates, identity) in enumerate(case.groups, start=len(case.records)):
        state = _install_group(state, row, candidates, identity, RouteKind.PROMPT)
    return state


def _projection_inputs(case: _Case) -> tuple[object, ...]:
    """Build actual production state and literal frames without compiling promises."""

    owner, physical, capacities = _literal_arrays(case)
    authority = SimpleNamespace(
        player_hands=physical,
        card_knowledge=(owner[..., None] & IDENTITY_BITS) != 0,
    )
    state = _initialize_state(authority, Topology.standard(2), route_capacity=8)
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, :3].set(
            jnp.asarray(case.guards, dtype=jnp.uint32)
        )
    )
    state = _install_records(state, case)
    frames = _literal_frame_grid(state, owner, physical, capacities)
    grid = _variant_frames(frames, state.variant_outer[:, :1])
    literal = ground_domains(grid.domains, grid.valid, grid.capacities)
    return state, grid, literal, physical, jnp.zeros((1,), dtype=jnp.uint32)


_compiled_projection = jax.jit(project_redundancy)


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
@pytest.mark.jax
def test_redundancy_support_matches_complete_assignments(case: _Case) -> None:
    """Eager and compiled production comparisons equal independently enumerated worlds."""

    arguments = _projection_inputs(case)
    expected_possible, expected_useful = _oracle(case)

    for project in (project_redundancy, _compiled_projection):
        possible, useful = project(*arguments)
        assert possible[0, 0, 0, :3].tolist() == expected_possible
        assert useful[0, 0, 0, :3].tolist() == expected_useful
