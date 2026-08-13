"""Canonical observer-relative physical identity domains and multiplicities."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ..contract import MAX_HAND_SIZE, NUM_IDENTITIES
from ..replay import PreparedReplayBoundary

_CELL_SUBSET_COUNT = 1 << MAX_HAND_SIZE
_CELL_SUBSETS = tuple(range(_CELL_SUBSET_COUNT))
_CELL_SUBSET_SIZES = tuple(subset.bit_count() for subset in range(_CELL_SUBSET_COUNT))


@struct.dataclass
class CardinalityRelations:
    """Exact inclusive bounds over named cell and identity sets.

    Every retained identity owns one row, so row validity is structural in the
    fixed identity axis rather than repeated in a parallel Boolean array.

    Attributes:
        cell_membership: Named active cells participating in each row.
        identity_membership: Physical Card Identities counted by each row.
        minimum_counts: Inclusive minimum matching-cell counts.
        maximum_counts: Inclusive maximum matching-cell counts.
        cell_incidence: Cardinality rows whose result can change when each
            symbolic cell's domain changes.
    """

    cell_membership: jnp.ndarray
    identity_membership: jnp.ndarray
    minimum_counts: jnp.ndarray
    maximum_counts: jnp.ndarray
    cell_incidence: jnp.ndarray


@struct.dataclass
class PhysicalDomains:
    """Exact physical feasibility input shared by both retained workflows.

    Attributes:
        identity_membership: Candidate Identity Mask membership for each
            symbolic card cell and normalized Physical Card Identity.
        cell_valid: Structural validity for each symbolic card cell.
        remaining_identity_counts: Available indistinguishable copies by
            normalized Physical Card Identity.
        cardinalities: Exact retained relations over arbitrary named cell and
            identity sets. Standard copy limits occupy one row per identity.
        fixed_evidence_feasible: Whether every structurally present fixed cell
            retains a nonempty signed-restriction domain.
    """

    identity_membership: jnp.ndarray
    cell_valid: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    cardinalities: CardinalityRelations
    fixed_evidence_feasible: jnp.ndarray


def physical_domains_from_boundary(
    boundary: PreparedReplayBoundary,
) -> PhysicalDomains:
    """Lower prepared replay evidence into solver-owned domain relations.

    Args:
        boundary: Canonically prepared observer-relative Replay Boundary.

    Returns:
        Exact-solver inputs with invalid hand slots excluded from identity
        incidence. No convention meaning or physical truth is introduced.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    identity_membership = (
        boundary.candidate_identity_masks[:, None] & identity_bits[None, :]
    ) != 0
    return PhysicalDomains(
        identity_membership=identity_membership,
        cell_valid=boundary.cell_valid,
        remaining_identity_counts=boundary.remaining_identity_counts,
        cardinalities=CardinalityRelations(
            cell_membership=jnp.broadcast_to(
                boundary.cell_valid[None, :],
                (NUM_IDENTITIES, MAX_HAND_SIZE),
            ),
            identity_membership=jnp.eye(NUM_IDENTITIES, dtype=jnp.bool_),
            minimum_counts=jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8),
            maximum_counts=boundary.remaining_identity_counts,
            cell_incidence=boundary.cell_valid[:, None] & identity_membership,
        ),
        fixed_evidence_feasible=boundary.fixed_evidence_feasible,
    )


def _matching_reachability(
    identity_membership: jnp.ndarray,
    cell_valid: jnp.ndarray,
    remaining_identity_counts: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return feasibility and subset states used to recover one matching.

    Equivalent physical copies are represented by identity multiplicities. The
    dynamic program records reachable subsets of at most ``MAX_HAND_SIZE``
    cells instead of enumerating copy permutations.

    Args:
        identity_membership: Candidate Identity membership by HSM Hand Slot.
        cell_valid: Structural validity by HSM Hand Slot.
        remaining_identity_counts: Available copies by normalized identity.

    Returns:
        Feasibility, reachable subset prefixes, eligible cells by identity, and
        the required valid-cell subset.
    """

    cell_subsets = jnp.asarray(_CELL_SUBSETS, dtype=jnp.uint8)
    cell_subset_sizes = jnp.asarray(_CELL_SUBSET_SIZES, dtype=jnp.int8)
    cell_bits = jnp.left_shift(
        jnp.uint8(1),
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.uint8),
    )
    eligible_cells = jnp.sum(
        jnp.where(
            cell_valid[:, None] & identity_membership,
            cell_bits[:, None],
            jnp.uint8(0),
        ),
        axis=0,
        dtype=jnp.uint8,
    )
    state_axis = cell_subsets[:, None]
    chosen_axis = cell_subsets[None, :]
    disjoint = (state_axis & chosen_axis) == 0
    target_states = state_axis | chosen_axis

    # A state bit records a cell assigned by earlier normalized identities. One
    # transition chooses eligible unassigned cells up to the identity's copy
    # count; indistinguishable physical copies never enter the state.
    def assign_identity(
        reachable: jnp.ndarray,
        inputs: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Advance reachable assigned-cell subsets for one identity."""

        eligible, copies = inputs
        chosen_allowed = ((chosen_axis & ~eligible) == 0) & (
            cell_subset_sizes[None, :] <= copies
        )
        transitions = reachable[:, None] & disjoint & chosen_allowed
        next_reachable = (
            jnp.zeros((_CELL_SUBSET_COUNT,), dtype=jnp.uint8)
            .at[target_states.reshape(-1)]
            .max(transitions.reshape(-1).astype(jnp.uint8))
            .astype(jnp.bool_)
        )
        return next_reachable, next_reachable

    initial = jnp.arange(_CELL_SUBSET_COUNT, dtype=jnp.uint8) == 0
    reachable, reachable_steps = jax.lax.scan(
        assign_identity,
        initial,
        (eligible_cells, remaining_identity_counts),
    )
    required_cells = jnp.sum(
        jnp.where(cell_valid, cell_bits, jnp.uint8(0)),
        dtype=jnp.uint8,
    )
    reachable_prefix = jnp.concatenate((initial[None, :], reachable_steps), axis=0)
    return reachable[required_cells], reachable_prefix, eligible_cells, required_cells


def matching_feasible(
    identity_membership: jnp.ndarray,
    cell_valid: jnp.ndarray,
    remaining_identity_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether exact copy capacities admit one complete hand assignment.

    Args:
        identity_membership: Candidate Identity membership by HSM Hand Slot.
        cell_valid: Structural validity by HSM Hand Slot.
        remaining_identity_counts: Available copies by normalized identity.

    Returns:
        Whether all valid cells have a joint copy-capacity assignment.
    """

    feasible, _, _, _ = _matching_reachability(
        identity_membership,
        cell_valid,
        remaining_identity_counts,
    )
    return feasible


def matching_solution(
    identity_membership: jnp.ndarray,
    cell_valid: jnp.ndarray,
    remaining_identity_counts: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return feasibility and one deterministic exact identity assignment.

    Invalid cells contain ``-1``. The recovered witness chooses the lowest
    predecessor subset at each reverse identity step, making output stable
    without assigning identities to indistinguishable physical copies.

    Args:
        identity_membership: Candidate Identity membership by HSM Hand Slot.
        cell_valid: Structural validity by HSM Hand Slot.
        remaining_identity_counts: Available copies by normalized identity.

    Returns:
        Feasibility and one normalized identity vector in HSM Hand Slot order.
    """

    feasible, reachable_prefix, eligible_cells, required_cells = _matching_reachability(
        identity_membership,
        cell_valid,
        remaining_identity_counts,
    )
    cell_subsets = jnp.asarray(_CELL_SUBSETS, dtype=jnp.uint8)
    cell_subset_sizes = jnp.asarray(_CELL_SUBSET_SIZES, dtype=jnp.int8)

    def recover_identity(
        reverse_offset: jnp.ndarray,
        state: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Recover cells assigned to one identity from prefix reachability."""

        assigned_cells, witness = state
        identity = NUM_IDENTITIES - 1 - reverse_offset
        eligible = eligible_cells[identity]
        copies = remaining_identity_counts[identity]
        chosen = cell_subsets
        chosen_is_subset = (chosen & ~assigned_cells) == 0
        chosen_allowed = ((chosen & ~eligible) == 0) & (cell_subset_sizes <= copies)
        predecessor = assigned_cells & ~chosen
        candidate = (
            chosen_is_subset & chosen_allowed & reachable_prefix[identity, predecessor]
        )
        # Prefix reachability proves each candidate predecessor comes from lower
        # identities. The lowest subset bitmask is deterministic, and removing
        # it preserves the suffix assignment invariant for the next iteration.
        selected = jnp.argmax(candidate).astype(jnp.uint8)
        cell_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.uint8)
        selected_cells = (selected & jnp.left_shift(jnp.uint8(1), cell_axis)) != 0
        witness = jnp.where(selected_cells, identity.astype(jnp.int8), witness)
        return predecessor[selected], witness

    _, witness = jax.lax.fori_loop(
        0,
        NUM_IDENTITIES,
        recover_identity,
        (required_cells, jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8)),
    )
    return feasible, jnp.where(feasible & cell_valid, witness, jnp.int8(-1))


def copy_supported_identity_membership(
    identity_membership: jnp.ndarray,
    cell_valid: jnp.ndarray,
    remaining_identity_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Return identity edges supported by an exact copy-capacity matching.

    Args:
        identity_membership: Candidate Identity membership by HSM Hand Slot.
        cell_valid: Structural validity by HSM Hand Slot.
        remaining_identity_counts: Available copies by normalized identity.

    Returns:
        Candidate Identity membership with globally infeasible edges removed.
    """

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    cell_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)

    def support_cell(cell: jnp.ndarray) -> jnp.ndarray:
        """Return supported identity membership for one symbolic cell."""

        def support_identity(identity: jnp.ndarray) -> jnp.ndarray:
            """Return whether one identity has a complete matching witness."""

            edge_present = cell_valid[cell] & identity_membership[cell, identity]
            forced = identity_membership.at[cell].set(
                jnp.arange(NUM_IDENTITIES, dtype=jnp.int32) == identity
            )
            return edge_present & matching_feasible(
                forced,
                cell_valid,
                remaining_identity_counts,
            )

        return jax.vmap(support_identity)(identity_axis)

    return jax.vmap(support_cell)(cell_axis)
