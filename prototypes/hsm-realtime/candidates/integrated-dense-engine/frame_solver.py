"""Adaptive exact physical-frame solver for the integrated research candidate."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.limits import (
    MAX_CARDS,
    NUM_IDENTITIES,
)
from obl.obl_train.conventions.h_group.solver.cardinality import (
    propagate_cardinalities,
)
from obl.obl_train.conventions.h_group.solver.matching import FrameSolution
from obl.obl_train.conventions.h_group.solver.matching import (
    enforce_copy_feasibility,
)
from obl.obl_train.conventions.h_group.solver.propagation import (
    prepare_knowledge_frame_domains,
)
from obl.obl_train.conventions.h_group.solver.state import (
    SolverState,
    initialize_solver_state,
)

_COMPONENT_PATH = (
    Path(__file__).parents[1] / "frontier-subset-dp" / "frontier_dp.py"
)
_SPEC = importlib.util.spec_from_file_location("frontier_dp_component", _COMPONENT_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load frontier component from {_COMPONENT_PATH}")
frontier_dp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(frontier_dp)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1


class FastFrameResult(NamedTuple):
    """Exact frame result plus specialization validity evidence."""

    solution: FrameSolution
    valid_input: jax.Array
    frontier_within_bound: jax.Array
    frontier_count: jax.Array


class _PhysicalResult(NamedTuple):
    """Common output of the exact subset-DP and matching kernels."""

    satisfiable: jax.Array
    supported_domains: jax.Array
    valid_input: jax.Array
    frontier_within_bound: jax.Array
    frontier_count: jax.Array


def _adaptive_physical_solve(
    domains: jax.Array, card_valid: jax.Array
) -> _PhysicalResult:
    """Use the cheapest exact specialization that contains the frontier."""

    canonical_domains = jnp.where(card_valid, domains, jnp.uint32(0))
    widths = jax.lax.population_count(canonical_domains).astype(jnp.int32)
    frontier_count = jnp.sum(card_valid & (widths > 1), dtype=jnp.int32)

    def solve_subset(_):
        result = frontier_dp._frame_4(canonical_domains, card_valid)
        return _PhysicalResult(
            result.satisfiable,
            result.supported_domains,
            result.valid_input,
            result.frontier_within_bound,
            result.frontier_count,
        )

    def solve_matching(_):
        result = enforce_copy_feasibility(canonical_domains, card_valid)
        valid_input = jnp.all(
            (canonical_domains & ~jnp.uint32(_FULL_IDENTITY_MASK)) == 0
        )
        return _PhysicalResult(
            result.satisfiable,
            result.identity_domains,
            valid_input,
            frontier_count <= 8,
            frontier_count,
        )

    return jax.lax.cond(
        frontier_count <= 4,
        solve_subset,
        solve_matching,
        operand=None,
    )


def solve_knowledge_frame_fast(
    plan,
    frame_id: jax.Array,
    state: SolverState | None = None,
    *,
    assumed_card_id: jax.Array | None = None,
    assumed_identity_mask: jax.Array | None = None,
    assumed_identity_domains: jax.Array | None = None,
) -> FastFrameResult:
    """Replace only copy matching with the reviewed adaptive subset DP."""

    state = initialize_solver_state(plan) if state is None else state
    assumed_card_id = (
        jnp.asarray(-1, dtype=jnp.int32)
        if assumed_card_id is None
        else assumed_card_id
    )
    assumed_identity_mask = (
        jnp.asarray(_FULL_IDENTITY_MASK, dtype=jnp.uint32)
        if assumed_identity_mask is None
        else assumed_identity_mask
    )
    assumed_identity_domains = (
        jnp.zeros((MAX_CARDS,), dtype=jnp.uint32)
        if assumed_identity_domains is None
        else assumed_identity_domains
    )
    domains, card_valid, nonempty = prepare_knowledge_frame_domains(
        plan,
        frame_id,
        state,
        assumed_card_id,
        assumed_identity_mask,
        assumed_identity_domains,
    )
    domains, cardinalities_consistent, _ = propagate_cardinalities(
        plan, frame_id, domains, state
    )
    physical = _adaptive_physical_solve(domains, card_valid)
    satisfiable = (
        physical.satisfiable
        & state.consistent
        & nonempty
        & cardinalities_consistent
    )
    eligible = card_valid[:, None] & (
        (domains[:, None] & frontier_dp._IDENTITY_BITS[None, :]) != 0
    )
    supported = physical.supported_domains[:, None] & frontier_dp._IDENTITY_BITS
    solution = FrameSolution(
        satisfiable=satisfiable,
        card_valid=card_valid,
        identity_domains=physical.supported_domains,
        matching_requests=jnp.int32(1) + jnp.sum(eligible, dtype=jnp.int32),
        complete_matching_traversals=jnp.asarray(1, dtype=jnp.int32),
        exact_reused_results=jnp.sum(eligible, dtype=jnp.int32),
        supported_edges=jnp.sum(supported != 0, dtype=jnp.int32),
        avoided_duplicate_work=jnp.sum(eligible, dtype=jnp.int32),
    )
    return FastFrameResult(
        solution=solution,
        valid_input=physical.valid_input,
        frontier_within_bound=physical.frontier_within_bound,
        frontier_count=physical.frontier_count,
    )


solve_knowledge_frame_fast_jit = jax.jit(solve_knowledge_frame_fast)
