"""Decompose one late positive-history integrated turn."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp

from positive_breakdown import _build, _status, _query, diagnose, integrated


_HERE = Path(__file__).resolve().parent
_SEED = 2
_BOUNDARY = 53


def _compile(value):
    """Compile the candidate's exact scan-cost hybrid family backend."""

    return integrated._compile_factorized_hybrid(value)


def _accepted(boundary, request, chronology):
    """Materialize only activation-normalized accepted-history emission."""

    return integrated.historical.adapter.accepted_history.interpret_accepted_actions_with_fit(
        boundary, chronology.compilation, request
    )


def _context(boundary, request, accepted):
    """Materialize only the generic current ONTIC physical context."""

    frame_id = integrated.knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        integrated.KnowledgeFrameKind.ONTIC,
    )
    return integrated.historical.adapter.selected_classifier.build_dense_physical_context(
        accepted.history.plan, frame_id
    )


def _prepare_target():
    """Build the exact retained carry immediately before the target turn."""

    replay, lane = diagnose.fixture.lane_at_boundary(0, seed=_SEED)
    actions = diagnose.fixture.load_trusted_preset_games(_SEED + 1)[
        _SEED
    ].canonical_action_ids
    state = integrated.initialize_state(lane)
    chronology_jit = jax.jit(diagnose._chronology)
    for action_id in actions[:_BOUNDARY]:
        request, boundary = integrated._request_and_boundary(
            lane, mcvp_enabled=False
        )
        chronology = diagnose._sync(chronology_jit(boundary, request, state))
        state = chronology.state
        action = jnp.asarray(action_id, dtype=jnp.int8)
        lane = diagnose._sync(replay.advance(lane, selected_action_id=action))
    action = jnp.asarray(actions[_BOUNDARY], dtype=jnp.int8)
    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    return request, boundary, state, action


def main() -> None:
    """Measure each synchronized late-turn stage in a fresh process."""

    request, boundary, state, action = _prepare_target()
    chronology, chronology_stats = diagnose._measure(
        "retained_chronology", diagnose._chronology, boundary, request, state
    )
    accepted, accepted_stats = diagnose._measure(
        "accepted_history", _accepted, boundary, request, chronology
    )
    _, context_stats = diagnose._measure(
        "generic_current_context", _context, boundary, request, accepted
    )
    atomic, atomic_stats = diagnose._measure(
        "accepted_and_context", diagnose._atomic, boundary, request, chronology
    )
    value, build_stats = diagnose._measure("optimized_ir_build", _build, atomic)
    _, status_stats = diagnose._measure("factor_status", _status, value)
    compiled, compile_stats = diagnose._measure(
        "hybrid_family_compile", _compile, value
    )
    mistaken, query_stats = diagnose._measure(
        "two_cut_query", _query, request, atomic.history, compiled
    )
    current, current_stats = diagnose._measure(
        "current_compaction",
        diagnose._current,
        boundary,
        request,
        chronology,
        atomic,
        mistaken,
        action,
    )
    compact, current_fit = current
    _, final_stats = diagnose._measure(
        "dense_final",
        diagnose._final,
        request,
        atomic,
        compact,
        action,
        current_fit,
    )
    payload = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "seed": _SEED,
        "boundary": _BOUNDARY,
        "stages": [
            chronology_stats,
            accepted_stats,
            context_stats,
            atomic_stats,
            build_stats,
            status_stats,
            compile_stats,
            query_stats,
            current_stats,
            final_stats,
        ],
    }
    path = _HERE / "late-raw-results.json"
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
