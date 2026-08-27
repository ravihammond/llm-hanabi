"""Inspect exact factor ranks and backend routes over legal game corpora."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_PROTOTYPE = _HERE.parents[1]
_CANDIDATE = _PROTOTYPE / "candidates" / "integrated-retained-factorized"


def _load(path: Path, name: str):
    """Load one research helper without altering import paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


maximum = _load(
    _CANDIDATE / "benchmark_max_history.py", "envelope_maximum_helpers"
)
integrated = maximum.integrated
fixture = maximum.fixture


class _TurnInspection(NamedTuple):
    """Small exact work-envelope projection for one selected turn."""

    result: object
    history_positive: jax.Array
    history_descriptor_count: jax.Array
    history_max_root_rank: jax.Array
    history_max_root_scan_cost: jax.Array
    history_pair_root_count: jax.Array
    current_rectangle_count: jax.Array
    current_scan_cost: jax.Array
    current_backend: jax.Array


def _inspect_turn(lane, action, state, *, mcvp_enabled: bool):
    """Evaluate the public candidate and expose bounded private work counts."""

    result = integrated.evaluate_selected_action(
        lane, action, state, mcvp_enabled=mcvp_enabled
    )
    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    chronology = integrated.historical.retained.compile_chronological_knowledge_retained(
        boundary, request, state, integrated._SHAPE
    )
    atomic = integrated.historical.adapter._atomic_inputs_from_trusted_chronology(
        boundary, chronology, request
    )
    empty_cut = jnp.zeros(
        (1, integrated.historical.factorized.SOURCE_CAPACITY), dtype=jnp.bool_
    )
    factor = integrated._factorized_history_fast(atomic, empty_cut)
    valid = factor.descriptor_valid
    widths = jax.lax.population_count(factor.descriptor_axis_masks).astype(
        jnp.int32
    )
    scan = jnp.sum(
        jnp.where(valid[..., None], jnp.minimum(widths, 25 - widths), 0),
        axis=(1, 2),
        dtype=jnp.int32,
    )
    rank = jnp.sum(valid, axis=1, dtype=jnp.int32)
    semantics = integrated._PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        result._replace(state=chronology.state),
        atomic.accepted_complete,
    )
    # Current preparation needs only the exact disabled cut, so use the actual
    # resolved result rather than the placeholder structure above.
    mistaken = integrated._resolve_mistaken_fast(request, atomic)
    semantics = semantics._replace(mistaken=mistaken)
    current, compact, compact_fit = integrated._compile_current(
        boundary, request, semantics, action
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    enabled, semantic_valid = (
        integrated.historical.adapter.selected_classifier._license_semantic_gate(
            compact, frame_id, action
        )
    )
    gates = integrated.final_streaming._LicenseGates(enabled, semantic_valid)
    program = integrated.final_streaming._compile_fast_program(
        compact, atomic.context, gates
    )
    backend = jnp.where(
        program.rectangle_count == 0,
        0,
        jnp.where(
            program.scan_cost <= integrated.final_streaming._AXIS_SCAN_COST_LIMIT,
            1,
            2,
        ),
    )
    positive = integrated.historical.adapter._has_positive_historical_violation(
        request, atomic.history
    )
    return _TurnInspection(
        result,
        positive,
        jnp.sum(valid, dtype=jnp.int32),
        jnp.max(rank),
        jnp.max(scan),
        jnp.sum(scan > integrated._AXIS_SCAN_COST_LIMIT, dtype=jnp.int32),
        program.rectangle_count,
        program.scan_cost,
        backend,
    )


def _preset_actions(seed: int) -> list[int]:
    """Load one trusted ordinary preset action sequence."""

    return list(
        fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    )


def _inspect_game(kind: str, seed: int, mcvp_enabled: bool) -> dict:
    """Inspect all turns while maintaining the exact retained state."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = (
        _preset_actions(seed)
        if kind == "preset"
        else maximum._load_actions(seed)
    )
    state = integrated.initialize_state(lane)
    executable = jax.jit(_inspect_turn, static_argnames=("mcvp_enabled",))
    rows = []
    for boundary, action_id in enumerate(actions):
        action = jnp.asarray(action_id, dtype=jnp.int8)
        value = maximum.bench._sync(
            executable(lane, action, state, mcvp_enabled=mcvp_enabled)
        )
        rows.append(
            {
                "boundary": boundary,
                "valid_input": bool(value.result.valid_input),
                "history_positive": bool(value.history_positive),
                "history_descriptor_count": int(value.history_descriptor_count),
                "history_max_root_rank": int(value.history_max_root_rank),
                "history_max_root_scan_cost": int(value.history_max_root_scan_cost),
                "history_pair_root_count": int(value.history_pair_root_count),
                "current_rectangle_count": int(value.current_rectangle_count),
                "current_scan_cost": int(value.current_scan_cost),
                "current_backend": int(value.current_backend),
            }
        )
        state = value.result.state
        lane = maximum.bench._sync(replay.advance(lane, selected_action_id=action))
    return {"kind": kind, "seed": seed, "turns": rows}


def _summarize(games: list[dict]) -> dict:
    """Return corpus maxima and exact coordinates that attain them."""

    rows = [
        {"kind": game["kind"], "seed": game["seed"], **turn}
        for game in games
        for turn in game["turns"]
    ]
    fields = (
        "history_descriptor_count",
        "history_max_root_rank",
        "history_max_root_scan_cost",
        "history_pair_root_count",
        "current_rectangle_count",
        "current_scan_cost",
        "current_backend",
    )
    maxima = {}
    for field in fields:
        maximum_value = max(row[field] for row in rows)
        maxima[field] = {
            "value": maximum_value,
            "coordinates": [
                {key: row[key] for key in ("kind", "seed", "boundary")}
                for row in rows
                if row[field] == maximum_value
            ],
        }
    return {
        "turn_count": len(rows),
        "all_valid": all(row["valid_input"] for row in rows),
        "positive_turn_count": sum(row["history_positive"] for row in rows),
        "maxima": maxima,
    }


def main() -> None:
    """Inspect requested corpus seeds and persist exact work metrics."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--preset-seeds", default="0,1,2,3")
    parser.add_argument("--max-seeds", default="0,1")
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    games = [
        _inspect_game("preset", int(seed), args.mcvp_enabled)
        for seed in args.preset_seeds.split(",")
        if seed
    ] + [
        _inspect_game("max", int(seed), args.mcvp_enabled)
        for seed in args.max_seeds.split(",")
        if seed
    ]
    result = {
        "status": "MEASURED_WORK_ENVELOPE_NOT_QUALIFYING",
        "mcvp_enabled": args.mcvp_enabled,
        "summary": _summarize(games),
        "games": games,
    }
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
