"""Maximum-history Grounded Repair latency diagnostic."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay import GroundedRepair, HGroupLaneState


_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one research helper without changing package import paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


maximum = _load(_HERE / "benchmark_max_history.py", "repair_maximum_helpers")
bench = maximum.bench
integrated = maximum.integrated
fixture = maximum.fixture


def _advance_to_last_selected(seed: int, executable):
    """Build exact retained state immediately before maximum boundary 71."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = maximum._load_actions(seed)
    state = integrated.initialize_state(lane)
    for action_id in actions[:71]:
        action = jnp.asarray(action_id, dtype=jnp.int8)
        result = bench._sync(executable(lane, action, state))
        if not bool(result.valid_input):
            raise AssertionError("candidate invalid before repair coordinate")
        state = result.state
        lane = bench._sync(replay.advance(lane, selected_action_id=action))
    return replay, lane, jnp.asarray(actions[71], dtype=jnp.int8), state


def _repair_from_boundary_zero(replay, lane):
    """Add one exact, consistent repair whose suffix starts at boundary zero."""

    card_id = jnp.asarray(0, dtype=jnp.int8)
    identity = lane.archive.card_identity[card_id]
    repaired = replay.admit_grounded_repair(
        lane.archive,
        GroundedRepair(
            generation_id=lane.archive.generation_id,
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=card_id,
            allowed_identity_mask=jnp.left_shift(jnp.uint32(1), identity),
            excluded_identity_mask=jnp.uint32(0),
        ),
    )
    return HGroupLaneState(archive=repaired)


def _measure(executable, lane, action, state, repetitions: int):
    """Warm once, synchronize all samples, and preserve the maximum."""

    warm, _ = bench._timed_call(executable, lane, action, state)
    samples = []
    result = warm
    for _ in range(repetitions):
        result, elapsed = bench._timed_call(executable, lane, action, state)
        samples.append(elapsed)
    return result, bench._stats(samples)


def _run(seed: int, repetitions: int, mcvp_enabled: bool) -> dict:
    """Measure ordinary and q=0 repaired B71 on the identical executable."""

    _, initial = fixture.lane_at_boundary(0, seed=seed)
    state = integrated.initialize_state(initial)
    first_action = jnp.asarray(maximum._load_actions(seed)[0], dtype=jnp.int8)
    started = time.perf_counter()
    executable = integrated.evaluate_selected_action_jit.lower(
        initial, first_action, state, mcvp_enabled=mcvp_enabled
    ).compile()
    compilation_seconds = time.perf_counter() - started
    replay, lane, action, state = _advance_to_last_selected(seed, executable)
    repaired = _repair_from_boundary_zero(replay, lane)
    ordinary, ordinary_stats = _measure(
        executable, lane, action, state, repetitions
    )
    repair, repair_stats = _measure(
        executable, repaired, action, state, repetitions
    )
    return {
        "seed": seed,
        "boundary": 71,
        "mcvp_enabled": mcvp_enabled,
        "compilation_seconds": compilation_seconds,
        "compiler_memory": bench._memory_analysis(executable),
        "ordinary": {
            "valid_input": bool(ordinary.valid_input),
            "used_full_rebuild": bool(ordinary.used_full_rebuild),
            "solved_root_count": int(ordinary.solved_root_count),
            **ordinary_stats,
        },
        "repair": {
            "valid_input": bool(repair.valid_input),
            "used_full_rebuild": bool(repair.used_full_rebuild),
            "solved_root_count": int(repair.solved_root_count),
            **repair_stats,
        },
    }


def main() -> None:
    """Run one isolated repair diagnostic and save one-line JSON."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "timed_boundary": "complete candidate selected-action call",
        "environment": bench._environment(),
        "source_hashes": maximum._source_manifest(),
        "result": _run(args.seed, args.repetitions, args.mcvp_enabled),
    }
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result["result"], sort_keys=True))


if __name__ == "__main__":
    main()
