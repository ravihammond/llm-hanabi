"""Fresh-process maximum-history diagnostic for the integrated candidate."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

import jax
import jax.numpy as jnp


_PROCESS_START = time.perf_counter()
_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_PROTOTYPE = _CANDIDATES.parent
_CORPUS = _PROTOTYPE / "validation" / "max-history-corpus" / "corpus.json"


def _load(path: Path, name: str):
    """Load one prototype helper without mutating repository import paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bench = _load(_HERE / "benchmark.py", "max_history_benchmark_helpers")
integrated = bench.integrated
fixture = bench.fixture


def _source_manifest() -> dict[str, str]:
    """Hash every prototype source on the measured transitive path."""

    relative_paths = (
        "integrated-retained-factorized/integrated.py",
        "integrated-retained-factorized/benchmark.py",
        "integrated-retained-factorized/benchmark_max_history.py",
        "chronology-retained/chronology_retained.py",
        "chronology-direct/chronology_direct.py",
        "frontier-subset-dp/frontier_dp.py",
        "historical-factorized/retained_integration.py",
        "historical-factorized/adapter.py",
        "historical-factorized/factorized.py",
        "integrated-dense-engine/accepted_history.py",
        "integrated-dense-engine/current_action.py",
        "integrated-dense-engine/historical_dense.py",
        "integrated-dense-engine/normalizer.py",
        "integrated-dense-engine/selected_classifier.py",
        "integrated-dense-engine/frame_solver.py",
        "dense-physical-mask/dense_mask.py",
        "sparse-rectangle-backend/backend.py",
        "final-streaming-classifier/streaming_classifier.py",
        "final-streaming-classifier/certificates.py",
    )
    result = {
        path: bench._sha256(_CANDIDATES / path) for path in relative_paths
    }
    result[str(_CORPUS.relative_to(_PROTOTYPE))] = bench._sha256(_CORPUS)
    return result


def _load_actions(seed: int) -> list[int]:
    """Load one authority-validated 72-action workload by game seed."""

    payload = json.loads(_CORPUS.read_text())
    for game in payload["games"]:
        if int(game["game_seed"]) == seed:
            actions = [int(value) for value in game["canonical_action_ids"]]
            if len(actions) != 72:
                raise ValueError("maximum-history workload must have 72 actions")
            return actions
    raise ValueError(f"maximum-history corpus has no seed {seed}")


def _measure_turn(executable, lane, action, state, repetitions: int):
    """Warm once and return a synchronized result plus raw samples."""

    bench._timed_call(executable, lane, action, state)
    samples = []
    result = None
    for _ in range(repetitions):
        result, elapsed = bench._timed_call(executable, lane, action, state)
        samples.append(elapsed)
    if result is None:
        raise ValueError("repetitions must be positive")
    return result, samples


def _benchmark(seed: int, repetitions: int, mcvp_enabled: bool) -> dict:
    """Measure every selected boundary in one maximum-history game."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = _load_actions(seed)
    state = integrated.initialize_state(lane)
    first_action = jnp.asarray(actions[0], dtype=jnp.int8)
    lower_started = time.perf_counter()
    lowered = integrated.evaluate_selected_action_jit.lower(
        lane, first_action, state, mcvp_enabled=mcvp_enabled
    )
    lowering_seconds = time.perf_counter() - lower_started
    compile_started = time.perf_counter()
    executable = lowered.compile()
    compilation_seconds = time.perf_counter() - compile_started
    _, first_seconds = bench._timed_call(executable, lane, first_action, state)
    records = []
    advance_samples = []
    for boundary, action_id in enumerate(actions):
        action = jnp.asarray(action_id, dtype=jnp.int8)
        result, samples = _measure_turn(
            executable, lane, action, state, repetitions
        )
        records.append(
            {
                "boundary": boundary,
                "selected_action_id": action_id,
                "valid_input": bool(result.valid_input),
                "follows": bool(result.follows),
                "violates": bool(result.violates),
                "used_full_rebuild": bool(result.used_full_rebuild),
                "solved_root_count": int(result.solved_root_count),
                "historical_pass_count": int(result.historical_pass_count),
                **bench._stats(samples),
            }
        )
        state = result.state
        started = time.perf_counter()
        lane = bench._sync(replay.advance(lane, selected_action_id=action))
        advance_samples.append(time.perf_counter() - started)
    all_samples = [
        sample for record in records for sample in record["samples_seconds"]
    ]
    return {
        "seed": seed,
        "mcvp_enabled": mcvp_enabled,
        "turn_count": len(records),
        "all_valid": all(record["valid_input"] for record in records),
        "lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "first_post_compilation_seconds": first_seconds,
        "compiler_memory": bench._memory_analysis(executable),
        "all_turns": bench._stats(all_samples),
        "archive_advance": bench._stats(advance_samples),
        "turns": records,
    }


def main() -> None:
    """Run one isolated maximum-history diagnostic and save compact JSON."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    startup_seconds = time.perf_counter() - _PROCESS_START
    game = _benchmark(args.seed, args.repetitions, args.mcvp_enabled)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    payload = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "timed_boundary": "complete candidate selected-action call",
        "archive_advance_timed_separately": True,
        "warmups_per_turn": 1,
        "repetitions_per_turn": args.repetitions,
        "input_construction_and_startup_seconds": startup_seconds,
        "environment": bench._environment(),
        "source_hashes": _source_manifest(),
        "process_max_rss_raw": int(usage.ru_maxrss),
        "process_max_rss_units": "bytes on macOS; KiB on Linux",
        "game": game,
    }
    args.output.write_text(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "game": game["all_turns"]}))


if __name__ == "__main__":
    main()
