"""Fresh-process benchmark for one direct-chronology integrated schedule."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one isolated prototype module."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidate = _load(_HERE / "selected_path_direct.py", "bench_direct_selected")
baseline_benchmark = _load(
    _HERE.parent / "integrated-dense-engine" / "benchmark_selected_path.py",
    "bench_direct_helpers",
)


def _hashes() -> dict[str, str]:
    """Hash every locally owned executable source before and after timing."""

    paths = (
        _HERE / "chronology_direct.py",
        _HERE / "selected_path_direct.py",
        _HERE / "benchmark.py",
    )
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def main() -> None:
    """Compile once, synchronize each call, and save raw warmed samples."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("lax", "vmap"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundaries", default="18,33,51")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    boundaries = [int(value) for value in args.boundaries.split(",")]
    inputs = baseline_benchmark._inputs(args.seed, boundaries)
    function = (
        candidate.evaluate_selected_action_direct_jit
        if args.variant == "lax"
        else candidate.evaluate_selected_action_vmap_jit
    )
    source_hashes = _hashes()
    started = time.perf_counter()
    lowered = function.lower(inputs[0][1], inputs[0][2])
    lowering_seconds = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    compilation_seconds = time.perf_counter() - started
    states = [
        baseline_benchmark._measure_state(
            executable,
            boundary,
            lane,
            action,
            args.warmups,
            args.repetitions,
        )
        for boundary, lane, action in inputs
    ]
    payload = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "variant": args.variant,
        "boundary": "complete isolated five-player selected-action candidate path",
        "seed": args.seed,
        "requested_boundaries": boundaries,
        "lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "compiled_memory_analysis": baseline_benchmark._memory(executable),
        "environment": baseline_benchmark._environment(),
        "source_hashes": source_hashes,
        "source_hashes_match_after": source_hashes == _hashes(),
        "states": states,
        "summary": {
            "all_valid_input": all(row["result"]["valid_input"] for row in states),
            "maximum_seconds": max(row["maximum_seconds"] for row in states),
            "deadline_exceedances": sum(
                row["deadline_exceedances"] for row in states
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
