"""Fresh-process component benchmark for direct current ONTIC construction."""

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

from obl.obl_train.conventions.h_group.solver.capacities import (
    selected_runtime_shape,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_PROCESS_START = time.perf_counter()
_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_PROTOTYPE = _CANDIDATES.parent
_MAX_CORPUS = _PROTOTYPE / "validation" / "max-history-corpus" / "corpus.json"
_SHAPE = selected_runtime_shape(5)


def _load(path: Path, name: str):
    """Load one research module once without changing import paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bench = _load(_HERE / "benchmark.py", "direct_context_benchmark_helpers")
direct = _load(_HERE / "direct_current_context.py", "bench_direct_current_context")
integrated = bench.integrated
fixture = bench.fixture
accepted_history = _load(
    _CANDIDATES / "integrated-dense-engine" / "accepted_history.py",
    "bench_direct_context_accepted_history",
)
selected_classifier = _load(
    _CANDIDATES / "integrated-dense-engine" / "selected_classifier.py",
    "bench_direct_context_selected_classifier",
)


def _max_actions(seed: int) -> list[int]:
    """Load one authority-validated 72-turn maximum-history action list."""

    payload = json.loads(_MAX_CORPUS.read_text())
    for game in payload["games"]:
        if int(game["game_seed"]) == seed:
            return [int(value) for value in game["canonical_action_ids"]]
    raise ValueError(f"maximum-history corpus has no seed {seed}")


def _maximum_compilation(boundary_count: int, seed: int):
    """Reach one maximum-corpus boundary using exact retained chronology."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = _max_actions(seed)
    state = integrated.initialize_state(lane)
    result = None
    boundary = None
    request = None
    for index in range(boundary_count + 1):
        request, boundary = integrated._request_and_boundary(
            lane, mcvp_enabled=False
        )
        result = integrated.historical.retained.compile_chronological_knowledge_retained_jit(
            boundary, request, state, _SHAPE
        )
        bench._sync(result)
        if not bool(result.validity.exact_output):
            raise ValueError("retained chronology rejected maximum-history input")
        state = result.state
        if index < boundary_count:
            action = jnp.asarray(actions[index], dtype=jnp.int8)
            lane = bench._sync(replay.advance(lane, selected_action_id=action))
    if result is None or boundary is None or request is None:
        raise ValueError("maximum-history boundary must be nonnegative")
    return boundary, request, result.compilation


def _case(boundary_count: int, seed: int, maximum_history: bool):
    """Prepare untimed compiler-owned inputs shared by all context kernels."""

    if maximum_history:
        boundary, request, compilation = _maximum_compilation(boundary_count, seed)
    else:
        boundary, request, _, compilation, _ = fixture.prepared_history(
            boundary_count, seed=seed
        )
    accepted = bench._sync(
        jax.jit(accepted_history.interpret_accepted_actions_with_fit)(
            boundary, compilation, request
        )
    )
    if not bool(accepted.accepted_complete_fit):
        raise ValueError("captured accepted plan is incomplete")
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    certificate = bench._sync(
        jax.jit(direct._certify_direct_current_ontic_inputs)(
            boundary,
            request,
            compilation,
            accepted.history.plan,
            accepted.accepted_complete_fit,
        )
    )
    if not bool(certificate.valid):
        raise ValueError("direct-context specialization certificate failed")
    return boundary, request, compilation, accepted, frame_id, certificate


def _compile_and_measure(function, arguments, repetitions: int) -> dict:
    """Compile, warm, and time one fully synchronized component executable."""

    lower_started = time.perf_counter()
    lowered = jax.jit(function).lower(*arguments)
    lowering_seconds = time.perf_counter() - lower_started
    compile_started = time.perf_counter()
    executable = lowered.compile()
    compilation_seconds = time.perf_counter() - compile_started
    first_started = time.perf_counter()
    first = bench._sync(executable(*arguments))
    first_seconds = time.perf_counter() - first_started
    bench._sync(executable(*arguments))
    samples = []
    result = first
    for _ in range(repetitions):
        started = time.perf_counter()
        result = bench._sync(executable(*arguments))
        samples.append(time.perf_counter() - started)
    return {
        "result": result,
        "lowering_seconds": lowering_seconds,
        "compilation_seconds": compilation_seconds,
        "first_post_compilation_seconds": first_seconds,
        "compiler_memory": bench._memory_analysis(executable),
        **bench._stats(samples),
    }


def _fields_equal(left, right) -> bool:
    """Return exact equality across all eight DensePhysicalContext fields."""

    return all(
        bool(jnp.array_equal(left_value, right_value))
        for left_value, right_value in zip(left, right)
    )


def _run(boundary_count: int, seed: int, maximum: bool, repetitions: int) -> dict:
    """Measure the protected, authenticated-direct, and physical-only stages."""

    preparation_started = time.perf_counter()
    boundary, request, compilation, accepted, frame_id, certificate = _case(
        boundary_count, seed, maximum
    )
    input_preparation_seconds = time.perf_counter() - preparation_started
    plan = accepted.history.plan
    protected = _compile_and_measure(
        selected_classifier.build_dense_physical_context,
        (plan, frame_id),
        repetitions,
    )
    authenticated = _compile_and_measure(
        direct._build_direct_current_ontic_context,
        (
            boundary,
            request,
            compilation,
            plan,
            accepted.accepted_complete_fit,
        ),
        repetitions,
    )
    physical = _compile_and_measure(
        direct._build_from_certificate, (certificate,), repetitions
    )
    expected = protected.pop("result")
    actual = authenticated.pop("result")
    physical_result = physical.pop("result")
    return {
        "boundary": boundary_count,
        "seed": seed,
        "maximum_history_corpus": maximum,
        "untimed_input_preparation_seconds": input_preparation_seconds,
        "all_fields_equal": bool(_fields_equal(expected, actual)),
        "physical_only_fields_equal": bool(_fields_equal(expected, physical_result)),
        "protected_generic_context": protected,
        "authenticated_direct_context": authenticated,
        "precertified_physical_only": physical,
    }


def main() -> None:
    """Write one machine-readable, explicitly nonqualifying component result."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--boundary", type=int, default=51)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maximum-history", action="store_true")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    startup_seconds = time.perf_counter() - _PROCESS_START
    result = _run(
        args.boundary,
        args.seed,
        args.maximum_history,
        args.repetitions,
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    payload = {
        "status": "MEASURED_COMPONENT_DIAGNOSTIC_NOT_QUALIFYING",
        "timed_boundary": "physical-context stage only; accepted-plan construction excluded",
        "authenticated_direct_includes": (
            "coordinate, literal/copy, all-false, capacity certificates "
            "and exact support/packing"
        ),
        "precertified_physical_only_excludes": "certificate construction",
        "warmups": 1,
        "repetitions": args.repetitions,
        "startup_before_work_seconds": startup_seconds,
        "environment": bench._environment(),
        "source_hashes": {
            str(path.relative_to(_PROTOTYPE)): bench._sha256(path)
            for path in (
                _HERE / "direct_current_context.py",
                _HERE / "benchmark_direct_current_context.py",
                _CANDIDATES / "frontier-subset-dp" / "frontier_dp.py",
                _CANDIDATES / "dense-physical-mask" / "dense_mask.py",
                _CANDIDATES / "integrated-dense-engine" / "historical_dense.py",
            )
        },
        "process_max_rss_raw": int(usage.ru_maxrss),
        "process_max_rss_units": "bytes on macOS; KiB on Linux",
        "result": result,
    }
    args.output.write_text(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
