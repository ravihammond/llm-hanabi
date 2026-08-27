"""Synchronized Turn-0 frame-solver component benchmark."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import platform
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.solver.capacities import selected_runtime_shape
from obl.obl_train.conventions.h_group.solver.knowledge import solve_knowledge_frame
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    compile_action_local_plan,
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.state import initialize_solver_state
from obl.obl_train.conventions.h_group.solver.vocabulary import KnowledgeFrameKind

_ROOT = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location(
    "integrated_frame_solver", _ROOT / "frame_solver.py"
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError("cannot load frame_solver.py")
frame_solver = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(frame_solver)


def _input(seed: int):
    """Build one five-player Turn-0 protected literal plan."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = replay.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index],
        mcvp_enabled=False,
    )
    boundary = replay.prepare(lane.archive, request)
    plan = compile_action_local_plan(
        boundary.replay, request, selected_runtime_shape(5)
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        boundary.actor,
        boundary.replay.num_players,
        KnowledgeFrameKind.CURRENT_ACTOR,
    )
    return plan, frame_id, initialize_solver_state(plan)


def _percentile(samples: list[float], quantile: float) -> float:
    """Return a linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _measure(name, function, arguments, warmups: int, repetitions: int) -> dict:
    """Lower, compile, and synchronously measure one fixed executable."""

    started = time.perf_counter()
    lowered = function.lower(*arguments)
    lowering = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - started
    started = time.perf_counter()
    first = executable(*arguments)
    jax.block_until_ready(first)
    first_execution = time.perf_counter() - started
    for _ in range(warmups):
        jax.block_until_ready(executable(*arguments))
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        jax.block_until_ready(executable(*arguments))
        samples.append(time.perf_counter() - started)
    memory = executable.memory_analysis()
    return {
        "name": name,
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_post_compilation_seconds": first_execution,
        "warmups": warmups,
        "repetitions": repetitions,
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "deadline_exceedances": sum(value >= 1.0 for value in samples),
        "memory_analysis": {
            key: getattr(memory, key)
            for key in (
                "argument_size_in_bytes",
                "output_size_in_bytes",
                "alias_size_in_bytes",
                "temp_size_in_bytes",
                "generated_code_size_in_bytes",
            )
        },
    }


def main() -> None:
    """Write raw baseline and adaptive component timings."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument(
        "--output", type=Path, default=_ROOT / "results" / "frame-solver.json"
    )
    args = parser.parse_args()
    inputs = _input(args.seed)
    current = jax.jit(solve_knowledge_frame)
    adaptive = frame_solver.solve_knowledge_frame_fast_jit
    results = [
        _measure("protected_current_frame_solver", current, inputs, args.warmups, args.repetitions),
        _measure("adaptive_subset_frame_solver", adaptive, inputs, args.warmups, args.repetitions),
    ]
    payload = {
        "status": "MEASURED_COMPONENT_ONLY_NOT_END_TO_END",
        "boundary": "five-player Turn-0 literal Knowledge Frame after plan construction",
        "excluded": ["replay preparation", "plan construction", "all later selected-action stages"],
        "seed": args.seed,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "jaxlib": jax.lib.__version__,
            "backend": jax.default_backend(),
            "devices": [str(device) for device in jax.devices()],
            "x64_enabled": bool(jax.config.x64_enabled),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
