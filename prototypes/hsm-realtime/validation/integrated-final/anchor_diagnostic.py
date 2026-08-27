"""Targeted five-player ambiguous/search-heavy anchor diagnostics."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action as evaluate_protected,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay


_HERE = Path(__file__).resolve().parent
_CASES = {
    "p5-b1-ambiguous": {"seed": 18750, "prefix": (4,), "selected": 4},
    "p5-b2-search-heavy": {"seed": 18755, "prefix": (4, 4), "selected": 4},
}


def _load(path: Path, name: str):
    """Load one research helper without mutating package paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


inspect = _load(_HERE / "inspect_envelope.py", "anchor_envelope_helpers")
integrated = inspect.integrated
bench = inspect.maximum.bench


def _initial_lane(seed: int):
    """Initialize the exact public Game Seed archive coordinate."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    return replay, lane


def _coordinate(case: dict, mcvp_enabled: bool):
    """Build retained state after the exact archive prefix."""

    replay, lane = _initial_lane(case["seed"])
    state = integrated.initialize_state(lane)
    first = jnp.asarray(case["prefix"][0], dtype=jnp.int8)
    executable = integrated.evaluate_selected_action_jit.lower(
        lane, first, state, mcvp_enabled=mcvp_enabled
    ).compile()
    for action_id in case["prefix"]:
        action = jnp.asarray(action_id, dtype=jnp.int8)
        result = bench._sync(executable(lane, action, state))
        if not bool(result.valid_input):
            raise AssertionError("candidate invalid while building anchor prefix")
        state = result.state
        lane = bench._sync(replay.advance(lane, selected_action_id=action))
    return lane, jnp.asarray(case["selected"], dtype=jnp.int8), state, executable


def _protected(lane, action, mcvp_enabled: bool) -> dict:
    """Compile and run the read-only protected public oracle once."""

    function = jax.jit(
        lambda current, selected: evaluate_protected(
            current,
            selected_action_id=selected,
            num_players=5,
            mcvp_enabled=mcvp_enabled,
        )
    )
    started = time.perf_counter()
    executable = function.lower(lane, action).compile()
    compilation = time.perf_counter() - started
    started = time.perf_counter()
    result = bench._sync(executable(lane, action))
    return {
        "follows": bool(result.follows),
        "violates": bool(result.violates),
        "compilation_seconds": compilation,
        "execution_seconds": time.perf_counter() - started,
    }


def _run(case_id: str, repetitions: int, mcvp_enabled: bool, oracle: bool):
    """Measure one candidate anchor and expose its exact backend envelope."""

    case = _CASES[case_id]
    lane, action, state, executable = _coordinate(case, mcvp_enabled)
    result, stats = inspect.maximum.bench._timed_call(
        executable, lane, action, state
    )
    samples = [stats]
    for _ in range(repetitions - 1):
        result, elapsed = bench._timed_call(executable, lane, action, state)
        samples.append(elapsed)
    inspected = bench._sync(
        jax.jit(inspect._inspect_turn, static_argnames=("mcvp_enabled",))(
            lane, action, state, mcvp_enabled=mcvp_enabled
        )
    )
    protected = _protected(lane, action, mcvp_enabled) if oracle else None
    return {
        "case_id": case_id,
        "seed": case["seed"],
        "boundary": len(case["prefix"]),
        "prefix": list(case["prefix"]),
        "selected_action_id": case["selected"],
        "mcvp_enabled": mcvp_enabled,
        "candidate": {
            "valid_input": bool(result.valid_input),
            "follows": bool(result.follows),
            "violates": bool(result.violates),
            **bench._stats(samples),
        },
        "protected": protected,
        "public_equal": (
            protected is None
            or (
                protected["follows"] == bool(result.follows)
                and protected["violates"] == bool(result.violates)
            )
        ),
        "envelope": {
            "history_positive": bool(inspected.history_positive),
            "history_descriptor_count": int(inspected.history_descriptor_count),
            "history_max_root_rank": int(inspected.history_max_root_rank),
            "history_max_root_scan_cost": int(inspected.history_max_root_scan_cost),
            "history_pair_root_count": int(inspected.history_pair_root_count),
            "current_rectangle_count": int(inspected.current_rectangle_count),
            "current_scan_cost": int(inspected.current_scan_cost),
            "current_backend": int(inspected.current_backend),
        },
    }


def main() -> None:
    """Run one named repository anchor and persist one-line JSON."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(_CASES), required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--protected", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "status": "MEASURED_TARGETED_ANCHOR_NOT_QUALIFYING",
        "result": _run(
            args.case, args.repetitions, args.mcvp_enabled, args.protected
        ),
    }
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
