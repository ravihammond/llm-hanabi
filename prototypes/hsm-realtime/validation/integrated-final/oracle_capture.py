"""Untimed protected-oracle capture for the integrated research candidate."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from llm_hanabi.game_seed import (
    key_from_game_seed,
    runtime_key_from_game_seed,
)
from obl.obl_train.conventions.h_group.profiler.preset import (
    acting_legal_actions,
)
from obl.obl_train.conventions.h_group.profiler.transition import (
    accept_transition,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action as evaluate_protected,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay


_HERE = Path(__file__).resolve().parent
_PROTOTYPE = _HERE.parents[1]
_CANDIDATE = _PROTOTYPE / "candidates" / "integrated-retained-factorized"
_MAX_CORPUS = _PROTOTYPE / "validation" / "max-history-corpus" / "corpus.json"


def _load(path: Path, name: str):
    """Load one research module without changing package import paths."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


integrated = _load(_CANDIDATE / "integrated.py", "oracle_integrated_candidate")


def _sync(value):
    """Synchronize all array leaves before host inspection."""

    jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _sha256(path: Path) -> str:
    """Return a full-file SHA-256 digest."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(value) -> str:
    """Hash typed array leaves as a collision-resistant comparison index."""

    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(jax.device_get(value)):
        array = np.asarray(leaf)
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(array.shape).encode())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _actions(workload: str, seed: int) -> tuple[list[int], str]:
    """Load one deterministic preset or maximum-history action sequence."""

    if workload == "preset":
        game = load_trusted_preset_games(seed + 1)[seed]
        return list(game.canonical_action_ids), game.case_id
    payload = json.loads(_MAX_CORPUS.read_text())
    for game in payload["games"]:
        if int(game["game_seed"]) == seed:
            return list(game["canonical_action_ids"]), f"max-history-seed-{seed}"
    raise ValueError(f"no maximum-history seed {seed}")


def _manifest(workload: str) -> dict[str, str]:
    """Hash decisive candidate, protected, and corpus inputs."""

    repo = _PROTOTYPE.parents[1]
    paths = (
        repo / "AGENTS.md",
        repo / "CONTEXT.md",
        repo / "docs/reference/hsm-runtime-complexity-audit.md",
        repo / "src/obl/obl_train/conventions/h_group/projections/selected.py",
        repo / "src/obl/obl_train/conventions/h_group/history/interpretation.py",
        repo / "src/obl/obl_train/conventions/h_group/history/fixed_point.py",
        repo / "src/obl/obl_train/conventions/h_group/solver/solve.py",
        _CANDIDATE / "integrated.py",
        _PROTOTYPE / "candidates/chronology-retained/chronology_retained.py",
        _PROTOTYPE / "candidates/historical-factorized/adapter.py",
        _PROTOTYPE / "candidates/historical-factorized/factorized.py",
        _PROTOTYPE / "candidates/final-streaming-classifier/streaming_classifier.py",
        _HERE / "oracle_capture.py",
    )
    if workload == "max":
        paths += (_MAX_CORPUS,)
    return {str(path.relative_to(repo)): _sha256(path) for path in paths}


def _environment() -> dict[str, object]:
    """Describe the exact host and JAX backend used for capture."""

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "x64_enabled": bool(jax.config.jax_enable_x64),
    }


def _compile(lane, action, state, mcvp_enabled: bool):
    """Compile protected and candidate executables before turn capture."""

    protected = jax.jit(
        lambda current_lane, selected: evaluate_protected(
            current_lane,
            selected_action_id=selected,
            num_players=5,
            mcvp_enabled=mcvp_enabled,
        )
    )
    started = time.perf_counter()
    protected_executable = protected.lower(lane, action).compile()
    protected_compile = time.perf_counter() - started
    started = time.perf_counter()
    candidate_executable = integrated.evaluate_selected_action_jit.lower(
        lane, action, state, mcvp_enabled=mcvp_enabled
    ).compile()
    candidate_compile = time.perf_counter() - started
    return protected_executable, candidate_executable, {
        "protected_seconds": protected_compile,
        "candidate_seconds": candidate_compile,
    }


def _capture_turn(
    protected, candidate, environment, authority, lane, runtime_key,
    action_id: int, state, boundary: int,
):
    """Capture one synchronized differential and authority transition."""

    actor, legal = acting_legal_actions(environment, authority)
    action = jnp.asarray(action_id, dtype=jnp.int8)
    legal_host = np.asarray(jax.device_get(legal), dtype=np.bool_)
    action_legal = 0 <= action_id < legal_host.size and bool(legal_host[action_id])
    archive_before = _tree_digest(lane.archive)
    state_before = _tree_digest(state)
    started = time.perf_counter()
    expected = _sync(protected(lane, action))
    protected_seconds = time.perf_counter() - started
    started = time.perf_counter()
    actual = _sync(candidate(lane, action, state))
    candidate_seconds = time.perf_counter() - started
    equal = bool(expected.follows == actual.follows) and bool(
        expected.violates == actual.violates
    )
    transition = _sync(
        accept_transition(
            environment,
            CanonicalReplay(),
            authority_state=authority,
            hsm_lane=lane,
            rng=runtime_key,
            action_id=action,
        )
    )
    evidence = transition.evidence
    record = {
        "boundary": boundary,
        "actor": int(actor),
        "selected_action_id": action_id,
        "authority_legal_action_mask": legal_host.tolist(),
        "authority_action_legal": action_legal,
        "accepted": bool(evidence.accepted),
        "archive_consistent": bool(evidence.archive_consistent),
        "archive_digest_before": archive_before,
        "candidate_state_digest_before": state_before,
        "candidate_state_digest_after": _tree_digest(actual.state),
        "protected": {
            "follows": bool(expected.follows),
            "violates": bool(expected.violates),
            "seconds": protected_seconds,
        },
        "candidate": {
            "follows": bool(actual.follows),
            "violates": bool(actual.violates),
            "valid_input": bool(actual.valid_input),
            "protocol_valid": bool(actual.protocol_valid),
            "chronology_exact": bool(actual.chronology_exact),
            "accepted_complete": bool(actual.accepted_complete),
            "historical_valid": bool(actual.historical_valid),
            "current_complete": bool(actual.current_complete),
            "compact_complete": bool(actual.compact_complete),
            "seconds_diagnostic": candidate_seconds,
        },
        "exact_public_equal": equal,
    }
    return record, transition, actual.state


def _append_progress(path: Path, record: dict) -> None:
    """Persist each completed turn so a timeout cannot hide partial work."""

    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()


def _run(args) -> dict:
    """Run one complete bounded differential capture."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    actions, case_id = _actions(args.workload, args.seed)
    if args.turn_limit is not None:
        actions = actions[: args.turn_limit]
    environment = jaxmarl.make("hanabi", num_agents=5)
    reset_key = key_from_game_seed(args.seed)
    _, authority = environment.reset(reset_key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key),
        authority_state=authority,
    )
    runtime_key = runtime_key_from_game_seed(args.seed)
    state = integrated.initialize_state(lane)
    first_action = jnp.asarray(actions[0], dtype=jnp.int8)
    protected, candidate, compilation = _compile(
        lane, first_action, state, args.mcvp_enabled
    )
    progress = args.output.with_suffix(args.output.suffix + ".progress.jsonl")
    progress.unlink(missing_ok=True)
    records = []
    for boundary, action_id in enumerate(actions):
        record, transition, state = _capture_turn(
            protected, candidate, environment, authority, lane, runtime_key,
            action_id, state, boundary,
        )
        records.append(record)
        _append_progress(progress, record)
        authority = transition.authority_state
        lane = transition.hsm_lane
        runtime_key = transition.rng
        print(
            json.dumps(
                {
                    "boundary": boundary,
                    "protected_seconds": record["protected"]["seconds"],
                    "equal": record["exact_public_equal"],
                    "candidate_valid": record["candidate"]["valid_input"],
                }
            ),
            flush=True,
        )
    return {
        "status": "ORACLE_CAPTURE_COMPLETE",
        "case_id": case_id,
        "workload": args.workload,
        "game_seed": args.seed,
        "mcvp_enabled": args.mcvp_enabled,
        "turn_count": len(records),
        "all_equal": all(row["exact_public_equal"] for row in records),
        "all_candidate_valid": all(row["candidate"]["valid_input"] for row in records),
        "all_authority_valid": all(
            row["authority_action_legal"]
            and row["accepted"]
            and row["archive_consistent"]
            for row in records
        ),
        "compilation": compilation,
        "environment": _environment(),
        "source_hashes": _manifest(args.workload),
        "records": records,
    }


def main() -> None:
    """Parse one workload coordinate and write an atomic capture result."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=("preset", "max"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--turn-limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = _run(args)
    args.output.write_text(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps({key: payload[key] for key in (
        "status", "case_id", "turn_count", "all_equal",
        "all_candidate_valid", "all_authority_valid",
    )}))


if __name__ == "__main__":
    main()
