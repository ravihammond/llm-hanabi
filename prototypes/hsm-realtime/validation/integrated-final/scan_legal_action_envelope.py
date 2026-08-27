"""Scan exact current-action work over authority-legal alternatives.

This research harness deliberately does not time the selected-action path.  It
prepares the shared historical state once per replay boundary, compiles every
authority-legal selected action against that state, and records the exact
rectangle count, identity-scan cost, and backend route.  The accepted corpus
action alone advances both the authority and replay, so alternatives never
contaminate later boundary coordinates.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
from importlib.resources import files
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.conventions.h_group.profiler.preset import (
    acting_legal_actions,
)
from obl.obl_train.conventions.h_group.profiler.transition import (
    accept_transition,
    validate_transition,
)
from obl.obl_train.conventions.h_group.profiler import trusted_preset_games
from obl.obl_train.conventions.h_group.replay.limits import (
    NUM_IDENTITIES,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
)


_HERE = Path(__file__).resolve().parent
_PROTOTYPE = _HERE.parents[1]
_REPO = _PROTOTYPE.parents[1]
_CANDIDATE = _PROTOTYPE / "candidates" / "integrated-retained-factorized"
_MAX_CORPUS = _PROTOTYPE / "validation" / "max-history-corpus" / "corpus.json"
_PRESET_CORPUS = Path(
    str(
        files(trusted_preset_games.__package__).joinpath(
            "data", trusted_preset_games.PRESET_GAME_CORPUS_RESOURCE
        )
    )
)


def _load(path: Path, name: str):
    """Load one research module without changing package search paths."""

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
    _CANDIDATE / "benchmark_max_history.py", "legal_envelope_maximum"
)
integrated = maximum.integrated
fixture = maximum.fixture


class _ActionEnvelope(NamedTuple):
    """Small exact current-action compilation projection."""

    valid_input: jax.Array
    protocol_valid: jax.Array
    chronology_exact: jax.Array
    accepted_complete: jax.Array
    historical_valid: jax.Array
    historical_complete: jax.Array
    context_valid: jax.Array
    context_canonical: jax.Array
    frame_matches: jax.Array
    current_complete: jax.Array
    compact_complete: jax.Array
    all_false_plan: jax.Array
    capacity_fit: jax.Array
    gate_valid: jax.Array
    program_valid: jax.Array
    license_count: jax.Array
    predicate_set_count: jax.Array
    rectangle_count: jax.Array
    scan_cost: jax.Array
    max_axis_scan_width: jax.Array
    backend: jax.Array


def _sync(value):
    """Synchronize all JAX leaves before host inspection."""

    jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _prepare_boundary(lane, state, *, mcvp_enabled: bool):
    """Prepare the history-dependent semantics once for one boundary."""

    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=mcvp_enabled
    )
    semantics = integrated._prepare_semantics(boundary, request, state)
    return request, boundary, semantics


def _inspect_action(boundary, request, semantics, action):
    """Compile one selected action and expose its exact compact work counts."""

    current, compact, compact_fit = integrated._compile_current(
        boundary, request, semantics, action
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    classifier = integrated.historical.adapter.selected_classifier
    enabled, semantic_valid = classifier._license_semantic_gate(
        compact, frame_id, action
    )
    gates = integrated.final_streaming._LicenseGates(enabled, semantic_valid)
    program = integrated.final_streaming._compile_fast_program(
        compact, semantics.context, gates
    )
    widths = jax.lax.population_count(program.rectangle_masks).astype(jnp.int32)
    smaller = jnp.minimum(widths, NUM_IDENTITIES - widths)
    validity = semantics.chronology.validity
    context_canonical = classifier._context_is_canonical(semantics.context)
    frame_matches = semantics.context.frame_id == frame_id
    capacity_fit = integrated._capacity_fit(semantics, current, compact_fit)
    historical_dense = integrated.historical.adapter.historical_dense
    all_false = historical_dense.plan_all_false_certificate(current.finalized.plan)
    gate_valid = jnp.all(~enabled | semantic_valid)
    valid = (
        semantics.context.valid_input
        & context_canonical
        & frame_matches
        & capacity_fit
        & program.valid_input
    )
    predicted_backend = jnp.where(
        program.rectangle_count == 0,
        integrated.final_streaming.BACKEND_SCALAR,
        jnp.where(
            program.scan_cost
            <= integrated.final_streaming._AXIS_SCAN_COST_LIMIT,
            integrated.final_streaming.BACKEND_AXIS_STREAM,
            integrated.final_streaming.BACKEND_PAIR,
        ),
    ).astype(jnp.int8)
    backend = jnp.where(
        valid,
        predicted_backend,
        jnp.asarray(
            integrated.final_streaming.BACKEND_UNSUPPORTED, dtype=jnp.int8
        ),
    )
    return _ActionEnvelope(
        valid,
        validity.protocol_valid,
        validity.exact_output,
        semantics.accepted_complete,
        semantics.mistaken.valid_input,
        semantics.mistaken.within_capacity & semantics.mistaken.valid_input,
        semantics.context.valid_input,
        context_canonical,
        frame_matches,
        current.current_complete_fit,
        compact_fit,
        all_false,
        capacity_fit,
        gate_valid,
        program.valid_input,
        compact.action_licenses.count,
        compact.physical_predicate_sets.count,
        program.rectangle_count,
        program.scan_cost,
        jnp.max(jnp.where(program.rectangle_valid[:, None], smaller, 0)),
        backend,
    )


_PREPARE_JIT = jax.jit(_prepare_boundary, static_argnames=("mcvp_enabled",))
_INSPECT_JIT = jax.jit(_inspect_action)


def _tree_digest(value) -> str:
    """Hash every ordered pytree leaf, including exact dtype and shape."""

    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(jax.device_get(value)):
        try:
            array = np.asarray(leaf)
        except TypeError:
            array = np.asarray(jax.random.key_data(leaf))
        digest.update(str(array.dtype).encode() + b"\0")
        digest.update(json.dumps(array.shape).encode() + b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _scalar(value):
    """Convert one device scalar to its JSON-native Python value."""

    array = np.asarray(value)
    if array.ndim != 0:
        raise ValueError(f"expected scalar, got shape {array.shape}")
    return array.item()


def _authority_certificate(environment, authority, lane):
    """Authenticate the exact active five-player legal-action coordinate."""

    boundary = int(lane.archive.transition_count)
    acting_roster, raw_mask = acting_legal_actions(environment, authority)
    validation = _sync(
        validate_transition(
            environment,
            authority,
            lane,
            jnp.arange(48, dtype=jnp.int32),
        )
    )
    raw = np.asarray(raw_mask, dtype=bool)
    accepted = np.asarray(
        validation.action_in_range
        & validation.authority_action_legal
        & validation.physical_actor_valid
        & validation.roster_mapping_valid
        & validation.chronology_valid,
        dtype=bool,
    )
    legal_ids = np.flatnonzero(raw[:48]).astype(int).tolist()
    validated_ids = np.flatnonzero(accepted).astype(int).tolist()
    authority_terminal = bool(authority.terminal)
    archive_terminal = bool(lane.archive.terminal[boundary])
    topology_valid = (
        int(environment.num_agents) == 5
        and int(environment.hand_size) == 4
        and raw.shape == (49,)
    )
    certificate = {
        "topology_valid": topology_valid,
        "num_players": int(environment.num_agents),
        "hand_size": int(environment.hand_size),
        "action_count": int(raw.size),
        "physical_actor_valid": bool(validation.physical_actor_valid),
        "physical_actor": int(validation.physical_actor),
        "archive_actor": int(validation.archive_actor),
        "roster_mapping_valid": bool(validation.roster_mapping_valid),
        "acting_roster_player": int(acting_roster),
        "validator_roster_player": int(validation.acting_roster_player),
        "chronology_valid": bool(validation.chronology_valid),
        "authority_turn": int(validation.pre_authority_turn),
        "archive_transition_count": int(validation.pre_transition_count),
        "authority_terminal": authority_terminal,
        "archive_terminal": archive_terminal,
        "active_selected_boundary": not authority_terminal and not archive_terminal,
        "acting_noop_false": raw.shape == (49,) and not bool(raw[48]),
        "raw_authority_mask": raw.astype(int).tolist(),
        "validator_accepted_mask_0_47": accepted.astype(int).tolist(),
        "action_set_matches_validator": legal_ids == validated_ids,
        "action_order": "numeric_action_id_order",
    }
    required = (
        topology_valid
        and certificate["physical_actor_valid"]
        and certificate["roster_mapping_valid"]
        and certificate["chronology_valid"]
        and certificate["active_selected_boundary"]
        and certificate["acting_noop_false"]
        and certificate["action_set_matches_validator"]
        and certificate["acting_roster_player"]
        == certificate["validator_roster_player"]
        and certificate["authority_turn"] == boundary
        and certificate["archive_transition_count"] == boundary
    )
    certificate["certificate_valid"] = required
    if not required:
        raise ValueError(f"invalid authority certificate at boundary {boundary}")
    return legal_ids, certificate


def _environment_and_lane(kind: str, seed: int):
    """Create matching authority and replay owners at boundary zero."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    reset_key = key_from_game_seed(seed)
    _, authority = environment.reset(reset_key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key), authority_state=authority
    )
    runtime_key = (
        runtime_key_from_game_seed(seed) if kind == "preset" else reset_key
    )
    contract = (
        "runtime_key_from_game_seed"
        if kind == "preset"
        else "max_generator_reset_key"
    )
    return environment, authority, replay, lane, runtime_key, contract


def _actions(kind: str, seed: int) -> list[int]:
    """Load one trusted accepted-action sequence."""

    if kind == "preset":
        return list(
            fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
        )
    return maximum._load_actions(seed)


def _transition_evidence(evidence) -> dict[str, object]:
    """Serialize every protected accepted-transition certificate field."""

    return {
        name: _scalar(value)
        for name, value in zip(evidence._fields, evidence, strict=True)
    }


def _row(action_id: int, value: _ActionEnvelope) -> dict[str, object]:
    """Convert one synchronized action envelope to JSON-safe scalars."""

    return {
        "selected_action_id": action_id,
        "valid_input": bool(value.valid_input),
        "protocol_valid": bool(value.protocol_valid),
        "chronology_exact": bool(value.chronology_exact),
        "accepted_complete": bool(value.accepted_complete),
        "historical_valid": bool(value.historical_valid),
        "historical_complete": bool(value.historical_complete),
        "context_valid": bool(value.context_valid),
        "context_canonical": bool(value.context_canonical),
        "frame_matches": bool(value.frame_matches),
        "current_complete": bool(value.current_complete),
        "compact_complete": bool(value.compact_complete),
        "all_false_plan": bool(value.all_false_plan),
        "capacity_fit": bool(value.capacity_fit),
        "gate_valid": bool(value.gate_valid),
        "program_valid": bool(value.program_valid),
        "license_count": int(value.license_count),
        "predicate_set_count": int(value.predicate_set_count),
        "rectangle_count": int(value.rectangle_count),
        "scan_cost": int(value.scan_cost),
        "max_axis_scan_width": int(value.max_axis_scan_width),
        "backend": int(value.backend),
    }


def _inspect_boundary(
    boundary_index, accepted_action, legal_ids, certificate, lane, state, mcvp_enabled
):
    """Inspect all legal alternatives without changing incoming owners."""

    archive_before = _tree_digest(lane.archive)
    state_before = _tree_digest(state)
    request, boundary, semantics = _sync(
        _PREPARE_JIT(lane, state, mcvp_enabled=mcvp_enabled)
    )
    coordinate = {
        "request_target_boundary": int(request.target_boundary),
        "request_evidence_boundary": int(request.evidence_boundary),
        "request_perspective_player": int(request.perspective_player),
        "prepared_boundary_active": bool(boundary.active),
    }
    coordinate["selected_coordinate_valid"] = (
        coordinate["request_target_boundary"] == boundary_index
        and coordinate["request_evidence_boundary"] == boundary_index
        and coordinate["request_perspective_player"] == certificate["archive_actor"]
        and coordinate["prepared_boundary_active"]
    )
    if not coordinate["selected_coordinate_valid"]:
        raise ValueError(f"selected coordinate mismatch at B{boundary_index}")
    alternatives = [
        _row(
            action_id,
            _sync(
                _INSPECT_JIT(
                    boundary,
                    request,
                    semantics,
                    jnp.asarray(action_id, dtype=jnp.int8),
                )
            ),
        )
        for action_id in legal_ids
    ]
    archive_after = _tree_digest(lane.archive)
    state_after = _tree_digest(state)
    return {
        "boundary": boundary_index,
        "accepted_action_id": accepted_action,
        "legal_action_count": len(legal_ids),
        "authority_certificate": certificate,
        "selected_coordinate": coordinate,
        "accepted_prefix": np.asarray(
            lane.archive.transition_action_id[:boundary_index]
        ).astype(int).tolist(),
        "archive_sha256_before": archive_before,
        "archive_sha256_after": archive_after,
        "state_sha256_before": state_before,
        "state_sha256_after": state_after,
        "counterfactual_inputs_unchanged": (
            archive_before == archive_after and state_before == state_after
        ),
        "alternatives": alternatives,
    }


def _advance_selected(environment, replay, authority, lane, rng, state, action, mcvp):
    """Evaluate and accept only the corpus action, returning exact evidence."""

    selected = jnp.asarray(action, dtype=jnp.int8)
    chosen = _sync(
        integrated.evaluate_selected_action_jit(
            lane, selected, state, mcvp_enabled=mcvp
        )
    )
    if not bool(chosen.valid_input):
        raise ValueError("candidate rejected the trusted selected action")
    accepted = _sync(
        accept_transition(
            environment,
            replay,
            authority_state=authority,
            hsm_lane=lane,
            rng=rng,
            action_id=selected.astype(jnp.int32),
        )
    )
    evidence = _transition_evidence(accepted.evidence)
    if not evidence["accepted"] or not evidence["archive_consistent"]:
        raise ValueError("authority/replay rejected the trusted selected action")
    selected_evidence = {
        "follows": bool(chosen.follows),
        "violates": bool(chosen.violates),
        "valid_input": bool(chosen.valid_input),
        "protocol_valid": bool(chosen.protocol_valid),
        "chronology_exact": bool(chosen.chronology_exact),
        "accepted_complete": bool(chosen.accepted_complete),
        "historical_valid": bool(chosen.historical_valid),
        "current_complete": bool(chosen.current_complete),
        "compact_complete": bool(chosen.compact_complete),
    }
    return (
        accepted.authority_state,
        accepted.hsm_lane,
        accepted.rng,
        chosen.state,
        {"selected_evaluation": selected_evidence, "acceptance": evidence},
    )


def _scan_game(
    kind: str,
    seed: int,
    mcvp_enabled: bool,
    turn_limit: int | None,
    inspected_boundaries: frozenset[int] | None,
):
    """Scan alternatives while advancing only certificate-backed corpus actions."""

    values = _environment_and_lane(kind, seed)
    environment, authority, replay, lane, rng, rng_contract = values
    full_actions = _actions(kind, seed)
    actions = full_actions if turn_limit is None else full_actions[:turn_limit]
    state = integrated.initialize_state(lane)
    turns, transitions = [], []
    for boundary_index, accepted_action in enumerate(actions):
        legal_ids, certificate = _authority_certificate(environment, authority, lane)
        if accepted_action not in legal_ids:
            raise ValueError(
                f"{kind} seed {seed} B{boundary_index} action is not authority legal"
            )
        if inspected_boundaries is None or boundary_index in inspected_boundaries:
            turns.append(
                _inspect_boundary(
                    boundary_index,
                    accepted_action,
                    legal_ids,
                    certificate,
                    lane,
                    state,
                    mcvp_enabled,
                )
            )
        authority, lane, rng, state, evidence = _advance_selected(
            environment,
            replay,
            authority,
            lane,
            rng,
            state,
            accepted_action,
            mcvp_enabled,
        )
        transitions.append({"boundary": boundary_index, **evidence})
    requested = (
        set(range(len(actions)))
        if inspected_boundaries is None
        else set(inspected_boundaries)
    )
    observed = {turn["boundary"] for turn in turns}
    final_boundary = int(lane.archive.transition_count)
    archive_terminal = bool(lane.archive.terminal[final_boundary])
    terminal_matches = bool(authority.terminal) == archive_terminal
    if kind == "max" and turn_limit is None:
        if not bool(authority.terminal) or not terminal_matches:
            raise ValueError(f"complete max seed {seed} did not terminate consistently")
    return {
        "kind": kind,
        "seed": seed,
        "rng_contract": rng_contract,
        "corpus_action_count": len(full_actions),
        "executed_action_count": len(actions),
        "corpus_actions_sha256": hashlib.sha256(
            json.dumps(full_actions, separators=(",", ":")).encode()
        ).hexdigest(),
        "inspection": {
            "requested_boundaries": sorted(requested),
            "observed_boundaries": sorted(observed),
            "missing_boundaries": sorted(requested - observed),
        },
        "accepted_transitions": transitions,
        "final": {
            "authority_terminal": bool(authority.terminal),
            "archive_terminal": archive_terminal,
            "terminal_matches": terminal_matches,
            "transition_count": final_boundary,
            "archive_sha256": _tree_digest(lane.archive),
            "retained_state_sha256": _tree_digest(state),
        },
        "turns": turns,
    }


def _maximum(rows: list[dict], field: str) -> dict[str, object]:
    """Return one maximum, its match count, and a bounded coordinate sample."""

    value = max(row[field] for row in rows)
    matching = [row for row in rows if row[field] == value]
    return {
        "value": value,
        "coordinate_count": len(matching),
        "coordinates": [
            {
                "kind": row["kind"],
                "seed": row["seed"],
                "boundary": row["boundary"],
                "selected_action_id": row["selected_action_id"],
            }
            for row in matching[:20]
        ],
        "coordinates_truncated": len(matching) > 20,
    }


def _summary(games: list[dict]) -> dict[str, object]:
    """Summarize the legal-action envelope without converting it to a claim."""

    rows = [
        {
            "kind": game["kind"],
            "seed": game["seed"],
            "boundary": turn["boundary"],
            **alternative,
        }
        for game in games
        for turn in game["turns"]
        for alternative in turn["alternatives"]
    ]
    if not rows:
        raise ValueError("the requested boundary subset inspected no legal actions")
    fields = (
        "license_count",
        "predicate_set_count",
        "rectangle_count",
        "scan_cost",
        "max_axis_scan_width",
        "backend",
    )
    return {
        "scope": "FINITE_CORPUS_BOUNDARY_WORK_SAMPLE",
        "inspected_turn_count": sum(len(game["turns"]) for game in games),
        "legal_selected_action_count": len(rows),
        "all_valid": all(row["valid_input"] for row in rows),
        "all_authority_certificates_valid": all(
            turn["authority_certificate"]["certificate_valid"]
            for game in games
            for turn in game["turns"]
        ),
        "all_counterfactual_inputs_unchanged": all(
            turn["counterfactual_inputs_unchanged"]
            for game in games
            for turn in game["turns"]
        ),
        "missing_boundary_count": sum(
            len(game["inspection"]["missing_boundaries"]) for game in games
        ),
        "pair_action_count": sum(
            row["valid_input"]
            and row["backend"] == integrated.final_streaming.BACKEND_PAIR
            for row in rows
        ),
        "maxima": {field: _maximum(rows, field) for field in fields},
    }


def _sha256(path: Path) -> str:
    """Hash one source or corpus file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*arguments: str) -> str:
    """Return one exact read-only Git coordinate."""

    result = subprocess.run(
        ("git", *arguments),
        cwd=_REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.rstrip("\n")


def _manifest_paths(kinds: frozenset[str]) -> tuple[Path, ...]:
    """Return a conservative transitive executable/corpus source closure."""

    paths = list((_REPO / "src/obl/obl_train/conventions/h_group").rglob("*.py"))
    paths.extend((_REPO / "src/obl/obl_train/conventions/h_group").rglob("*.json"))
    for name in (
        "chronology-retained",
        "chronology-direct",
        "frontier-subset-dp",
        "historical-factorized",
        "integrated-dense-engine",
        "integrated-retained-factorized",
        "dense-physical-mask",
        "sparse-rectangle-backend",
        "final-streaming-classifier",
    ):
        paths.extend((_PROTOTYPE / "candidates" / name).rglob("*.py"))
    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    jaxmarl_root = Path(jaxmarl.__file__).resolve().parent
    paths.extend((jaxmarl_root / "environments" / "hanabi").rglob("*.py"))
    paths.extend(
        (
            Path(__file__).resolve(),
            _REPO / "AGENTS.md",
            _REPO / "CONTEXT.md",
            _REPO / "pyproject.toml",
            _REPO / "uv.lock",
            _REPO / "src/llm_hanabi/game_seed.py",
            _REPO / "docs/reference/hsm-runtime-complexity-audit.md",
            _REPO
            / "docs/adr"
            / (
                "0024-h-group-supports-three-workflows-through-two-"
                "semantic-operations.md"
            ),
        )
    )
    if "preset" in kinds:
        paths.append(_PRESET_CORPUS)
    if "max" in kinds:
        paths.append(_MAX_CORPUS)
    return tuple(sorted({path.resolve() for path in paths if path.exists()}))


def _manifest(kinds: frozenset[str]) -> dict[str, object]:
    """Hash sources and record the exact Git/environment invocation state."""

    def label(path: Path) -> str:
        try:
            return str(path.relative_to(_REPO))
        except ValueError:
            return f"external:{path}"

    hashes = {
        label(path): _sha256(path) for path in _manifest_paths(kinds)
    }
    digest = hashlib.sha256()
    for name, value in sorted(hashes.items()):
        digest.update(name.encode() + b"\0" + value.encode() + b"\n")
    flags = (
        "JAX_ENABLE_X64",
        "JAX_PLATFORM_NAME",
        "XLA_FLAGS",
        "OMP_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    )
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "git_dirty_snapshot": _git(
            "status", "--porcelain=v1", "--untracked-files=all"
        ).splitlines(),
        "manifest_sha256": digest.hexdigest(),
        "sha256": hashes,
        "command": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "environment_flags": {name: os.environ.get(name) for name in flags},
    }


def _write(path: Path, payload: dict[str, object]) -> None:
    """Persist one compact JSON object atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(rendered + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _environment() -> dict[str, object]:
    """Describe the JAX host used for the diagnostic scan."""

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "x64_enabled": bool(jax.config.x64_enabled),
    }


def _seed_values(raw: str) -> list[int]:
    """Parse a comma-separated seed list."""

    return [int(value) for value in raw.split(",") if value]


def main() -> None:
    """Run the requested legal-action envelope and persist compact raw data."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--preset-seeds", default="0")
    parser.add_argument("--max-seeds", default="")
    parser.add_argument("--turn-limit", type=int)
    parser.add_argument(
        "--inspect-boundaries",
        help="optional comma-separated boundary subset; other turns only advance",
    )
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    preset_seeds = _seed_values(args.preset_seeds)
    max_seeds = _seed_values(args.max_seeds)
    if not preset_seeds and not max_seeds:
        parser.error("at least one preset or max seed is required")
    if args.turn_limit is not None and args.turn_limit < 0:
        parser.error("turn limit must be nonnegative")
    inspected = (
        None
        if args.inspect_boundaries is None
        else frozenset(_seed_values(args.inspect_boundaries))
    )
    kinds = frozenset(
        name
        for name, seeds in (("preset", preset_seeds), ("max", max_seeds))
        if seeds
    )
    source_paths = _manifest_paths(kinds)
    if args.output.resolve() in source_paths:
        parser.error("output path must not overwrite a source or corpus input")
    manifest_before = _manifest(kinds)
    games = [
        _scan_game("preset", seed, args.mcvp_enabled, args.turn_limit, inspected)
        for seed in preset_seeds
    ] + [
        _scan_game("max", seed, args.mcvp_enabled, args.turn_limit, inspected)
        for seed in max_seeds
    ]
    manifest_after = _manifest(kinds)
    unchanged = manifest_before == manifest_after
    corpora = {}
    if preset_seeds:
        corpora["preset"] = {
            "corpus_id": trusted_preset_games.PRESET_GAME_CORPUS_ID,
            "corpus_version": trusted_preset_games.PRESET_GAME_CORPUS_VERSION,
            "path": str(_PRESET_CORPUS.relative_to(_REPO)),
            "sha256": _sha256(_PRESET_CORPUS),
            "seeds": preset_seeds,
        }
    if max_seeds:
        corpora["max"] = {
            "path": str(_MAX_CORPUS.relative_to(_REPO)),
            "sha256": _sha256(_MAX_CORPUS),
            "seeds": max_seeds,
        }
    result = {
        "schema": "hsm-legal-action-work-sample-v2",
        "status": (
            "MEASURED_FINITE_CORPUS_WORK_SAMPLE_NOT_LATENCY_OR_PARITY_EVIDENCE"
            if unchanged
            else "FAILED_PROVENANCE"
        ),
        "mcvp_enabled": args.mcvp_enabled,
        "turn_limit": args.turn_limit,
        "preset_seeds": preset_seeds,
        "max_seeds": max_seeds,
        "requested_inspected_boundaries": (
            None if inspected is None else sorted(inspected)
        ),
        "environment": _environment(),
        "corpora": corpora,
        "source_manifest_before": manifest_before,
        "source_manifest_after": manifest_after,
        "source_manifest_unchanged": unchanged,
    }
    if unchanged:
        result["summary"] = _summary(games)
        result["games"] = games
    _write(args.output, result)
    if not unchanged:
        raise SystemExit("source/corpus/Git coordinate changed during scan")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
