"""Untimed all-legal-action scanner for the frozen streaming finalist.

The top-level process is a standard-library-only supervisor.  It fingerprints
the declared executable/input closure before spawning a fresh worker.  Only
that worker imports JAX, JAXMARL, protected HSM modules, and the candidate.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace


_HERE = Path(__file__).resolve().parent
_CONTRACT_PATH = _HERE / "scanner_contract.py"
_CORPUS_PATH = _HERE / "scanner_corpus.py"
_GUARD_PATH = _HERE / "scanner_guard.py"
_RECORDS_PATH = _HERE / "scanner_records.py"
_VALIDATION_PATH = _HERE / "scanner_validation.py"
_FINALIST_PATH = (
    _HERE.parents[1] / "candidates/integrated-streaming-finalist/integrated.py"
)
_DETAIL_FIELDS = (
    "request_target_boundary",
    "request_evidence_boundary",
    "request_perspective_player",
    "prepared_boundary_active",
    "context_canonical",
    "frame_matches",
    "all_false_plan",
    "license_semantic_gate_valid",
    "program_valid",
    "license_count",
    "predicate_set_count",
    "program_rectangle_count",
    "program_scan_cost",
    "max_axis_scan_width",
    "disabled_source_count",
    "fold_satisfiable",
    "fold_universal_rule_violation",
    "fold_universal_final_violation",
    "result_state_tree_structure_matches_private",
    "result_state_matches_private_adoption",
    "same_call_projection_matches",
)
_RESULT_FIELDS = (
    "follows",
    "violates",
    "valid_input",
    "state",
    "action_valid",
    "protocol_valid",
    "chronology_exact",
    "direct_context_valid",
    "accepted_complete",
    "historical_valid",
    "historical_complete",
    "current_complete",
    "compact_complete",
    "plan_complete",
    "used_full_rebuild",
    "solved_root_count",
    "historical_pass_count",
    "current_rectangle_count",
    "current_scan_cost",
    "current_backend_id",
)


def _load_stdlib_module(path: Path, name: str):
    """Load one local standard-library-only helper by exact path."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != path.resolve():
            raise ImportError(f"module {name} is owned by {loaded}, not {path}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract = _load_stdlib_module(_CONTRACT_PATH, "streaming_scanner_contract")
corpus = _load_stdlib_module(_CORPUS_PATH, "streaming_scanner_corpus")
guard = _load_stdlib_module(_GUARD_PATH, "streaming_scanner_guard")
records = _load_stdlib_module(_RECORDS_PATH, "streaming_scanner_records")
validation = _load_stdlib_module(
    _VALIDATION_PATH, "streaming_scanner_validation"
)


def _load_runtime_module(path: Path, name: str):
    """Load a worker-only module and reject module-name path substitution."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != path.resolve():
            raise ImportError(f"module {name} is owned by {loaded}, not {path}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_worker_runtime(manifest):
    """Import the measured authority/candidate closure after manifest proof."""

    jax = importlib.import_module("jax")
    jnp = importlib.import_module("jax.numpy")
    jaxmarl = importlib.import_module("jaxmarl")
    for name in (
        "jaxmarl.registration",
        "jaxmarl.environments.hanabi.hanabi",
        "jaxmarl.environments.hanabi.hanabi_game",
        "llm_hanabi.game_seed_contract",
    ):
        importlib.import_module(name)
    np = importlib.import_module("numpy")
    seeds = importlib.import_module("llm_hanabi.game_seed")
    preset = importlib.import_module(
        "obl.obl_train.conventions.h_group.profiler.preset"
    )
    transition = importlib.import_module(
        "obl.obl_train.conventions.h_group.profiler.transition"
    )
    trusted = importlib.import_module(
        "obl.obl_train.conventions.h_group.profiler.trusted_preset_games"
    )
    replay = importlib.import_module("obl.obl_train.conventions.h_group.replay")
    limits = importlib.import_module("obl.obl_train.conventions.h_group.replay.limits")
    plans = importlib.import_module(
        "obl.obl_train.conventions.h_group.solver.plan_compilation"
    )
    vocabulary = importlib.import_module(
        "obl.obl_train.conventions.h_group.solver.vocabulary"
    )
    integrated = _load_runtime_module(
        _FINALIST_PATH, "legal_envelope_integrated_streaming_finalist"
    )
    if Path(integrated.__file__).resolve() != _FINALIST_PATH.resolve():
        raise ImportError("current finalist module path substitution")
    return SimpleNamespace(
        jax=jax,
        jnp=jnp,
        jaxmarl=jaxmarl,
        np=np,
        key_from_game_seed=seeds.key_from_game_seed,
        runtime_key_from_game_seed=seeds.runtime_key_from_game_seed,
        acting_legal_actions=preset.acting_legal_actions,
        accept_transition=transition.accept_transition,
        validate_transition=transition.validate_transition,
        trusted_preset_games=trusted,
        CanonicalReplay=replay.CanonicalReplay,
        NUM_IDENTITIES=limits.NUM_IDENTITIES,
        knowledge_frame_id=plans.knowledge_frame_id,
        KnowledgeFrameKind=vocabulary.KnowledgeFrameKind,
        integrated=integrated,
        manifest=manifest,
        module_owners_pre_scan=guard.imported_module_owners(contract, manifest),
    )


def _sync(rt, value):
    """Synchronize every JAX leaf before host inspection."""

    rt.jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _scalar(rt, value):
    """Convert one device scalar to a JSON-native Python scalar."""

    array = rt.np.asarray(value)
    if array.ndim != 0:
        raise ValueError(f"expected scalar, got {array.shape}")
    return array.item()


def _json_value(rt, value):
    """Convert one scalar or fixed vector to JSON-native values."""

    array = rt.np.asarray(value)
    return array.item() if array.ndim == 0 else array.tolist()


def _tree_digest(rt, value) -> str:
    """Index an exact typed pytree without treating the digest as equality."""

    digest = hashlib.sha256()
    paths, structure = rt.jax.tree_util.tree_flatten_with_path(
        rt.jax.device_get(value)
    )
    digest.update(str(structure).encode() + b"\0")
    for path, leaf in paths:
        try:
            array = rt.np.asarray(leaf)
        except TypeError:
            array = rt.np.asarray(rt.jax.random.key_data(leaf))
        digest.update(rt.jax.tree_util.keystr(path).encode() + b"\0")
        digest.update(str(array.dtype).encode() + b"\0")
        digest.update(json.dumps(array.shape).encode() + b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _tree_metadata(rt, value) -> dict[str, object]:
    """Serialize explicit pytree structure and typed leaf paths."""

    paths, structure = rt.jax.tree_util.tree_flatten_with_path(
        rt.jax.device_get(value)
    )
    leaves = []
    for path, leaf in paths:
        try:
            array = rt.np.asarray(leaf)
        except TypeError:
            array = rt.np.asarray(rt.jax.random.key_data(leaf))
        leaves.append(
            {
                "path": rt.jax.tree_util.keystr(path),
                "dtype": str(array.dtype),
                "shape": list(array.shape),
            }
        )
    return {"tree_structure": str(structure), "leaves": leaves}


def _tree_equal(rt, left, right) -> bool:
    """Perform lossless leafwise equality, including pytree structure."""

    if rt.jax.tree_util.tree_structure(left) != rt.jax.tree_util.tree_structure(right):
        return False
    comparisons = rt.jax.tree.map(rt.jnp.array_equal, left, right)
    return bool(rt.jax.tree_util.tree_all(comparisons))


def _projection_matches(
    result, fold, action_valid, validity, semantics, mistaken, current,
    compact_fit, plan_complete, state_matches,
):
    """Compare every public result field with the private same-call path."""

    historical_complete = mistaken.within_capacity & mistaken.valid_input
    return (
        (result.follows == fold.final_follow)
        & (result.violates == fold.final_violation)
        & (result.valid_input == fold.valid_input)
        & (result.action_valid == action_valid)
        & (result.protocol_valid == validity.protocol_valid)
        & (result.chronology_exact == validity.exact_output)
        & (result.direct_context_valid == semantics.context.valid_input)
        & (result.accepted_complete == semantics.accepted_complete)
        & (result.historical_valid == mistaken.valid_input)
        & (result.historical_complete == historical_complete)
        & (result.current_complete == current.current_complete_fit)
        & (result.compact_complete == compact_fit)
        & (result.plan_complete == plan_complete)
        & (result.used_full_rebuild == validity.used_full_rebuild)
        & (result.solved_root_count == validity.solved_root_count)
        & (result.historical_pass_count == mistaken.pass_count)
        & (result.current_rectangle_count == fold.rectangle_count)
        & (result.current_scan_cost == fold.scan_cost)
        & (result.current_backend_id == fold.backend_id)
        & state_matches
    )


def _audit_detail(
    rt, request, boundary, classifier, semantics, frame_id, all_false,
    semantic_valid, program, compact, smaller, mistaken, fold,
    state_structure_matches, state_matches, projection_matches,
):
    """Project private proof flags and work counters in fixed field order."""

    jnp = rt.jnp
    return (
        request.target_boundary, request.evidence_boundary,
        request.perspective_player, boundary.active,
        classifier._context_is_canonical(semantics.context),
        semantics.context.frame_id == frame_id, all_false, semantic_valid,
        program.valid_input, compact.action_licenses.count,
        compact.physical_predicate_sets.count, program.rectangle_count,
        program.scan_cost,
        jnp.max(jnp.where(program.rectangle_valid[:, None], smaller, 0)),
        jnp.sum(mistaken.resolution.disabled_sources, dtype=jnp.int32),
        fold.satisfiable, fold.universal_rule_violation,
        fold.universal_final_violation, jnp.asarray(state_structure_matches),
        state_matches, projection_matches,
    )


def _make_same_call_executable(rt, mcvp_enabled: bool):
    """Compile the public scalar seam plus a same-coordinate audit projection."""

    integrated = rt.integrated
    jnp = rt.jnp

    def evaluate(lane, action, state):
        result = integrated.evaluate_selected_action(
            lane, action, state, mcvp_enabled=mcvp_enabled
        )
        request, boundary = integrated._request_and_boundary(
            lane, mcvp_enabled=mcvp_enabled
        )
        chronology = integrated.chronology_retained.compile_chronological_knowledge_retained(
            boundary, request, state, integrated._SHAPE
        )
        atomic = integrated._atomic_inputs(boundary, request, chronology)
        mistaken = integrated._resolve_mistaken_streaming(request, atomic)
        semantics = integrated._PreparedSemanticState(
            chronology, atomic.history, atomic.context, mistaken, atomic.accepted_complete
        )
        current, compact, compact_fit = integrated._compile_current(
            boundary, request, semantics, action
        )
        frame_id = rt.knowledge_frame_id(
            request.target_boundary,
            request.perspective_player,
            boundary.replay.num_players,
            rt.KnowledgeFrameKind.ONTIC,
        )
        action_valid = (action >= 0) & (action < request.noop_action_id)
        plan_complete = integrated._capacity_fit(
            semantics, current, compact_fit, action_valid
        )
        classifier = integrated.historical_adapter.selected_classifier
        enabled, semantic_valid = classifier._license_semantic_gate(
            compact, frame_id, action
        )
        gates = integrated.final_streaming._LicenseGates(enabled, semantic_valid)
        program = integrated.final_streaming._compile_fast_program(
            compact, semantics.context, gates
        )
        fold = integrated._classify_current(
            compact, semantics.context, frame_id, action, plan_complete
        )
        expected_state = integrated._adopt_state(
            fold.valid_input, chronology.state, state
        )
        state_structure_matches = (
            rt.jax.tree_util.tree_structure(result.state)
            == rt.jax.tree_util.tree_structure(expected_state)
        )
        state_equality_leaves = rt.jax.tree_util.tree_leaves(
            rt.jax.tree.map(jnp.array_equal, result.state, expected_state)
        )
        state_matches = (
            jnp.all(jnp.stack(state_equality_leaves))
            if state_structure_matches and state_equality_leaves
            else jnp.asarray(state_structure_matches)
        )
        widths = rt.jax.lax.population_count(program.rectangle_masks).astype(jnp.int32)
        smaller = jnp.minimum(widths, rt.NUM_IDENTITIES - widths)
        all_false = integrated.historical_adapter.historical_dense.plan_all_false_certificate(
            current.finalized.plan
        )
        validity = chronology.validity
        projection_matches = _projection_matches(
            result, fold, action_valid, validity, semantics, mistaken, current,
            compact_fit, plan_complete, state_matches,
        )
        detail = _audit_detail(
            rt, request, boundary, classifier, semantics, frame_id, all_false,
            semantic_valid, program, compact, smaller, mistaken, fold,
            state_structure_matches, state_matches, projection_matches,
        )
        return result, detail

    return rt.jax.jit(evaluate)


def _authority_certificate(rt, environment, authority, lane):
    """Authenticate the exact active five-player legal-action coordinate."""

    boundary = int(lane.archive.transition_count)
    acting_roster, raw_mask = rt.acting_legal_actions(environment, authority)
    validation = _sync(
        rt,
        rt.validate_transition(
            environment,
            authority,
            lane,
            rt.jnp.arange(48, dtype=rt.jnp.int32),
        ),
    )
    raw = rt.np.asarray(raw_mask, dtype=bool)
    accepted = rt.np.asarray(
        validation.action_in_range
        & validation.authority_action_legal
        & validation.physical_actor_valid
        & validation.roster_mapping_valid
        & validation.chronology_valid,
        dtype=bool,
    )
    legal_ids = rt.np.flatnonzero(raw[:48]).astype(int).tolist()
    validated_ids = rt.np.flatnonzero(accepted).astype(int).tolist()
    authority_terminal = bool(authority.terminal)
    archive_terminal = bool(lane.archive.terminal[boundary])
    seat_order = rt.np.asarray(authority.seat_order).astype(int).tolist()
    topology = int(environment.num_agents) == 5 and int(environment.hand_size) == 4
    certificate = {
        "topology_valid": topology and raw.shape == (49,),
        "num_players": int(environment.num_agents),
        "hand_size": int(environment.hand_size),
        "action_count": int(raw.size),
        "seat_order": seat_order,
        "seat_order_is_permutation": sorted(seat_order) == list(range(5)),
        "archive_generation_id": int(lane.archive.generation_id),
        "physical_actor_valid": bool(validation.physical_actor_valid),
        "physical_actor": int(validation.physical_actor),
        "archive_actor": int(validation.archive_actor),
        "physical_actor_equals_archive_actor": (
            int(validation.physical_actor) == int(validation.archive_actor)
        ),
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
        certificate["topology_valid"]
        and certificate["seat_order_is_permutation"]
        and certificate["physical_actor_valid"]
        and certificate["physical_actor_equals_archive_actor"]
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
    certificate["certificate_valid"] = bool(required)
    if not required:
        raise ValueError(f"invalid authority certificate at B{boundary}")
    return legal_ids, certificate


def _result_row(rt, action_id: int, result, detail) -> dict[str, object]:
    """Serialize every scalar result field and private equality certificate."""

    if tuple(result._fields) != _RESULT_FIELDS:
        raise ValueError(f"unexpected finalist result schema: {result._fields}")
    details = {
        field: _json_value(rt, value)
        for field, value in zip(_DETAIL_FIELDS, detail, strict=True)
    }
    values = {
        field: _scalar(rt, getattr(result, field))
        for field in _RESULT_FIELDS
        if field != "state"
    }
    valid = bool(values.pop("valid_input"))
    backend = int(values.pop("current_backend_id"))
    public_rectangles = int(values.pop("current_rectangle_count"))
    public_scan_cost = int(values.pop("current_scan_cost"))
    if not valid and backend != contract.BACKEND_UNSUPPORTED:
        raise ValueError("invalid finalist row did not expose backend -1")
    if valid and backend not in contract.SUPPORTED_BACKENDS:
        raise ValueError(f"valid finalist row exposed unknown backend {backend}")
    rectangle_count = int(details.pop("program_rectangle_count"))
    scan_cost = int(details.pop("program_scan_cost"))
    if valid and (rectangle_count, scan_cost) != (public_rectangles, public_scan_cost):
        raise ValueError("valid public/program current-work counts differ")
    return {
        "selected_action_id": action_id,
        "valid_input": valid,
        "backend": backend,
        "backend_name": contract.BACKEND_NAMES[backend],
        "rectangle_count": rectangle_count,
        "scan_cost": scan_cost,
        "public_rectangle_count": public_rectangles,
        "public_scan_cost": public_scan_cost,
        **values,
        **details,
        "state_sha256": _tree_digest(rt, result.state),
        "state_tree": _tree_metadata(rt, result.state),
    }


def _selected_coordinate(row: dict, boundary: int, certificate: dict) -> dict:
    """Project and validate the current observer coordinate."""

    coordinate = {
        "request_target_boundary": int(row["request_target_boundary"]),
        "request_evidence_boundary": int(row["request_evidence_boundary"]),
        "request_perspective_player": int(row["request_perspective_player"]),
        "prepared_boundary_active": bool(row["prepared_boundary_active"]),
    }
    coordinate["selected_coordinate_valid"] = (
        coordinate["request_target_boundary"] == boundary
        and coordinate["request_evidence_boundary"] == boundary
        and coordinate["request_perspective_player"] == certificate["archive_actor"]
        and coordinate["prepared_boundary_active"]
    )
    if not coordinate["selected_coordinate_valid"]:
        raise ValueError(f"selected coordinate mismatch at B{boundary}")
    return coordinate


def _inspect_boundary(rt, executable, kind, seed, boundary, accepted, legal_ids, cert, lane, state, prior_turns, prior_transitions, checkpoint):
    """Evaluate every legal alternative from identical immutable inputs."""

    archive_before = _tree_digest(rt, lane.archive)
    state_before = _tree_digest(rt, state)
    rows, states, chosen = [], [], None
    for ordinal, action_id in enumerate(legal_ids):
        result, detail = _sync(
            rt,
            executable(lane, rt.jnp.asarray(action_id, dtype=rt.jnp.int8), state),
        )
        row = _result_row(rt, action_id, result, detail)
        rows.append(row)
        states.append(result.state)
        if action_id == accepted:
            chosen = result
        checkpoint(
            "legal_alternative_complete",
            {
                "kind": kind,
                "seed": seed,
                "boundary": boundary,
                "selected_action_id": action_id,
            },
            {
                "prior_inspected_turns": prior_turns,
                "completed_inspected_turn_count": len(prior_turns),
                "accepted_transitions": prior_transitions,
                "current_turn": {
                    "accepted_action_id": accepted,
                    "authority_certificate": cert,
                    "legal_action_count": len(legal_ids),
                    "completed_legal_alternatives": ordinal + 1,
                    "pending_legal_alternatives": len(legal_ids) - ordinal - 1,
                    "rows": rows,
                },
            },
        )
    if chosen is None:
        raise ValueError(f"accepted action {accepted} absent from authority set")
    coordinates = [_selected_coordinate(row, boundary, cert) for row in rows]
    coordinate = coordinates[0]
    if any(value != coordinate for value in coordinates[1:]):
        raise ValueError(f"alternative coordinate divergence at B{boundary}")
    exact_state_equal = all(_tree_equal(rt, chosen.state, value) for value in states)
    archive_after = _tree_digest(rt, lane.archive)
    state_after = _tree_digest(rt, state)
    turn = {
        "boundary": boundary,
        "accepted_action_id": accepted,
        "legal_action_count": len(legal_ids),
        "authority_certificate": cert,
        "selected_coordinate": coordinate,
        "accepted_prefix": rt.np.asarray(
            lane.archive.transition_action_id[:boundary]
        ).astype(int).tolist(),
        "archive_sha256_before": archive_before,
        "archive_sha256_after": archive_after,
        "state_sha256_before": state_before,
        "state_sha256_after": state_after,
        "counterfactual_inputs_unchanged": (
            archive_before == archive_after and state_before == state_after
        ),
        "alternative_states_exactly_equal": exact_state_equal,
        "alternatives": rows,
    }
    return turn, chosen


def _transition_evidence(rt, evidence) -> dict[str, object]:
    """Serialize every protected accepted-transition evidence field."""

    if tuple(evidence._fields) != contract.ACCEPTANCE_FIELDS:
        raise ValueError(f"unexpected protected transition schema: {evidence._fields}")
    return {
        field: _scalar(rt, value)
        for field, value in zip(evidence._fields, evidence, strict=True)
    }


def _advance_authority(rt, environment, replay, authority, lane, rng, action, chosen):
    """Advance only the corpus action after candidate and authority acceptance."""

    if not bool(chosen.valid_input):
        raise ValueError("finalist rejected an authority-legal accepted action")
    selected = rt.jnp.asarray(action, dtype=rt.jnp.int32)
    accepted = _sync(
        rt,
        rt.accept_transition(
            environment,
            replay,
            authority_state=authority,
            hsm_lane=lane,
            rng=rng,
            action_id=selected,
        ),
    )
    evidence = _transition_evidence(rt, accepted.evidence)
    if not evidence["accepted"] or not evidence["archive_consistent"]:
        raise ValueError("authority/replay rejected the certified corpus action")
    return accepted.authority_state, accepted.hsm_lane, accepted.rng, chosen.state, evidence


def _initial_owners(rt, kind: str, game_seed: int):
    """Create matching five-player authority/archive owners at boundary zero."""

    with contextlib.redirect_stdout(io.StringIO()):
        environment = rt.jaxmarl.make("hanabi", num_agents=5)
    environment_owner = guard.verify_environment_class_owner(
        contract, rt.manifest, environment
    )
    reset_key = rt.key_from_game_seed(game_seed)
    _, authority = environment.reset(reset_key)
    replay = rt.CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key), authority_state=authority
    )
    rng = rt.runtime_key_from_game_seed(game_seed) if kind == "preset" else reset_key
    rng_contract = (
        "runtime_key_from_game_seed" if kind == "preset" else "max_generator_reset_key"
    )
    return environment, authority, replay, lane, rng, rng_contract, environment_owner


def _scan_game(rt, executable, kind, seed, corpus_path, inspected, checkpoint):
    """Replay a declared-complete game and inspect requested legal sets."""

    actions, corpus_game = corpus.read_actions(contract, rt, kind, seed, corpus_path)
    game_seed = int(corpus_game["game_seed"])
    owners = _initial_owners(rt, kind, game_seed)
    environment, authority, replay, lane, rng, rng_contract, environment_owner = owners
    state = rt.integrated.initialize_state(lane)
    requested = set(range(len(actions))) if inspected is None else set(inspected)
    outside = requested - set(range(len(actions)))
    if outside:
        raise ValueError(f"requested boundaries outside {kind} seed {seed}: {sorted(outside)}")
    turns, transitions = [], []
    for boundary, accepted_action in enumerate(actions):
        legal_ids, certificate = _authority_certificate(rt, environment, authority, lane)
        if accepted_action not in legal_ids:
            raise ValueError(f"{kind} seed {seed} B{boundary} corpus action is illegal")
        if boundary in requested:
            turn, chosen = _inspect_boundary(
                rt, executable, kind, seed, boundary, accepted_action, legal_ids,
                certificate, lane, state, turns, transitions, checkpoint,
            )
            turns.append(turn)
        else:
            chosen, detail = _sync(
                rt,
                executable(
                    lane, rt.jnp.asarray(accepted_action, dtype=rt.jnp.int8), state
                ),
            )
            selected_row = _result_row(rt, accepted_action, chosen, detail)
            if not selected_row["same_call_projection_matches"]:
                raise ValueError(f"same-call projection mismatch at B{boundary}")
        authority, lane, rng, state, acceptance = _advance_authority(
            rt, environment, replay, authority, lane, rng, accepted_action, chosen
        )
        transitions.append(
            {
                "boundary": boundary,
                "selected_evaluation": _result_row(rt, accepted_action, chosen, detail)
                if boundary not in requested
                else next(
                    row for row in turns[-1]["alternatives"]
                    if row["selected_action_id"] == accepted_action
                ),
                "acceptance": acceptance,
            }
        )
        checkpoint(
            "boundary_accepted",
            {"kind": kind, "seed": seed, "boundary": boundary},
            {
                "executed_action_count": boundary + 1,
                "corpus_action_count": len(actions),
                "pending_action_count": len(actions) - boundary - 1,
                "prior_inspected_turns": turns,
                "completed_inspected_turn_count": len(turns),
                "accepted_transitions": transitions,
            },
        )
    observed = {turn["boundary"] for turn in turns}
    final_boundary = int(lane.archive.transition_count)
    archive_terminal = bool(lane.archive.terminal[final_boundary])
    terminal_matches = bool(authority.terminal) == archive_terminal
    completion = {
        "declared_complete_corpus": True,
        "all_actions_executed": final_boundary == len(actions),
        "authority_terminal": bool(authority.terminal),
        "archive_terminal": archive_terminal,
        "terminal_matches": terminal_matches,
        "final_transition_returned_episode": bool(
            transitions and transitions[-1]["acceptance"]["returned_episode"]
        ),
    }
    completion["complete"] = all(completion.values())
    if not completion["complete"]:
        raise ValueError(f"declared-complete {kind} seed {seed} did not complete")
    return {
        "kind": kind,
        "seed": seed,
        "rng_contract": rng_contract,
        "environment_owner": environment_owner,
        "corpus_game": corpus_game,
        "inspection": {
            "requested_boundaries": sorted(requested),
            "observed_boundaries": sorted(observed),
            "missing_boundaries": sorted(requested - observed),
        },
        "completion": completion,
        "accepted_transitions": transitions,
        "final": {
            "transition_count": final_boundary,
            "archive_sha256": _tree_digest(rt, lane.archive),
            "retained_state_sha256": _tree_digest(rt, state),
            "authority_sha256": _tree_digest(rt, authority),
            "rng_sha256": _tree_digest(rt, rng),
        },
        "turns": turns,
    }


def _corpus_paths(spec: dict) -> list[Path]:
    """Return only corpora selected by this attempt."""

    paths = []
    if spec["preset_seeds"]:
        paths.append(Path(spec["preset_corpus"]))
    if spec["max_seeds"]:
        paths.append(Path(spec["max_corpus"]))
    return paths


def _worker_failure(attempt, phase, error, progress_path, child_path, manifest, progress):
    """Persist structured worker failure and preserve partial progress."""

    payload = {
        "schema": contract.FAILURE_SCHEMA,
        "status": contract.FAILURE_STATUS,
        "attempt_id": attempt,
        "phase": phase,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback_tail": contract.bounded_tail(traceback.format_exc()),
        "worker_manifest": manifest,
        "partial_progress": progress,
        "positive_evidence": None,
        "valid_row_maxima": None,
        "summary": None,
        "games": None,
    }
    validation.validate_failure(contract, payload)
    try:
        contract.atomic_create_json(child_path, payload)
    except FileExistsError:
        pass
    sequence = progress["sequence"] - (progress.get("status") == "worker_complete")
    failed = {**progress, "status": "failed", "sequence": sequence, "failure": payload}
    validation.validate_progress(contract, failed)
    contract.atomic_write_json(progress_path, failed)


def _authenticated_worker_request(
    spec_path, expected_spec, child_path, progress_path, supervisor_fd
):
    """Authenticate the signed request, one-shot parent, and private paths."""

    spec_bytes = spec_path.read_bytes()
    if contract.sha256_bytes(spec_bytes) != expected_spec:
        raise ValueError("worker specification digest mismatch")
    spec = json.loads(spec_bytes)
    validation.validate_signed_spec(contract, spec)
    corpora = _corpus_paths(spec)
    protocol = spec["worker_protocol"]
    guard.read_supervisor_capability(
        supervisor_fd,
        protocol["capability_sha256"],
        protocol["supervisor_pid"],
    )
    child, progress = guard.validate_worker_paths(
        contract, spec_path, child_path, progress_path, spec, corpora
    )
    return spec, corpora, child, progress


def _run_worker(spec_path, expected_spec, expected_manifest, child_path, progress_path, supervisor_fd):
    """Verify pre-import provenance, run scans, and reverify before handoff."""

    phase = "read_spec"
    manifest = None
    progress = {"schema": contract.PROGRESS_SCHEMA, "sequence": 0}
    safe_writes = False
    try:
        phase = "authenticate_private_worker"
        spec, corpora, child_path, progress_path = _authenticated_worker_request(
            spec_path, expected_spec, child_path, progress_path, supervisor_fd
        )
        attempt = spec["attempt_id"]
        progress.update(
            {
                "status": "started", "attempt_id": attempt,
                "manifest_sha256": expected_manifest,
                "completed_legal_alternatives": 0, "completed_boundaries": 0,
                "completed_legal_alternative_coordinates": [],
                "completed_boundary_coordinates": [],
                "pending_game_count": len(spec["requested_games"]),
            }
        )
        validation.validate_progress(contract, progress)
        contract.atomic_create_json(progress_path, progress)
        safe_writes = True
        phase = "pre_import_manifest"
        manifest, finish_post_runtime_manifest = contract.prepare_worker_manifest(
            corpora, invocation=sys.argv,
            expected_coordinate_sha256=expected_manifest,
        )
        if manifest["coordinate_sha256"] != expected_manifest:
            raise ValueError("worker pre-import manifest differs from supervisor")
        phase = "runtime_import"
        rt = _load_worker_runtime(manifest)
        executable = _make_same_call_executable(rt, spec["mcvp_enabled"])
        games = []
        def checkpoint(event, coordinate, partial):
            progress["sequence"] += 1
            progress["status"] = "running"
            progress["event"] = event
            progress["coordinate"] = coordinate
            progress["partial"] = partial
            if event == "legal_alternative_complete":
                progress["completed_legal_alternatives"] += 1
                progress["completed_legal_alternative_coordinates"].append(coordinate)
            elif event == "boundary_accepted":
                progress["completed_boundaries"] += 1
                progress["completed_boundary_coordinates"].append(coordinate)
            validation.validate_progress(contract, progress)
            contract.atomic_write_json(progress_path, progress)

        inspected = (
            None
            if spec["inspect_boundaries"] is None
            else frozenset(spec["inspect_boundaries"])
        )
        phase = "scan"
        for kind, seeds, corpus in (
            ("preset", spec["preset_seeds"], Path(spec["preset_corpus"])),
            ("max", spec["max_seeds"], Path(spec["max_corpus"])),
        ):
            for seed in seeds:
                games.append(
                    _scan_game(rt, executable, kind, seed, corpus, inspected, checkpoint)
                )
                progress["pending_game_count"] -= 1
                progress["completed_game_results"] = games
                validation.validate_progress(contract, progress)
                contract.atomic_write_json(progress_path, progress)
        phase = "post_scan_manifest"
        manifest_after = finish_post_runtime_manifest()
        if manifest_after["coordinate_sha256"] != expected_manifest:
            raise ValueError("source/corpus/Git/environment drift during worker scan")
        owners_after = guard.imported_module_owners(contract, manifest_after)
        result = records.worker_result(
            contract, spec, expected_spec, games, rt, manifest, manifest_after,
            owners_after,
        )
        validation.validate_worker_result(
            contract, spec, result, manifest, expected_spec
        )
        progress.update({"status": "worker_complete", "sequence": progress["sequence"] + 1})
        validation.validate_completed_progress(contract, progress, result)
        contract.atomic_write_json(progress_path, progress)
        phase = "worker_atomic_handoff"
        contract.atomic_create_json(child_path, result)
        return 0
    except BaseException as error:
        attempt = locals().get("attempt", "unknown")
        if safe_writes:
            _worker_failure(
                attempt, phase, error, progress_path, child_path, manifest, progress
            )
        else:
            sys.stderr.write(
                contract.bounded_tail(f"private worker rejected before output: {error}\n")
            )
        return 1


def _parse_worker_args(argv: list[str]):
    """Parse the private worker protocol without importing runtime modules."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--expected-spec-sha256", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--child-result", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--supervisor-fd", type=int, required=True)
    return parser.parse_args(argv)


def _parse_controller_args(argv: list[str]):
    """Parse the public finite-corpus diagnostic interface."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--preset-seeds", default="0")
    parser.add_argument("--max-seeds", default="")
    parser.add_argument("--preset-corpus", type=Path, default=contract.PRESET_CORPUS)
    parser.add_argument("--max-corpus", type=Path, default=contract.MAX_CORPUS)
    parser.add_argument(
        "--inspect-boundaries",
        help="comma-separated subset to inspect; every corpus action still executes",
    )
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.timeout_seconds < 1:
        parser.error("timeout must be positive")
    return args


def main() -> int:
    """Dispatch either the standard-library supervisor or private worker."""

    if "--worker" in sys.argv[1:]:
        args = _parse_worker_args(sys.argv[1:])
        return _run_worker(
            args.spec,
            args.expected_spec_sha256,
            args.expected_manifest_sha256,
            args.child_result,
            args.progress,
            args.supervisor_fd,
        )
    supervisor = _load_stdlib_module(
        _HERE / "scanner_supervisor.py", "streaming_scanner_supervisor"
    )
    return supervisor.run_controller(
        _parse_controller_args(sys.argv[1:]),
        contract=contract,
        guard=guard,
        validation=validation,
        scanner_path=Path(__file__).resolve(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
