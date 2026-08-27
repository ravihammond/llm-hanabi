"""Authority-owned fixed-schema inputs for parallel-v2 evidence workers.

This module is JAX-heavy and must never be imported by the public verifier.
Fixture workers traverse raw authority and CanonicalReplay before publishing
only numeric NPZ arrays.  No dynamic-module object, environment, or PyTreeDef
is serialized.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.conventions.h_group.profiler.preset import acting_legal_actions
from obl.obl_train.conventions.h_group.profiler.transition import (
    accept_transition,
    validate_transition,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.replay import (
    CanonicalReplay,
    GroundedRepair,
    HGroupLaneState,
)

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_provenance as provenance
import parallel_batch_v2 as parallel


SCALAR_FIELDS = (
    "follows",
    "violates",
    "valid_input",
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
SCALAR_FIELD_MAP = tuple((name, name) for name in SCALAR_FIELDS) + (
    ("request_action_valid", "action_valid"),
)
REQUIRED_ACCEPTANCE = (
    "accepted",
    "physical_actor_valid",
    "roster_mapping_valid",
    "action_in_range",
    "authority_action_legal",
    "chronology_valid",
    "post_actor_valid",
    "authority_advanced_once",
    "archive_advanced_once",
    "same_action_archived",
    "terminal_state_matches",
    "archive_consistent",
)


def sync(value: Any) -> Any:
    """Synchronize every device leaf before authority-side decisions."""

    jax.block_until_ready(value)
    return value


def _preset_actions(seed: int) -> tuple[int, ...]:
    """Load one exact packaged Preset Game history."""

    game = load_trusted_preset_games(seed + 1)[seed]
    if game.game_index != seed or game.game_seed != seed:
        raise ValueError("preset game index/seed identity changed")
    actions = tuple(int(value) for value in game.canonical_action_ids)
    if len(actions) != contract.PRESET_LENGTHS[seed]:
        raise ValueError("preset action length differs from frozen catalogue")
    return actions


def _max_record(seed: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Load one certified 72-action maximum-history record."""

    payload = json.loads(provenance.MAX_CORPUS.read_text(encoding="utf-8"))
    expected = (
        "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS",
        {"num_players": 5, "hand_size": 4},
        72,
    )
    observed = (
        payload.get("status"),
        payload.get("topology"),
        payload.get("expected_action_count"),
    )
    if observed != expected:
        raise ValueError("maximum-history corpus header changed")
    for game in payload.get("games", ()):
        if type(game.get("game_seed")) is not int or game["game_seed"] != seed:
            continue
        actions = tuple(game["canonical_action_ids"])
        transitions = tuple(game["transitions"])
        actors = tuple(row["actor"] for row in transitions)
        if (
            len(actions) != 72
            or len(transitions) != 72
            or tuple(row["boundary"] for row in transitions) != tuple(range(72))
            or tuple(row["action_id"] for row in transitions) != actions
            or any(type(value) is not int for value in actions + actors)
        ):
            raise ValueError("maximum-history record violates its fixed schema")
        return actions, actors
    raise ValueError(f"maximum-history seed {seed} is absent")


def _initialize(seed: int, corpus: str) -> dict[str, Any]:
    """Create matching five-player physical and archive owners."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    reset_key = key_from_game_seed(seed)
    _, authority = environment.reset(reset_key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key), authority_state=authority
    )
    rng = runtime_key_from_game_seed(seed)
    return {
        "environment": environment,
        "authority": authority,
        "replay": replay,
        "lane": lane,
        "rng": rng,
    }


def _validate_pre(owner: dict[str, Any], action: int, boundary: int, actor) -> dict:
    """Fail before evaluation unless raw authority owns the selected action."""

    selected = jnp.asarray(action, dtype=jnp.int32)
    validation = sync(
        validate_transition(
            owner["environment"], owner["authority"], owner["lane"], selected
        )
    )
    roster, raw_mask = acting_legal_actions(
        owner["environment"], owner["authority"]
    )
    raw_list = np.asarray(raw_mask, dtype=bool).astype(int).tolist()
    legal_ids = (
        np.flatnonzero(np.asarray(raw_mask[:48], dtype=bool)).astype(int).tolist()
    )
    required = (
        bool(validation.physical_actor_valid)
        and bool(validation.roster_mapping_valid)
        and bool(validation.action_in_range)
        and bool(validation.authority_action_legal)
        and bool(validation.chronology_valid)
        and int(validation.pre_transition_count) == boundary
        and int(owner["lane"].archive.transition_count) == boundary
        and raw_mask.shape == (49,)
        and bool(raw_mask[action])
        and not bool(raw_mask[48])
        and int(roster) == int(validation.acting_roster_player)
    )
    if actor is not None:
        required = required and int(validation.acting_roster_player) == actor
    if not required:
        raise ValueError(f"authority prevalidation failed at B{boundary}")
    return {
        "boundary": boundary,
        "action_id": action,
        "actor": int(validation.acting_roster_player),
        "raw_legal_count": int(jnp.sum(raw_mask[:48])),
        "raw_authority_mask_0_48_sha256": contract.canonical_sha256(raw_list),
        "raw_authority_legal_ids_numeric_order": legal_ids,
        "raw_authority_noop_48_false": not bool(raw_mask[48]),
        "prevalidation_passed": True,
    }


def _accept(owner: dict[str, Any], action: int, boundary: int, final: bool) -> None:
    """Advance physical authority and CanonicalReplay exactly once."""

    accepted = sync(
        accept_transition(
            owner["environment"],
            owner["replay"],
            authority_state=owner["authority"],
            hsm_lane=owner["lane"],
            rng=owner["rng"],
            action_id=jnp.asarray(action, dtype=jnp.int32),
        )
    )
    evidence = accepted.evidence
    if any(not bool(getattr(evidence, name)) for name in REQUIRED_ACCEPTANCE):
        raise ValueError(f"authority acceptance failed at B{boundary}")
    if not final and bool(evidence.returned_episode):
        raise ValueError(f"authority terminated before corpus end at B{boundary}")
    owner.update(
        {
            "authority": accepted.authority_state,
            "lane": accepted.hsm_lane,
            "rng": accepted.rng,
        }
    )


def capture_trace(corpus: str, seed: int) -> dict[str, Any]:
    """Capture every authority-owned pre-transition lane in one finite game."""

    if corpus == "preset":
        actions, actors = _preset_actions(seed), None
    elif corpus == "max_history":
        actions, actors = _max_record(seed)
    else:
        raise ValueError("trace corpus must be preset or max_history")
    owner = _initialize(seed, corpus)
    turns, authority_states = [], []
    for boundary, action in enumerate(actions):
        actor = None if actors is None else actors[boundary]
        certificate = _validate_pre(owner, action, boundary, actor)
        turns.append(
            {"lane": owner["lane"], "action": action, "certificate": certificate}
        )
        authority_states.append(owner["authority"])
        _accept(owner, action, boundary, boundary + 1 == len(actions))
    final_boundary = int(owner["lane"].archive.transition_count)
    terminal = bool(owner["authority"].terminal)
    archive_terminal = bool(owner["lane"].archive.terminal[final_boundary])
    if final_boundary != len(actions) or not terminal or not archive_terminal:
        raise ValueError("complete corpus trace did not terminate exactly")
    return {
        "corpus": corpus,
        "seed": seed,
        "actions": actions,
        "turns": turns,
        "environment": owner["environment"],
        "authority_states": authority_states,
        "replay": owner["replay"],
        "summary": {
            "corpus": corpus,
            "seed": seed,
            "action_count": len(actions),
            "actions_sha256": contract.canonical_sha256(list(actions)),
            "every_prevalidation_passed": True,
            "terminal_selected_action_was_active": True,
            "terminal_acceptance_passed": True,
        },
    }


def scalar_states(trace: dict[str, Any], targets: set[int], profile: str) -> dict:
    """Build authentic incoming retained states in this isolated fixture worker."""

    if not targets:
        return {}
    state = parallel.integrated.initialize_state(trace["turns"][0]["lane"])
    selected = {}
    for boundary, turn in enumerate(trace["turns"]):
        if boundary in targets:
            selected[boundary] = state
        result = sync(
            parallel.integrated.evaluate_selected_action_jit(
                turn["lane"],
                jnp.asarray(turn["action"], dtype=jnp.int8),
                state,
                mcvp_enabled=profile == "on",
            )
        )
        if not bool(result.valid_input):
            raise ValueError(f"frozen scalar rejected authority B{boundary}")
        state = result.state
        if targets.issubset(selected):
            break
    if set(selected) != targets:
        raise ValueError("requested snapshot boundary was not captured")
    return selected


def _repair_lane(trace: dict[str, Any], role: str) -> Any:
    """Admit one exact singleton repair onto the authority-owned B51 archive."""

    original = trace["turns"][51]["lane"].archive
    if role == "ordinary":
        return trace["turns"][51]["lane"]
    cut = contract.REPAIR_CUTS[role]
    card_id = next(
        index
        for index, birth in enumerate(original.card_birth_boundary)
        if 0 <= int(birth) <= cut
    )
    identity = original.card_identity[card_id].astype(jnp.uint32)
    bit = jnp.left_shift(jnp.uint32(1), identity)
    repair = GroundedRepair(
        generation_id=original.generation_id,
        available_from_boundary=jnp.asarray(cut, dtype=jnp.int16),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        allowed_identity_mask=bit,
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )
    repaired = trace["replay"].admit_grounded_repair(original, repair)
    reconstructed = original.replace(
        grounded_repair_valid=repaired.grounded_repair_valid,
        grounded_allowed_identity_mask=repaired.grounded_allowed_identity_mask,
        grounded_excluded_identity_mask=repaired.grounded_excluded_identity_mask,
    )
    if not jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, reconstructed, repaired)):
        raise ValueError("repair admission changed non-repair archive leaves")
    _assert_repair_suffix(original, repaired, card_id, cut, bit)
    lane = HGroupLaneState(archive=repaired)
    owner = {
        "environment": trace["environment"],
        "authority": trace["authority_states"][51],
        "lane": lane,
    }
    _validate_pre(owner, trace["actions"][51], 51, None)
    return lane


def _assert_repair_suffix(original, repaired, card_id: int, cut: int, bit) -> None:
    """Require an unchanged prefix and exact singleton repair suffix."""

    suffix = slice(cut, None)
    expected = (
        original.grounded_repair_valid.at[suffix, card_id].set(True),
        original.grounded_allowed_identity_mask.at[suffix, card_id].set(bit),
        original.grounded_excluded_identity_mask.at[suffix, card_id].set(0),
    )
    observed = (
        repaired.grounded_repair_valid,
        repaired.grounded_allowed_identity_mask,
        repaired.grounded_excluded_identity_mask,
    )
    if any(
        not bool(jnp.array_equal(want, have))
        for want, have in zip(expected, observed, strict=True)
    ):
        raise ValueError("repair tables differ from the exact singleton suffix")
    valid = repaired.grounded_repair_valid[suffix, card_id]
    allowed = repaired.grounded_allowed_identity_mask[suffix, card_id]
    excluded = repaired.grounded_excluded_identity_mask[suffix, card_id]
    if not bool(jnp.all(valid)):
        raise ValueError("repair suffix is not densely valid")
    if not bool(jnp.all(allowed == bit)):
        raise ValueError("repair suffix is not the exact singleton")
    if not bool(jnp.all(excluded == 0)):
        raise ValueError("repair suffix unexpectedly excludes identities")


def _stack(values: list[Any]) -> Any:
    """Stack one equal-structure host/device pytree over its lane axis."""

    return jax.tree.map(lambda *leaves: np.stack([np.asarray(x) for x in leaves]), *values)


def _padded_turn(items: list[dict[str, Any]], width: int) -> dict[str, Any]:
    """Pack active authority rows then pad with a structurally valid representative."""

    if not items or len(items) > width:
        raise ValueError("a packed turn needs 1..N authentic active inputs")
    representative = items[0]
    packed = items + [representative] * (width - len(items))
    states = [row.get("state") for row in packed]
    coordinates = [
        {**row["coordinate"], "lane_index": index}
        for index, row in enumerate(items)
    ]
    return {
        "lanes": _stack([row["lane"] for row in packed]),
        "states": _stack(states) if all(value is not None for value in states) else None,
        "actions": np.asarray([row["action"] for row in packed], dtype=np.int8),
        "active": np.asarray(
            [True] * len(items) + [False] * (width - len(items)), dtype=np.bool_
        ),
        "active_count": len(items),
        "active_lane_ids": list(range(len(items))),
        "coordinates": coordinates,
    }


def _snapshot_turn(case: dict[str, Any], traces: dict, states: dict) -> dict:
    """Assemble one screen or repair snapshot from captured authority rows."""

    items = []
    if case["corpus"] == "repair":
        trace = traces[("preset", 0)]
        incoming = states[("preset", 0)][51]
        for role in case["repair_roles"]:
            items.append(
                {
                    "lane": _repair_lane(trace, role),
                    "state": incoming,
                    "action": trace["actions"][51],
                    "coordinate": {
                        "corpus": "preset",
                        "seed": 0,
                        "boundary": 51,
                        "repair_role": role,
                        "authority_certificate": trace["turns"][51]["certificate"],
                    },
                }
            )
    else:
        for seed, boundary in zip(case["seeds"], case["boundaries"], strict=True):
            trace = traces[(case["corpus"], seed)]
            items.append(
                {
                    "lane": trace["turns"][boundary]["lane"],
                    "state": states[(case["corpus"], seed)][boundary],
                    "action": trace["actions"][boundary],
                    "coordinate": {
                        "corpus": case["corpus"],
                        "seed": seed,
                        "boundary": boundary,
                        "authority_certificate": trace["turns"][boundary][
                            "certificate"
                        ],
                    },
                }
            )
    return _padded_turn(items, case["outer_width"])


def _rollout_turns(case: dict[str, Any], traces: dict) -> list[dict[str, Any]]:
    """Pack every corpus progress position with authority-derived active masks."""

    values = []
    for rollout_position in range(case["selected_call_count"]):
        slots = []
        for lane_index, seed in enumerate(case["seeds"]):
            trace = traces[(case["corpus"], seed)]
            if rollout_position >= len(trace["turns"]):
                slots.append(None)
                continue
            turn = trace["turns"][rollout_position]
            slots.append(
                {
                    "lane": turn["lane"],
                    "state": None,
                    "action": turn["action"],
                    "coordinate": {
                        "corpus": case["corpus"],
                        "seed": seed,
                        "boundary": rollout_position,
                        "lane_index": lane_index,
                        "authority_certificate": turn["certificate"],
                    },
                }
            )
        representative = next((row for row in slots if row is not None), None)
        if representative is None:
            raise ValueError("rollout position has no active authority lane")
        padded = slots + [None] * (case["outer_width"] - len(slots))
        packed_rows = [row if row is not None else representative for row in padded]
        active = np.asarray([row is not None for row in padded], dtype=np.bool_)
        packed = {
            "lanes": _stack([row["lane"] for row in packed_rows]),
            "states": None,
            "actions": np.asarray(
                [row["action"] for row in packed_rows], dtype=np.int8
            ),
            "active": active,
            "active_count": int(active.sum()),
            "active_lane_ids": np.flatnonzero(active).astype(int).tolist(),
            "coordinates": [
                row["coordinate"] for row in slots if row is not None
            ],
        }
        packed["rollout_position"] = rollout_position
        values.append(packed)
    return values


def _put_tree(prefix: str, value: Any, arrays: dict[str, np.ndarray]) -> int:
    """Store tree leaves under deterministic numeric keys, never a PyTreeDef."""

    leaves = jax.tree.leaves(jax.device_get(value))
    for index, leaf in enumerate(leaves):
        arrays[f"{prefix}.{index}"] = np.asarray(leaf)
    return len(leaves)


def _array_contract(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Describe every serialized numeric array independently of NPZ metadata."""

    return {
        name: {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
        }
        for name, value in sorted(arrays.items())
    }


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Flush and publish one numeric-only fixture without replacing a target."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _fixture_inputs(
    cases: list[dict[str, Any]], profile: str
) -> tuple[dict, dict]:
    """Capture all authority traces and requested scalar snapshot states."""

    needed = {
        (case["corpus"], seed)
        for case in cases
        if case["corpus"] != "repair"
        for seed in case["seeds"]
    }
    if any(case["corpus"] == "repair" for case in cases):
        needed.add(("preset", 0))
    traces = {key: capture_trace(*key) for key in sorted(needed)}
    targets: dict[tuple[str, int], set[int]] = {key: set() for key in needed}
    for case in cases:
        if case["kind"] != "snapshot":
            continue
        if case["corpus"] == "repair":
            targets[("preset", 0)].add(51)
        else:
            for seed, boundary in zip(
                case["seeds"], case["boundaries"], strict=True
            ):
                targets[(case["corpus"], seed)].add(boundary)
    states = {
        key: scalar_states(traces[key], requested, profile)
        for key, requested in targets.items()
        if requested
    }
    return traces, states


def build_bundle(path: Path, worker_plan: dict[str, Any]) -> dict[str, Any]:
    """Build and serialize one profile/width fixture in an isolated process."""

    coordinate = worker_plan["coordinate"]
    profile, cases = coordinate["profile"], worker_plan["cases"]
    traces, states = _fixture_inputs(cases, profile)
    arrays: dict[str, np.ndarray] = {}
    case_rows, coordinate_count = [], 0
    for case_index, case in enumerate(cases):
        turns = (
            [_snapshot_turn(case, traces, states)]
            if case["kind"] == "snapshot"
            else _rollout_turns(case, traces)
        )
        rows = []
        for turn_index, turn in enumerate(turns):
            prefix = f"c{case_index}.t{turn_index}"
            lane_count = _put_tree(f"{prefix}.lanes", turn["lanes"], arrays)
            state_count = (
                _put_tree(f"{prefix}.states", turn["states"], arrays)
                if turn["states"] is not None
                else 0
            )
            arrays[f"{prefix}.actions"] = turn["actions"]
            arrays[f"{prefix}.active"] = turn["active"]
            rows.append(
                {
                    "rollout_position": turn.get("rollout_position", 0),
                    "active_count": turn["active_count"],
                    "active_lane_ids": turn["active_lane_ids"],
                    "active_mask": turn["active"].astype(bool).tolist(),
                    "selected_action_ids": turn["actions"].astype(int).tolist(),
                    "coordinates": turn["coordinates"],
                    "lane_leaf_count": lane_count,
                    "state_leaf_count": state_count,
                    "prefix": prefix,
                }
            )
        coordinate_count += len(rows)
        case_rows.append({"case": case, "turns": rows})
    manifest = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "campaign": worker_plan["campaign"],
        "worker_plan": worker_plan,
        "cases": case_rows,
        "selected_call_coordinate_count": coordinate_count,
        "authority_traces": [traces[key]["summary"] for key in sorted(traces)],
        "array_contract": _array_contract(arrays),
        "dynamic_module_objects_serialized": False,
        "numeric_npz_allow_pickle_required": False,
        "active_masks_owned_by_authority_corpus": True,
    }
    certificates = {}
    for case_row in case_rows:
        for turn in case_row["turns"]:
            for coordinate_row in turn["coordinates"]:
                certificate = coordinate_row["authority_certificate"]
                certificates[contract.canonical_sha256(certificate)] = certificate
    certificate_table = [certificates[key] for key in sorted(certificates)]
    manifest["authority_certificate_table"] = certificate_table
    manifest["authority_certificate_table_sha256"] = contract.canonical_sha256(
        certificate_table
    )
    manifest_bytes = contract.canonical_bytes(manifest)
    arrays["__manifest__"] = np.frombuffer(manifest_bytes, dtype=np.uint8)
    _atomic_npz(path, arrays)
    return {
        "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fixture_byte_length": path.stat().st_size,
        "fixture_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "fixture_manifest": manifest,
        "fixture_array_count": len(arrays) - 1,
        "selected_call_coordinate_count": coordinate_count,
        "authority_trace_summaries": manifest["authority_traces"],
        "authority_certificate_table": certificate_table,
        "authority_certificate_table_sha256": manifest[
            "authority_certificate_table_sha256"
        ],
        "dynamic_module_objects_serialized": False,
        "numeric_npz_allow_pickle_required": False,
    }


def _validate_arrays(archive: Any, manifest: dict[str, Any]) -> None:
    """Validate exact keys, shapes, dtypes, and bytes before reconstruction."""

    expected = set(manifest["array_contract"]) | {"__manifest__"}
    if set(archive.files) != expected:
        raise ValueError("fixture NPZ has missing or extra arrays")
    for name, row in manifest["array_contract"].items():
        value = archive[name]
        observed = (str(value.dtype), list(value.shape))
        if observed != (row["dtype"], row["shape"]):
            raise ValueError(f"fixture array schema changed: {name}")
        if hashlib.sha256(value.tobytes(order="C")).hexdigest() != row["sha256"]:
            raise ValueError(f"fixture array content changed: {name}")


def load_bundle(path: Path, expected_manifest_sha: str) -> tuple[Any, dict[str, Any]]:
    """Load a digest-bound numeric fixture and validate its embedded manifest."""

    archive = np.load(path, allow_pickle=False)
    manifest_bytes = archive["__manifest__"].tobytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha:
        raise ValueError("fixture embedded manifest digest changed")
    manifest = json.loads(manifest_bytes)
    _validate_arrays(archive, manifest)
    return archive, manifest


def template_values(width: int) -> tuple[Any, Any]:
    """Build fresh canonical tree structures without running scalar prefixes."""

    owner = _initialize(0, "preset")
    lane = owner["lane"]
    state = parallel.integrated.initialize_state(lane)
    lanes = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (width,) + leaf.shape), lane)
    states = jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (width,) + leaf.shape), state
    )
    return lanes, states


def _read_tree(archive: Any, prefix: str, template: Any, count: int) -> Any:
    """Rebuild one tree through a fresh canonical template, not serialized type data."""

    definition = jax.tree.structure(template)
    if definition.num_leaves != count:
        raise ValueError("fixture leaf count differs from fresh template")
    leaves = [jnp.asarray(archive[f"{prefix}.{index}"]) for index in range(count)]
    for leaf, expected in zip(leaves, jax.tree.leaves(template), strict=True):
        if leaf.shape != expected.shape or leaf.dtype != expected.dtype:
            raise ValueError("fixture leaf differs from fresh template schema")
    return jax.tree.unflatten(definition, leaves)


def materialize_turn(
    archive: Any, row: dict[str, Any], lane_template: Any, state_template: Any
) -> dict[str, Any]:
    """Reconstruct one exact candidate input from fixed numeric arrays."""

    prefix = row["prefix"]
    states = (
        _read_tree(archive, f"{prefix}.states", state_template, row["state_leaf_count"])
        if row["state_leaf_count"]
        else None
    )
    return {
        "lanes": _read_tree(
            archive, f"{prefix}.lanes", lane_template, row["lane_leaf_count"]
        ),
        "states": states,
        "actions": jnp.asarray(archive[f"{prefix}.actions"]),
        "active": jnp.asarray(archive[f"{prefix}.active"]),
        "active_count": row["active_count"],
        "active_lane_ids": row["active_lane_ids"],
        "coordinates": row["coordinates"],
        "rollout_position": row["rollout_position"],
    }
