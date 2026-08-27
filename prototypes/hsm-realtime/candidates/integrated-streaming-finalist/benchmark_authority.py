"""Authority-owned selected and repair fixtures for finalist benchmarking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


_PRESET_TARGETS = (0, 1, 3, 18, 51)
_MAX_TARGETS = (71,)


def _max_actions(path: Path, seed: int) -> tuple[int, ...]:
    """Load one exact authority-validated maximum-history sequence."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS":
        raise ValueError("maximum-history corpus status changed")
    if payload.get("topology") != {"num_players": 5, "hand_size": 4}:
        raise ValueError("maximum-history topology changed")
    if payload.get("expected_action_count") != 72:
        raise ValueError("maximum-history action count changed")
    for game in payload["games"]:
        if int(game["game_seed"]) == seed:
            actions = tuple(int(value) for value in game["canonical_action_ids"])
            if len(actions) != 72 or int(game["last_selected_boundary"]) != 71:
                raise ValueError("maximum-history entry does not span B0..B71")
            return actions
    raise ValueError(f"maximum-history corpus has no seed {seed}")


def _preset_actions(seed: int, trusted) -> tuple[int, ...]:
    """Load one ordered trusted Preset Game action sequence."""

    game = trusted.load_trusted_preset_games(seed + 1)[seed]
    if game.game_seed != seed or not game.canonical_action_ids:
        raise ValueError("preset game coordinate changed")
    return tuple(int(value) for value in game.canonical_action_ids)


def _initialize(kind: str, seed: int, jaxmarl, game_seed, replay_type):
    """Create matching five-player authority, replay, lane, and RNG owners."""

    environment = jaxmarl.make("hanabi", num_agents=5)
    reset_key = game_seed.key_from_game_seed(seed)
    _, authority = environment.reset(reset_key)
    replay = replay_type()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key), authority_state=authority
    )
    rng = (
        game_seed.runtime_key_from_game_seed(seed) if kind == "preset" else reset_key
    )
    return environment, authority, replay, lane, rng


def _scalar(value: Any, np: Any) -> Any:
    """Convert one device scalar into a JSON-native Python value."""

    array = np.asarray(value)
    if array.ndim != 0:
        raise ValueError(f"expected scalar, got {array.shape}")
    return array.item()


def _transition_record(evidence: Any, np: Any) -> dict[str, Any]:
    """Serialize every protected accepted-transition evidence field."""

    return {
        name: _scalar(value, np)
        for name, value in zip(evidence._fields, evidence, strict=True)
    }


def _authority_certificate(environment, authority, lane, transition, jnp, np, sync):
    """Certify the raw acting mask equals all protected accepted action IDs."""

    from obl.obl_train.conventions.h_group.profiler.preset import acting_legal_actions

    boundary = int(lane.archive.transition_count)
    roster, raw_mask = acting_legal_actions(environment, authority)
    validation = sync(
        transition.validate_transition(
            environment, authority, lane, jnp.arange(48, dtype=jnp.int32)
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
    legal = np.flatnonzero(raw[:48]).astype(int).tolist()
    validated = np.flatnonzero(accepted).astype(int).tolist()
    archive_terminal = bool(lane.archive.terminal[boundary])
    topology_valid = (
        int(environment.num_agents) == 5
        and int(environment.hand_size) == 4
        and raw.shape == (49,)
    )
    certificate = {
        "boundary": boundary,
        "topology_valid": topology_valid,
        "num_players": int(environment.num_agents),
        "hand_size": int(environment.hand_size),
        "action_count": int(raw.size),
        "physical_actor_valid": bool(validation.physical_actor_valid),
        "physical_actor": int(validation.physical_actor),
        "archive_actor": int(validation.archive_actor),
        "roster_mapping_valid": bool(validation.roster_mapping_valid),
        "acting_roster_player": int(roster),
        "validator_roster_player": int(validation.acting_roster_player),
        "authority_turn": int(validation.pre_authority_turn),
        "archive_transition_count": int(validation.pre_transition_count),
        "chronology_valid": bool(validation.chronology_valid),
        "authority_terminal": bool(authority.terminal),
        "archive_terminal": archive_terminal,
        "raw_authority_mask_0_48": raw.astype(int).tolist(),
        "validator_accepted_mask_0_47": accepted.astype(int).tolist(),
        "legal_action_ids_numeric_order": legal,
        "action_set_matches_validator": legal == validated,
    }
    required = (
        topology_valid
        and certificate["physical_actor_valid"]
        and certificate["roster_mapping_valid"]
        and certificate["chronology_valid"]
        and certificate["acting_roster_player"]
        == certificate["validator_roster_player"]
        and certificate["authority_turn"] == boundary
        and certificate["archive_transition_count"] == boundary
        and not certificate["authority_terminal"]
        and not archive_terminal
        and not bool(raw[48])
        and certificate["action_set_matches_validator"]
    )
    certificate["certificate_valid"] = required
    if not required:
        raise ValueError(f"authority certificate failed at B{boundary}")
    return legal, certificate


def _fields_equal(left, right, fields, np) -> bool:
    """Compare every named result field exactly."""

    return all(
        np.array_equal(
            np.asarray(getattr(left, name)), np.asarray(getattr(right, name))
        )
        for name in fields
    )


def _coordinate(
    lane, action, state, integrated, profile, fields, common, jax, np, sync
):
    """Build one candidate input with incremental/full-rebuild equality evidence."""

    mcvp = profile == "on"
    archive_before = common.tree_digest(lane.archive, jax, np)
    incremental = sync(
        integrated.evaluate_selected_action_jit(
            lane, action, state, mcvp_enabled=mcvp
        )
    )
    if not bool(incremental.valid_input):
        raise ValueError("incremental candidate coordinate is invalid")
    empty = integrated.initialize_state(lane)
    rebuilt = sync(
        integrated.evaluate_selected_action_jit(
            lane, action, empty, mcvp_enabled=mcvp
        )
    )
    schedule_fields = {"used_full_rebuild", "solved_root_count"}
    semantic_fields = tuple(name for name in fields if name not in schedule_fields)
    semantic_exact = _fields_equal(incremental, rebuilt, semantic_fields, np)
    state_exact = common.trees_equal(incremental.state, rebuilt.state, jax, np)
    incremental_projection = common.named_projection(
        incremental, semantic_fields, incremental.state, jax, np
    )
    rebuilt_projection = common.named_projection(
        rebuilt, semantic_fields, rebuilt.state, jax, np
    )
    exact = semantic_exact and state_exact
    archive_after = common.tree_digest(lane.archive, jax, np)
    if not exact or archive_before != archive_after:
        raise ValueError("incremental/full-rebuild or archive equality failed")
    return {
        "lane": lane,
        "action": action,
        "incoming_state": state,
        "expected_scalar_result": incremental,
        "coordinate_evidence": {
            "boundary": int(lane.archive.transition_count),
            "archive_sha256_before": archive_before,
            "archive_sha256_after": archive_after,
            "archive_unchanged": archive_before == archive_after,
            "incremental_matches_full_rebuild_semantics_and_state": exact,
            "full_rebuild_semantic_fields_exact": semantic_exact,
            "full_rebuild_retained_state_exact": state_exact,
            "incoming_state_sha256": common.tree_digest(state, jax, np),
            "incremental_state_sha256": common.tree_digest(
                incremental.state, jax, np
            ),
            "full_rebuild_state_sha256": common.tree_digest(
                rebuilt.state, jax, np
            ),
            "incremental_semantic_state_projection_sha256": (
                incremental_projection["sha256"]
            ),
            "full_rebuild_semantic_state_projection_sha256": (
                rebuilt_projection["sha256"]
            ),
            "incremental_used_full_rebuild": bool(incremental.used_full_rebuild),
            "full_rebuild_used": bool(rebuilt.used_full_rebuild),
            "incremental_solved_root_count": int(incremental.solved_root_count),
            "full_rebuild_solved_root_count": int(rebuilt.solved_root_count),
            "historical_pass_count": int(incremental.historical_pass_count),
            "solved_root_count": int(incremental.solved_root_count),
            "current_rectangle_count": int(incremental.current_rectangle_count),
            "current_scan_cost": int(incremental.current_scan_cost),
            "current_backend_id": int(incremental.current_backend_id),
        },
    }


def _incremental(lane, action, state, integrated, profile, sync):
    """Evaluate one ordinary prefix turn without an extra rebuild oracle."""

    result = sync(
        integrated.evaluate_selected_action_jit(
            lane, action, state, mcvp_enabled=profile == "on"
        )
    )
    if not bool(result.valid_input):
        boundary = int(lane.archive.transition_count)
        raise ValueError(f"incremental candidate prefix is invalid at B{boundary}")
    return result


def _capture_summary(kind, seed, actions, consumed, authority, lane, transitions):
    """Validate the capture endpoint and serialize its corpus coordinates."""

    terminal = {
        "authority_terminal": bool(authority.terminal),
        "archive_terminal": bool(lane.archive.terminal[lane.archive.transition_count]),
        "transition_count": int(lane.archive.transition_count),
    }
    terminal["terminal_matches"] = (
        terminal["authority_terminal"] == terminal["archive_terminal"]
    )
    fully_traversed = len(consumed) == len(actions)
    if not terminal["terminal_matches"]:
        raise ValueError(f"{kind} authority/archive terminal state diverged")
    if fully_traversed and not terminal["authority_terminal"]:
        raise ValueError(f"untruncated {kind} game did not terminate")
    return {
        "kind": kind,
        "seed": seed,
        "action_count": len(consumed),
        "actions_sha256": hashlib.sha256(
            json.dumps(actions, separators=(",", ":")).encode()
        ).hexdigest(),
        "accepted_transitions": transitions,
        "corpus_action_count": len(actions),
        "traversal_complete_through_boundary": len(consumed) - 1,
        "corpus_fully_traversed": fully_traversed,
        "final": terminal,
    }


def _capture_game(
    kind, seed, targets, actions, profile, modules, fields, common, sync
):
    """Traverse one authority-owned game and retain requested pre-turn coordinates."""

    jax, jnp, np = modules["jax"], modules["jnp"], modules["np"]
    values = _initialize(
        kind,
        seed,
        modules["jaxmarl"],
        modules["game_seed"],
        modules["CanonicalReplay"],
    )
    environment, authority, replay, lane, rng = values
    integrated, transition = modules["integrated"], modules["transition"]
    state = integrated.initialize_state(lane)
    selected, transitions = {}, []
    prefix = []
    final_target = max(targets)
    consumed_actions = actions[: final_target + 1]
    for boundary, action_id in enumerate(consumed_actions):
        legal, certificate = _authority_certificate(
            environment, authority, lane, transition, jnp, np, sync
        )
        if action_id not in legal:
            raise ValueError(f"corpus action {action_id} illegal at B{boundary}")
        action = jnp.asarray(action_id, dtype=jnp.int8)
        if boundary in targets:
            current = _coordinate(
                lane,
                action,
                state,
                integrated,
                profile,
                fields,
                common,
                jax,
                np,
                sync,
            )
            selected[boundary] = {
                **current,
                "authority_certificate": certificate,
                "accepted_prefix": tuple(prefix),
                "_authority_environment": environment,
                "_authority_state": authority,
            }
            result = current["expected_scalar_result"]
        else:
            result = _incremental(
                lane, action, state, integrated, profile, sync
            )
        accepted = sync(
            transition.accept_transition(
                environment,
                replay,
                authority_state=authority,
                hsm_lane=lane,
                rng=rng,
                action_id=action.astype(jnp.int32),
            )
        )
        evidence = _transition_record(accepted.evidence, np)
        if not evidence["accepted"] or not evidence["archive_consistent"]:
            raise ValueError(f"authority transition rejected B{boundary}")
        transitions.append(
            {
                "boundary": boundary,
                "action_id": action_id,
                "authority_certificate": certificate,
                "acceptance_evidence": evidence,
            }
        )
        authority, lane, rng = (
            accepted.authority_state,
            accepted.hsm_lane,
            accepted.rng,
        )
        state = result.state
        prefix.append(action_id)
    evidence = _capture_summary(
        kind, seed, actions, consumed_actions, authority, lane, transitions
    )
    return selected, evidence


def _choose_repair_card(archive, cut, np):
    """Choose the first Stable Card born no later than the repair cut."""

    for card_id, birth in enumerate(np.asarray(archive.card_birth_boundary)):
        if 0 <= int(birth) <= cut:
            return card_id, int(birth)
    raise ValueError(f"repair cut B{cut} has no born Stable Card")


def _repair_table_certificate(original, repaired, card_id, cut, bit, common, jax, np):
    """Prove exact singleton suffix edits and unchanged non-repair leaves."""

    names = (
        "grounded_repair_valid",
        "grounded_allowed_identity_mask",
        "grounded_excluded_identity_mask",
    )
    reconstructed = original.replace(
        **{name: getattr(repaired, name) for name in names}
    )
    nonrepair = common.trees_equal(reconstructed, repaired, jax, np)
    expected = {name: np.array(getattr(original, name), copy=True) for name in names}
    expected[names[0]][cut:, card_id] = True
    expected[names[1]][cut:, card_id] = bit
    expected[names[2]][cut:, card_id] = 0
    exact = {
        name: bool(np.array_equal(np.asarray(getattr(repaired, name)), value))
        for name, value in expected.items()
    }
    prefix = {
        name: bool(
            np.array_equal(
                np.asarray(getattr(repaired, name))[:cut],
                np.asarray(getattr(original, name))[:cut],
            )
        )
        for name in names
    }
    changed = [
        name
        for name in names
        if not np.array_equal(
            np.asarray(getattr(repaired, name)), np.asarray(getattr(original, name))
        )
    ]
    valid = nonrepair and all(exact.values()) and all(prefix.values())
    return {
        "certificate_valid": valid,
        "non_repair_archive_leaves_exact": nonrepair,
        "repair_table_full_equality": exact,
        "repair_table_prefix_equality": prefix,
        "actual_changed_repair_tables": changed,
        "permitted_repair_tables": list(names),
        "exact_singleton_dense_suffix": all(exact.values()),
    }


def _repair(role, ordinary, profile, modules, contract, common, sync):
    """Admit one authority-certified same-generation B51 repair."""

    from obl.obl_train.conventions.h_group.replay import GroundedRepair, HGroupLaneState

    jax, jnp, np = modules["jax"], modules["jnp"], modules["np"]
    replay = modules["CanonicalReplay"]()
    lane, action = ordinary["lane"], ordinary["action"]
    state = ordinary["incoming_state"]
    available = contract.REPAIR_CUTS[role]
    chosen, birth = _choose_repair_card(lane.archive, available, np)
    card_id = jnp.asarray(chosen, dtype=jnp.int8)
    identity = lane.archive.card_identity[card_id]
    identity_bit = jnp.left_shift(jnp.uint32(1), identity)
    archive = replay.admit_grounded_repair(
        lane.archive,
        GroundedRepair(
            generation_id=lane.archive.generation_id,
            available_from_boundary=jnp.asarray(available, dtype=jnp.int16),
            card_id=card_id,
            allowed_identity_mask=identity_bit,
            excluded_identity_mask=jnp.uint32(0),
        ),
    )
    repaired_lane = HGroupLaneState(archive=archive)
    tables = _repair_table_certificate(
        lane.archive, archive, chosen, available, int(identity_bit), common, jax, np
    )
    legal, repaired_authority = _authority_certificate(
        ordinary["_authority_environment"],
        ordinary["_authority_state"],
        repaired_lane,
        modules["transition"],
        jnp,
        np,
        sync,
    )
    ordinary_mask = ordinary["authority_certificate"]["raw_authority_mask_0_48"]
    repaired_mask = repaired_authority["raw_authority_mask_0_48"]
    target_boundary_exact = int(archive.transition_count) == 51
    same_generation = int(archive.generation_id) == int(lane.archive.generation_id)
    selected_legal = int(action) in legal
    raw_mask_exact = ordinary_mask == repaired_mask
    birth_valid = birth <= available
    target_exact = (
        target_boundary_exact
        and same_generation
        and selected_legal
        and raw_mask_exact
        and birth_valid
        and tables["certificate_valid"]
    )
    if not target_exact:
        raise ValueError(f"{role} repaired authority certificate failed")
    result = _coordinate(
        repaired_lane, action, state, modules["integrated"], profile,
        contract.SCALAR_FIELDS, common, jax, np, sync,
    )
    if not bool(result["expected_scalar_result"].used_full_rebuild):
        raise ValueError(f"{role} did not take the full rebuild route")
    result["repair_certificate"] = {
        "role": role,
        "available_from_boundary": available,
        "target_boundary": int(archive.transition_count),
        "selected_action_id": int(action),
        "card_id": chosen,
        "card_birth_boundary": birth,
        "identity": int(identity),
        "identity_bit": int(identity_bit),
        "target_boundary_exact": target_boundary_exact,
        "card_born_by_repair_cut": birth_valid,
        "same_generation": same_generation,
        "unrepaired_generation_id": int(lane.archive.generation_id),
        "repaired_generation_id": int(archive.generation_id),
        "unrepaired_raw_authority_mask_0_48": ordinary_mask,
        "raw_authority_mask_matches_unrepaired": raw_mask_exact,
        "selected_action_remains_authority_legal": selected_legal,
        "repair_tables": tables,
        "repaired_authority_certificate": repaired_authority,
        "certificate_valid": target_exact,
        "unrepaired_state_reused": True,
    }
    result["authority_certificate"] = repaired_authority
    result["accepted_prefix"] = ordinary["accepted_prefix"]
    return result


def build_selected(
    profile, max_corpus, requested_roles, modules, contract, common, sync
):
    """Build all canonical selected/repair roles in one disposable worker."""

    trusted = modules["trusted"]
    needed = set(requested_roles)
    boundaries = (*_PRESET_TARGETS, *_MAX_TARGETS)
    valid_roles = {f"b{value}" for value in boundaries} | set(contract.REPAIR_CUTS)
    if needed - valid_roles:
        raise ValueError("fixture requested an unknown selected role")
    preset_boundaries = {
        value for value in _PRESET_TARGETS if f"b{value}" in needed
    }
    if needed & set(contract.REPAIR_CUTS):
        preset_boundaries.add(51)
    preset, preset_evidence = {}, None
    if preset_boundaries:
        preset, preset_evidence = _capture_game(
            "preset",
            0,
            tuple(sorted(preset_boundaries)),
            _preset_actions(0, trusted),
            profile,
            modules,
            contract.SCALAR_FIELDS,
            common,
            sync,
        )
    maximum, max_evidence = {}, None
    if "b71" in needed:
        maximum, max_evidence = _capture_game(
            "max",
            0,
            _MAX_TARGETS,
            _max_actions(max_corpus, 0),
            profile,
            modules,
            contract.SCALAR_FIELDS,
            common,
            sync,
        )
    roles = {f"b{boundary}": value for boundary, value in preset.items()}
    roles.update({f"b{boundary}": value for boundary, value in maximum.items()})
    for role in contract.REPAIR_CUTS:
        if role not in needed:
            continue
        roles[role] = _repair(
            role, roles["b51"], profile, modules, contract, common, sync
        )
    roles = {name: value for name, value in roles.items() if name in needed}
    for role, row in roles.items():
        observed = {
            "corpus_kind": "max" if role == "b71" else "preset",
            "seed": 0,
            "boundary": int(row["coordinate_evidence"]["boundary"]),
            "historical_pass_count": int(
                row["expected_scalar_result"].historical_pass_count
            ),
            "used_full_rebuild": bool(row["expected_scalar_result"].used_full_rebuild),
            "solved_root_count": int(row["expected_scalar_result"].solved_root_count),
            "current_work": {
                "rectangle_count": int(
                    row["expected_scalar_result"].current_rectangle_count
                ),
                "scan_cost": int(row["expected_scalar_result"].current_scan_cost),
                "backend_id": int(row["expected_scalar_result"].current_backend_id),
            },
            "repair_available_from_boundary": (
                row.get("repair_certificate", {}).get("available_from_boundary")
            ),
        }
        validation = contract.validate_role_observation(role, observed)
        if not validation["matches"]:
            raise ValueError(f"literal workload mismatch for {role}: {validation}")
        row["role"] = role
        row["workload_contract"] = validation
        row.pop("_authority_environment", None)
        row.pop("_authority_state", None)
    evidence = {}
    if preset_evidence is not None:
        evidence["preset_seed_0"] = preset_evidence
    if max_evidence is not None:
        evidence["max_seed_0"] = max_evidence
    return roles, evidence
