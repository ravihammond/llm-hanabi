"""Exact serialized fixtures for the integrated batch benchmark."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Sequence


def _boundary_zero(seed: int, jnp, batch, fixture):
    """Build one canonical no-history lane, selected action, and state."""

    _, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    action = jnp.asarray(actions[0], dtype=jnp.int8)
    return lane, action, batch.integrated.initialize_state(lane)


def _positive_boundary_one(seed: int, mcvp_enabled: bool, jnp, batch, fixture, sync):
    """Build one paired B1 state through a valid complete scalar adoption."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    first_action = jnp.asarray(actions[0], dtype=jnp.int8)
    state = batch.integrated.initialize_state(lane)
    first = sync(
        batch.integrated.evaluate_selected_action_jit(
            lane, first_action, state, mcvp_enabled=mcvp_enabled
        )
    )
    if not bool(first.valid_input):
        raise ValueError("positive-history fixture setup was not exact")
    lane = sync(replay.advance(lane, selected_action_id=first_action))
    return lane, jnp.asarray(actions[1], dtype=jnp.int8), first.state


def _corpus_actions(path: Path, seed: int) -> tuple[int, ...]:
    """Load one authority-validated 72-action maximum-history sequence."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = payload.get("expected_action_count")
    topology = payload.get("topology")
    if payload.get("status") != "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS":
        raise ValueError("maximum-history corpus is not authority validated")
    if topology != {"num_players": 5, "hand_size": 4} or expected != 72:
        raise ValueError("maximum-history corpus topology/count changed")
    for game in payload["games"]:
        if game["game_seed"] != seed:
            continue
        actions = tuple(game["canonical_action_ids"])
        if len(actions) != expected or game["last_selected_boundary"] != 71:
            raise ValueError("maximum-history game does not span boundaries 0..71")
        return actions
    raise ValueError(f"maximum-history corpus does not contain seed {seed}")


def _late_boundary(seed, mcvp_enabled, corpus_path, jnp, batch, fixture, sync):
    """Replay and adopt every valid pre-turn state through boundary 70."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = _corpus_actions(corpus_path, seed)
    state = batch.integrated.initialize_state(lane)
    for boundary in range(71):
        action = jnp.asarray(actions[boundary], dtype=jnp.int8)
        result = sync(
            batch.integrated.evaluate_selected_action_jit(
                lane, action, state, mcvp_enabled=mcvp_enabled
            )
        )
        if not bool(result.valid_input):
            raise ValueError(f"late fixture became invalid at boundary {boundary}")
        state = result.state
        lane = sync(replay.advance(lane, selected_action_id=action))
    selected = jnp.asarray(actions[71], dtype=jnp.int8)
    return replay, (lane, selected, state)


def _observe_late(ordinary, mcvp_enabled, batch, sync):
    """Evaluate the ordinary B71 append used by late fixture lanes."""

    observed = sync(
        batch.integrated.evaluate_selected_action_jit(
            *ordinary, mcvp_enabled=mcvp_enabled
        )
    )
    if not bool(observed.valid_input) or bool(observed.used_full_rebuild):
        raise ValueError("ordinary late observation was not exact/ordinary")
    return observed


def _repair_late(replay, ordinary, observed, mcvp_enabled, jnp, batch, sync):
    """Admit an exact q=0 same-generation repair after observing B71."""

    from obl.obl_train.conventions.h_group.replay import GroundedRepair, HGroupLaneState

    lane, action, state = ordinary
    card_id = jnp.asarray(0, dtype=jnp.int8)
    identity = lane.archive.card_identity[card_id]
    repaired_archive = replay.admit_grounded_repair(
        lane.archive,
        GroundedRepair(
            generation_id=lane.archive.generation_id,
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=card_id,
            allowed_identity_mask=jnp.left_shift(jnp.uint32(1), identity),
            excluded_identity_mask=jnp.uint32(0),
        ),
    )
    repaired = (HGroupLaneState(archive=repaired_archive), action, observed.state)
    repaired_result = sync(
        batch.integrated.evaluate_selected_action_jit(
            *repaired, mcvp_enabled=mcvp_enabled
        )
    )
    if not bool(repaired_result.valid_input) or not bool(
        repaired_result.used_full_rebuild
    ):
        raise ValueError("q=0 late repair fixture did not take the exact full path")
    return repaired, observed, repaired_result


def _expectation(result) -> dict:
    """Extract scalar schedule expectations before host serialization."""

    return {
        "historical_pass_count": int(result.historical_pass_count),
        "solved_root_count": int(result.solved_root_count),
        "used_full_rebuild": bool(result.used_full_rebuild),
    }


def fixture_digest(path: Path) -> str:
    """Hash one serialized fixed-input bundle."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bundle(
    path, corpus_path, scenarios, mcvp_enabled, jax, jnp, batch, fixture, sync
):
    """Serialize B0/B1/B71/repair pairs in one disposable process."""

    selected = set(scenarios)
    supported = {"ordinary", "mixed", "late", "repair_mixed"}
    if not selected or len(selected) != len(scenarios) or not selected <= supported:
        raise ValueError("fixture scenarios must be nonempty, unique, and supported")
    values = {}
    if "ordinary" in selected:
        values["ordinary"] = _boundary_zero(0, jnp, batch, fixture)
    if "mixed" in selected:
        values["no_history"] = _boundary_zero(1, jnp, batch, fixture)
        values["positive"] = _positive_boundary_one(
            0, mcvp_enabled, jnp, batch, fixture, sync
        )
    if selected & {"late", "repair_mixed"}:
        replay, late = _late_boundary(
            0, mcvp_enabled, corpus_path, jnp, batch, fixture, sync
        )
        late_result = _observe_late(late, mcvp_enabled, batch, sync)
        values["late"] = late
        values["late_expectation"] = _expectation(late_result)
        if "repair_mixed" in selected:
            repaired, _, repair_result = _repair_late(
                replay, late, late_result, mcvp_enabled, jnp, batch, sync
            )
            values["repair"] = repaired
            values["repair_expectation"] = _expectation(repair_result)
    with path.open("wb") as stream:
        pickle.dump(jax.device_get(values), stream, protocol=pickle.HIGHEST_PROTOCOL)
    return {
        "fixture_sha256": fixture_digest(path),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
    }


def read_bundle(path: Path, expected_digest: str) -> dict:
    """Load one exact fixture only after verifying launcher-owned bytes."""

    actual = fixture_digest(path)
    if actual != expected_digest:
        raise ValueError(
            f"fixture digest changed: expected {expected_digest}, got {actual}"
        )
    with path.open("rb") as stream:
        return pickle.load(stream)


def stack_host(values: Sequence[Any], jax, np) -> Any:
    """Stack equal host pytrees without allocating backend buffers."""

    return jax.tree.map(lambda *leaves: np.stack(leaves), *values)


def _expected_inputs(width: int, scenario: str):
    """Return source-fixed boundary and cursor values for each lane role."""

    if scenario == "ordinary":
        return [0] * width, [-1] * width
    if scenario == "mixed":
        return [index % 2 for index in range(width)], [
            index % 2 - 1 for index in range(width)
        ]
    if scenario == "late":
        return [71] * width, [70] * width
    if scenario == "repair_mixed" and width >= 2:
        return [71] * width, [71, *([70] * (width - 1))]
    raise ValueError(f"unsupported scenario/width {scenario}/{width}")


def _scenario_rows(values: dict, width: int, scenario: str):
    """Select ordered triples and exact schedule expectations."""

    if scenario == "ordinary":
        return [values["ordinary"]] * width, [0] * width, [1] * width, [False] * width
    if scenario == "mixed":
        rows = [
            values["no_history"] if index % 2 == 0 else values["positive"]
            for index in range(width)
        ]
        return (
            rows,
            [index % 2 for index in range(width)],
            [1 + index % 2 for index in range(width)],
            [False] * width,
        )
    late = values["late_expectation"]
    if scenario == "late":
        return (
            [values["late"]] * width,
            [late["historical_pass_count"]] * width,
            [late["solved_root_count"]] * width,
            [False] * width,
        )
    if scenario == "repair_mixed" and width >= 2:
        repair = values["repair_expectation"]
        return (
            [values["repair"], *([values["late"]] * (width - 1))],
            [
                repair["historical_pass_count"],
                *([late["historical_pass_count"]] * (width - 1)),
            ],
            [repair["solved_root_count"], *([late["solved_root_count"]] * (width - 1))],
            [True, *([False] * (width - 1))],
        )
    raise ValueError(f"unsupported scenario/width {scenario}/{width}")


def build_scenario(values: dict, width: int, scenario: str, jax, np, batch):
    """Construct one host-resident fixed pre-turn batch and route contract."""

    triples, passes, solved, full = _scenario_rows(values, width, scenario)
    lanes, actions, states = zip(*triples, strict=True)
    carry = batch.BatchSelectedCarry(
        stack_host(lanes, jax, np), stack_host(states, jax, np)
    )
    host = (carry, np.stack(actions), np.ones((width,), dtype=np.bool_))
    boundaries = np.asarray(carry.lanes.archive.transition_count).tolist()
    observed = np.asarray(carry.retained.observed_boundary).tolist()
    expected_boundaries, expected_observed = _expected_inputs(width, scenario)
    if boundaries != expected_boundaries or observed != expected_observed:
        raise ValueError("serialized fixture boundary/cursor pairing changed")
    roles = [
        "repair_boundary_71" if flag else f"ordinary_boundary_{boundary}"
        for flag, boundary in zip(full, boundaries, strict=True)
    ]
    return host, {
        "boundaries": expected_boundaries,
        "expected_historical_pass_counts": passes,
        "expected_solved_root_counts": solved,
        "expected_used_full_rebuild": full,
        "expected_input_observed_boundaries": expected_observed,
        "lane_roles_in_scatter_order": roles,
        "fixture_built_in_separate_fresh_process": True,
        "timing_worker_ran_no_fixture_scalar": True,
    }


def work_envelope(width: int, scenario_meta: dict) -> dict:
    """Describe static batch slots and expected exceptional root work."""

    full = scenario_meta["expected_used_full_rebuild"]
    solved = scenario_meta["expected_solved_root_counts"]
    return {
        "ordinary_fast_root_slots_always_scheduled": 5 * width,
        "exceptional_lane_count": sum(full),
        "exceptional_full_lax_map_slots": width if any(full) else 0,
        "exceptional_full_solved_roots_expected": sum(
            count for count, selected in zip(solved, full, strict=True) if selected
        ),
        "full_literal_plans_built": width,
        "scalar_lax_map_semantic_slots": width,
        "approximate_literal_plan_bytes_per_lane": 8_210_000,
        "approximate_literal_plan_bytes_at_width": 8_210_000 * width,
        "plan_estimate_is_not_observed_peak": True,
    }
