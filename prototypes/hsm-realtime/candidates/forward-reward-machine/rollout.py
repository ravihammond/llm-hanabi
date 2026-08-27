"""Run and summarize the forward reward machine on trusted preset games."""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed_key
from obl.obl_train.conventions.h_group.profiler.transition import accept_transition
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    TrustedPresetGame,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay

from archive_adapter import (
    initial_public_state_from_lane,
    public_turn_evidence_from_lanes,
)
from reward_machine import HGroupRewardMachine

PROTOTYPE_IDENTIFIER = "hgroup-forward-reward-machine-v1"
SCALAR_FIELDS = (
    "prototype_identifier",
    "execution_mode",
    "game_index",
    "game_seed",
    "turn_index",
    "selected_action_id",
    "elapsed_seconds",
    "follows",
    "violates",
    "overflow",
    "active_route_count",
)
PARALLEL_FIELDS = (
    "prototype_identifier",
    "execution_mode",
    "batch_width",
    "global_turn",
    "game_indexes",
    "game_seeds",
    "active_lanes",
    "selected_action_ids",
    "elapsed_seconds",
    "follows",
    "violates",
    "overflow",
)


@dataclass(frozen=True)
class ScalarRolloutResult:
    """Completed scalar game identities, compile time, and CSV-derived summary."""

    completed_game_indexes: tuple[int, ...]
    compilation_seconds: float
    reward_summary_logical_bytes_per_lane: int
    summary: dict[str, Any]


@dataclass(frozen=True)
class ParallelRolloutResult:
    """Width-two game identity, compilation, and synchronized timing summary."""

    game_indexes: tuple[int, int]
    physical_batch_width: int
    compilation_seconds: float
    summary: dict[str, Any]


@dataclass(frozen=True)
class _Runtime:
    """Authority, archive, RNG, and reward summary for one fixed batch."""

    authority_state: Any
    hsm_lane: Any
    rng: jax.Array
    reward_summary: Any


class _MaskedAdvance(NamedTuple):
    """Accepted batched transition with inactive lanes preserved exactly."""

    authority_state: Any
    hsm_lane: Any
    rng: jax.Array
    safe_actions: jax.Array
    valid: jax.Array


def _initialize_runtime(
    environment: Any,
    replay: CanonicalReplay,
    machine: HGroupRewardMachine,
    games: tuple[TrustedPresetGame, ...],
) -> _Runtime:
    """Reset exact Game Seeds and initialize both forward state owners."""

    keys = jnp.stack([key_from_game_seed(game.game_seed) for game in games])
    authority_state = jax.vmap(lambda key: environment.reset(key)[1])(keys)
    generation_ids = jax.vmap(replay.generation_id)(keys)
    hsm_lane = jax.vmap(
        lambda generation_id, state: replay.initialize_from_authority(
            generation_id=generation_id, authority_state=state
        )
    )(generation_ids, authority_state)
    rng = jax.vmap(runtime_key_from_game_seed_key)(keys)
    reward_summary = machine.initialize(
        initial_public_state_from_lane(hsm_lane, machine.topology)
    )
    return _Runtime(authority_state, hsm_lane, rng, reward_summary)


def _make_transition(environment: Any, replay: CanonicalReplay) -> Any:
    """Compile the authoritative accepted transition at a fixed batch width."""

    def one(state: Any, lane: Any, rng: jax.Array, action: jax.Array) -> Any:
        return accept_transition(
            environment,
            replay,
            authority_state=state,
            hsm_lane=lane,
            rng=rng,
            action_id=action,
        )

    return jax.jit(jax.vmap(one))


def _representative_tree(tree: Any, active: jax.Array) -> Any:
    """Substitute the first active lane for every inactive batch input."""

    representative = jnp.argmax(active.astype(jnp.int8))

    def select(leaf: jax.Array) -> jax.Array:
        mask = active.reshape((active.shape[0],) + (1,) * (leaf.ndim - 1))
        return jnp.where(mask, leaf, leaf[representative])

    return jax.tree_util.tree_map(select, tree)


def _make_masked_transition(environment: Any, replay: CanonicalReplay) -> Any:
    """Compile one width-preserving transition with terminal lane masking."""

    transition = _make_transition(environment, replay)

    def advance(
        authority_state: Any,
        hsm_lane: Any,
        rng: jax.Array,
        actions: jax.Array,
        active: jax.Array,
    ) -> _MaskedAdvance:
        safe_state = _representative_tree(authority_state, active)
        safe_lane = _representative_tree(hsm_lane, active)
        safe_rng = _representative_tree(rng, active)
        representative = jnp.argmax(active.astype(jnp.int8))
        safe_actions = jnp.where(active, actions, actions[representative])
        attempted = transition(safe_state, safe_lane, safe_rng, safe_actions)

        def mask_tree(old: jax.Array, new: jax.Array) -> jax.Array:
            mask = active.reshape((active.shape[0],) + (1,) * (old.ndim - 1))
            return jnp.where(mask, new, old)

        state = jax.tree_util.tree_map(
            mask_tree, authority_state, attempted.authority_state
        )
        lane = jax.tree_util.tree_map(mask_tree, hsm_lane, attempted.hsm_lane)
        next_rng = mask_tree(rng, attempted.rng)
        valid = (~active) | (
            attempted.evidence.accepted & attempted.evidence.archive_consistent
        )
        return _MaskedAdvance(state, lane, next_rng, safe_actions, valid)

    return jax.jit(advance)


def _validate_completed_game(runtime: _Runtime, game: TrustedPresetGame) -> None:
    """Reject incomplete, nonterminal, or action-divergent preset execution."""

    count = len(game.canonical_action_ids)
    archive = runtime.hsm_lane.archive
    archived = archive.transition_action_id[0, :count].tolist()
    transition_count = int(archive.transition_count[0])
    authority_turn = int(runtime.authority_state.turn[0])
    archive_terminal = bool(archive.terminal[0, transition_count])
    authority_terminal = bool(runtime.authority_state.terminal[0])
    if (
        archived != list(game.canonical_action_ids)
        or transition_count != count
        or authority_turn != count
        or not archive_terminal
        or not authority_terminal
        or not _summary_matches_archive(runtime, lane=0, boundary=count)
    ):
        raise RuntimeError(f"Preset Game {game.game_index} did not complete exactly")


def _summary_matches_archive(runtime: _Runtime, *, lane: int, boundary: int) -> bool:
    """Compare the forward public summary with one authoritative final boundary."""

    archive = runtime.hsm_lane.archive
    summary = runtime.reward_summary
    card_axis = jnp.arange(summary.card_valid.shape[1], dtype=jnp.int32)
    expected_valid = card_axis < archive.card_count[lane]
    physical_equal = (
        jnp.array_equal(
            summary.hand_card_ids[lane], archive.hand_card_ids[lane, boundary]
        )
        & jnp.array_equal(summary.card_zone[lane], archive.card_zone[lane, boundary])
        & jnp.array_equal(
            summary.card_owner[lane], archive.card_owner_seat[lane, boundary]
        )
        & jnp.array_equal(summary.card_slot[lane], archive.card_slot[lane, boundary])
        & jnp.array_equal(summary.card_valid[lane], expected_valid)
    )
    counters_equal = (
        (summary.turn[lane] == boundary)
        & (summary.current_player[lane] == archive.current_player[lane, boundary])
        & (
            summary.information_tokens[lane]
            == archive.information_tokens[lane, boundary]
        )
        & (summary.life_tokens[lane] == archive.life_tokens[lane, boundary])
        & jnp.array_equal(summary.fireworks[lane], archive.fireworks[lane, boundary])
        & jnp.array_equal(
            summary.discard_counts[lane], archive.discard_counts[lane, boundary]
        )
        & (summary.terminal[lane] == archive.terminal[lane, boundary])
    )
    owner_axis = jnp.arange(summary.literal_identity_masks.shape[1])
    live_owner = (summary.card_zone[lane][None, :] == 1) & (
        summary.card_owner[lane][None, :] == owner_axis[:, None]
    )
    literal_equal = jnp.all(
        ~live_owner
        | (
            summary.literal_identity_masks[lane]
            == archive.literal_identity_mask_before[lane, boundary]
        )
    ) & jnp.array_equal(
        summary.literal_gotten[lane], archive.literal_gotten_before[lane, boundary]
    )
    return bool(physical_equal & counters_equal & literal_equal)


def _write_scalar_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Persist raw scalar observations before any aggregate is calculated."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCALAR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_parallel_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Persist one raw observation for each synchronized width-two call."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PARALLEL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _sample_sem(values: list[float]) -> float | None:
    """Return sample SEM, leaving singleton groups explicitly unavailable."""

    if len(values) < 2:
        return None
    return statistics.stdev(values) / math.sqrt(len(values))


def summarize_scalar_csv(csv_path: str | Path) -> dict[str, Any]:
    """Validate and derive action-weighted timing and reward coverage from CSV."""

    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SCALAR_FIELDS:
            raise ValueError(
                "Scalar timing CSV fields do not match the prototype schema"
            )
        rows = list(reader)
    if not rows:
        raise ValueError("Scalar timing CSV contains no Timed Turns")
    durations = [float(row["elapsed_seconds"]) for row in rows]
    games: dict[int, list[float]] = {}
    turns: dict[int, list[float]] = {}
    reward_counts = {"follow": 0, "violation": 0, "unknown": 0}
    overflow_turn_count = 0
    for row, duration in zip(rows, durations, strict=True):
        games.setdefault(int(row["game_index"]), []).append(duration)
        turns.setdefault(int(row["turn_index"]), []).append(duration)
        follows = row["follows"] == "True"
        violates = row["violates"] == "True"
        if follows and violates:
            raise ValueError("Scalar timing CSV contains a nonexclusive reward")
        label = "follow" if follows else "violation" if violates else "unknown"
        reward_counts[label] += 1
        overflow_turn_count += row["overflow"] == "True"
    per_game = [
        {
            "game_index": game,
            "turn_count": len(values),
            "mean_seconds": statistics.fmean(values),
        }
        for game, values in sorted(games.items())
    ]
    per_turn = [
        {
            "turn_index": turn,
            "sample_count": len(values),
            "mean_seconds": statistics.fmean(values),
            "sample_sem_seconds": _sample_sem(values),
        }
        for turn, values in sorted(turns.items())
    ]
    return {
        "prototype_identifier": PROTOTYPE_IDENTIFIER,
        "execution_mode": "scalar",
        "row_count": len(rows),
        "pooled_mean_seconds": statistics.fmean(durations),
        "pooled_sample_sem_seconds": _sample_sem(durations),
        "per_game": per_game,
        "per_turn_index": per_turn,
        "reward_counts": reward_counts,
        "overflow_turn_count": overflow_turn_count,
    }


def summarize_parallel_csv(csv_path: str | Path) -> dict[str, Any]:
    """Derive width-two whole-batch timing statistics from its raw CSV."""

    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != PARALLEL_FIELDS:
            raise ValueError(
                "Parallel timing CSV fields do not match the prototype schema"
            )
        rows = list(reader)
    if not rows:
        raise ValueError("Parallel timing CSV contains no synchronized updates")
    durations = [float(row["elapsed_seconds"]) for row in rows]
    game_indexes = json.loads(rows[0]["game_indexes"])
    game_seeds = json.loads(rows[0]["game_seeds"])
    if any(int(row["batch_width"]) != 2 for row in rows):
        raise ValueError("Parallel timing CSV does not retain physical width two")
    return {
        "prototype_identifier": PROTOTYPE_IDENTIFIER,
        "execution_mode": "parallel_width_two",
        "physical_batch_width": 2,
        "game_indexes": game_indexes,
        "game_seeds": game_seeds,
        "duration_count": len(durations),
        "mean_seconds": statistics.fmean(durations),
        "sample_sem_seconds": _sample_sem(durations),
        "maximum_seconds": max(durations),
    }


def execute_scalar_rollouts(
    games: tuple[TrustedPresetGame, ...],
    *,
    csv_path: str | Path,
    route_capacity: int = 64,
) -> ScalarRolloutResult:
    """Run each trusted Preset Game independently and save raw turn timings."""

    if not games:
        raise ValueError("Scalar rollout requires at least one Preset Game")
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    machine = HGroupRewardMachine(route_capacity=route_capacity)
    transition = _make_transition(environment, replay)
    evidence_builder = jax.jit(public_turn_evidence_from_lanes)
    update = jax.jit(machine.update)
    compiled_update = None
    compilation_seconds = 0.0
    summary_bytes_per_lane = 0
    rows: list[dict[str, object]] = []
    for game in games:
        runtime = _initialize_runtime(environment, replay, machine, (game,))
        if summary_bytes_per_lane == 0:
            summary_bytes_per_lane = sum(
                leaf.size * leaf.dtype.itemsize
                for leaf in jax.tree_util.tree_leaves(runtime.reward_summary)
            )
        for turn, action_id in enumerate(game.canonical_action_ids):
            actions = jnp.asarray([action_id], dtype=jnp.int32)
            attempted = transition(
                runtime.authority_state, runtime.hsm_lane, runtime.rng, actions
            )
            jax.block_until_ready(attempted)
            if not bool(
                attempted.evidence.accepted[0]
                & attempted.evidence.archive_consistent[0]
            ):
                raise RuntimeError(
                    f"Preset Game {game.game_index} action {turn} was rejected"
                )
            evidence = evidence_builder(
                runtime.hsm_lane,
                attempted.hsm_lane,
                actions,
                jnp.asarray([True]),
                runtime.reward_summary,
            )
            jax.block_until_ready(evidence)
            if compiled_update is None:
                compile_start = perf_counter()
                compiled_update = update.lower(
                    runtime.reward_summary, evidence, actions
                ).compile()
                compilation_seconds = perf_counter() - compile_start
            start = perf_counter_ns()
            result = compiled_update(runtime.reward_summary, evidence, actions)
            jax.block_until_ready(result)
            elapsed = (perf_counter_ns() - start) / 1_000_000_000
            rows.append(
                {
                    "prototype_identifier": PROTOTYPE_IDENTIFIER,
                    "execution_mode": "scalar",
                    "game_index": game.game_index,
                    "game_seed": game.game_seed,
                    "turn_index": turn,
                    "selected_action_id": action_id,
                    "elapsed_seconds": f"{elapsed:.12g}",
                    "follows": bool(result.follows[0]),
                    "violates": bool(result.violates[0]),
                    "overflow": bool(result.next_summary.overflow[0]),
                    "active_route_count": int(
                        jnp.sum(result.next_summary.route_active[0])
                    ),
                }
            )
            runtime = _Runtime(
                attempted.authority_state,
                attempted.hsm_lane,
                attempted.rng,
                result.next_summary,
            )
        _validate_completed_game(runtime, game)
    output_path = Path(csv_path)
    _write_scalar_csv(output_path, rows)
    summary = summarize_scalar_csv(output_path)
    return ScalarRolloutResult(
        completed_game_indexes=tuple(game.game_index for game in games),
        compilation_seconds=compilation_seconds,
        reward_summary_logical_bytes_per_lane=summary_bytes_per_lane,
        summary=summary,
    )


def _validate_completed_batch(
    runtime: _Runtime, games: tuple[TrustedPresetGame, TrustedPresetGame]
) -> None:
    """Validate terminal authority/archive chronology for both physical lanes."""

    archive = runtime.hsm_lane.archive
    for lane, game in enumerate(games):
        count = len(game.canonical_action_ids)
        archived = archive.transition_action_id[lane, :count].tolist()
        transition_count = int(archive.transition_count[lane])
        authority_turn = int(runtime.authority_state.turn[lane])
        archive_terminal = bool(archive.terminal[lane, transition_count])
        authority_terminal = bool(runtime.authority_state.terminal[lane])
        if (
            archived != list(game.canonical_action_ids)
            or transition_count != count
            or authority_turn != count
            or not archive_terminal
            or not authority_terminal
            or not _summary_matches_archive(runtime, lane=lane, boundary=count)
        ):
            raise RuntimeError(
                f"Preset Game {game.game_index} did not complete exactly"
            )


def execute_width_two_rollout(
    games: tuple[TrustedPresetGame, ...],
    *,
    csv_path: str | Path,
    route_capacity: int = 64,
) -> ParallelRolloutResult:
    """Run exactly two games with one synchronized whole-batch timing per turn."""

    if len(games) != 2:
        raise ValueError("Parallel rollout requires exactly two Preset Games")
    pair = (games[0], games[1])
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    machine = HGroupRewardMachine(route_capacity=route_capacity)
    transition = _make_masked_transition(environment, replay)
    evidence_builder = jax.jit(public_turn_evidence_from_lanes)
    update = jax.jit(machine.update)
    runtime = _initialize_runtime(environment, replay, machine, pair)
    counts = jnp.asarray(
        [len(game.canonical_action_ids) for game in pair], dtype=jnp.int32
    )
    max_turns = int(jnp.max(counts))
    compiled_update = None
    compilation_seconds = 0.0
    rows: list[dict[str, object]] = []
    for turn in range(max_turns):
        active = jnp.asarray(turn < counts, dtype=jnp.bool_)
        action_values = [
            (
                game.canonical_action_ids[turn]
                if turn < len(game.canonical_action_ids)
                else -1
            )
            for game in pair
        ]
        actions = jnp.asarray(action_values, dtype=jnp.int32)
        advanced = transition(
            runtime.authority_state, runtime.hsm_lane, runtime.rng, actions, active
        )
        jax.block_until_ready(advanced)
        if not bool(jnp.all(advanced.valid)):
            raise RuntimeError(f"Width-two transition failed at global turn {turn}")
        evidence = evidence_builder(
            runtime.hsm_lane,
            advanced.hsm_lane,
            advanced.safe_actions,
            active,
            runtime.reward_summary,
        )
        jax.block_until_ready(evidence)
        if compiled_update is None:
            compile_start = perf_counter()
            compiled_update = update.lower(
                runtime.reward_summary, evidence, advanced.safe_actions
            ).compile()
            compilation_seconds = perf_counter() - compile_start
        start = perf_counter_ns()
        result = compiled_update(
            runtime.reward_summary, evidence, advanced.safe_actions
        )
        jax.block_until_ready(result)
        elapsed = (perf_counter_ns() - start) / 1_000_000_000
        active_lanes = [lane for lane, enabled in enumerate(active.tolist()) if enabled]
        rows.append(
            {
                "prototype_identifier": PROTOTYPE_IDENTIFIER,
                "execution_mode": "parallel_width_two",
                "batch_width": 2,
                "global_turn": turn,
                "game_indexes": json.dumps([game.game_index for game in pair]),
                "game_seeds": json.dumps([game.game_seed for game in pair]),
                "active_lanes": json.dumps(active_lanes),
                "selected_action_ids": json.dumps(action_values),
                "elapsed_seconds": f"{elapsed:.12g}",
                "follows": json.dumps(result.follows.tolist()),
                "violates": json.dumps(result.violates.tolist()),
                "overflow": json.dumps(result.next_summary.overflow.tolist()),
            }
        )
        runtime = _Runtime(
            advanced.authority_state,
            advanced.hsm_lane,
            advanced.rng,
            result.next_summary,
        )
    _validate_completed_batch(runtime, pair)
    output_path = Path(csv_path)
    _write_parallel_csv(output_path, rows)
    summary = summarize_parallel_csv(output_path)
    return ParallelRolloutResult(
        game_indexes=(pair[0].game_index, pair[1].game_index),
        physical_batch_width=2,
        compilation_seconds=compilation_seconds,
        summary=summary,
    )
