"""Execute one finite compiled prefix of the Preset Game Corpus."""

from __future__ import annotations

from time import perf_counter_ns
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import (
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)

from ..projections.selected import FollowViolation, evaluate_selected_action
from ..replay import CanonicalReplay, HGroupLaneState
from .corpus import PRESET_GAME_CORPUS_ID, load_preset_game_corpus
from .corpus_types import PresetGame, PresetGameCorpus
from .rollout_callbacks import bracket_selected_action
from .rollout_execution import execute_compiled_rollout
from .timing_collector import (
    TimedTurnCollector,
    TimedTurnEventSink,
    TimedTurnMeasurement,
)
from .timing_failure import (
    SelectedRolloutTimingError,
    TimingDiagnostic,
    TimingFailureCode,
)
from .transition import accept_transition, validate_transition

MAX_TRANSITIONS = 72


class _RolloutCarry(NamedTuple):
    """Fixed-shape concurrent state threaded through the scalar loop."""

    turn: jnp.ndarray
    authority_state: Any
    hsm_lane: HGroupLaneState
    rng: jnp.ndarray
    active: jnp.ndarray
    valid: jnp.ndarray
    terminal_turns: jnp.ndarray
    active_masks: jnp.ndarray
    classified: jnp.ndarray
    retained_action_ids: jnp.ndarray
    inactive_carry_unchanged: jnp.ndarray
    follows: jnp.ndarray
    violates: jnp.ndarray


class SelectedRolloutResult(NamedTuple):
    """Synchronized final authority, archive, and prefix coordinates."""

    batch_width: int
    timed_turns: tuple[TimedTurnMeasurement, ...]
    game_indexes: jnp.ndarray
    game_seeds: jnp.ndarray
    action_counts: jnp.ndarray
    generation_ids: jnp.ndarray
    authority_state: Any
    hsm_lane: HGroupLaneState
    authority_terminal: jnp.ndarray
    archive_terminal: jnp.ndarray
    terminal_turns: jnp.ndarray
    active_masks: jnp.ndarray
    classified: jnp.ndarray
    retained_action_ids: jnp.ndarray
    transition_counts: jnp.ndarray
    authority_turn_counts: jnp.ndarray
    inactive_carry_unchanged: jnp.ndarray
    raw_jaxmarl_score: jnp.ndarray
    physical_fireworks_score: jnp.ndarray
    firework_heights: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    remaining_deck_count: jnp.ndarray
    raw_last_round_count: jnp.ndarray
    life_exhausted: jnp.ndarray
    fireworks_complete: jnp.ndarray
    deck_exhausted: jnp.ndarray
    archive_life_exhausted: jnp.ndarray
    archive_fireworks_complete: jnp.ndarray
    archive_deck_exhausted: jnp.ndarray
    follows: jnp.ndarray
    violates: jnp.ndarray


def _select_corpus_prefix(
    corpus: PresetGameCorpus, num_games: int
) -> tuple[PresetGame, ...]:
    """Validate fixed corpus ownership and select exact consecutive coordinates."""

    if (
        corpus.corpus_id != PRESET_GAME_CORPUS_ID
        or corpus.run_seed != 0
        or corpus.game_count != 10
        or corpus.num_players != 5
        or len(corpus.games) != 10
    ):
        raise SelectedRolloutTimingError(
            TimingFailureCode.CORPUS_INVALID,
            "Selected Rollout corpus coordinates are invalid.",
            diagnostic=TimingDiagnostic.from_facts(
                fact="corpus identity",
                expected={"corpus_id": PRESET_GAME_CORPUS_ID, "game_count": 10},
                observed={
                    "corpus_id": corpus.corpus_id,
                    "game_count": corpus.game_count,
                },
            ),
        )
    games = corpus.games[:num_games]
    if len(games) != num_games:
        raise SelectedRolloutTimingError(
            TimingFailureCode.CORPUS_INVALID,
            "Selected Rollout corpus prefix is incomplete.",
            diagnostic=TimingDiagnostic.from_facts(
                fact="selected game count", expected=num_games, observed=len(games)
            ),
        )
    for expected_index, game in enumerate(games):
        actions = game.canonical_action_ids
        if game.game_index != expected_index or game.game_seed != expected_index:
            raise SelectedRolloutTimingError(
                TimingFailureCode.CORPUS_INVALID,
                "Selected Rollout Game Index or Game Seed diverged.",
                diagnostic=TimingDiagnostic.from_facts(
                    game_index=game.game_index,
                    game_seed=game.game_seed,
                    fact="corpus coordinates",
                    expected={
                        "game_index": expected_index,
                        "game_seed": expected_index,
                    },
                    observed={
                        "game_index": game.game_index,
                        "game_seed": game.game_seed,
                    },
                ),
            )
        if not 1 <= len(actions) <= MAX_TRANSITIONS or any(
            type(action) is not int or not 0 <= action <= 47 for action in actions
        ):
            raise SelectedRolloutTimingError(
                TimingFailureCode.HISTORY_INVALID,
                f"Game Index {game.game_index} history is invalid.",
                diagnostic=TimingDiagnostic.from_facts(
                    game_index=game.game_index,
                    game_seed=game.game_seed,
                    fact="natural action history",
                    expected="1..72 actions with IDs 0..47",
                    observed={"action_count": len(actions)},
                ),
            )
    return games


def _rectangular_actions(
    corpus: PresetGameCorpus, num_games: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build the private selected-prefix action array and exact counts."""

    actions = jnp.full((num_games, MAX_TRANSITIONS), -1, dtype=jnp.int32)
    counts = []
    for lane, game in enumerate(corpus.games[:num_games]):
        count = len(game.canonical_action_ids)
        actions = actions.at[lane, :count].set(
            jnp.asarray(game.canonical_action_ids, dtype=jnp.int32)
        )
        counts.append(count)
    return actions, jnp.asarray(counts, dtype=jnp.int32)


def _initialize_carry(
    environment: Any,
    replay: CanonicalReplay,
    num_games: int,
) -> _RolloutCarry:
    """Direct-reset consecutive Game Seeds and initialize both state owners."""

    reset_keys = keys_from_game_seed_range(0, num_games)
    authority_state = jax.vmap(lambda key: environment.reset(key)[1])(reset_keys)
    generation_ids = jax.vmap(replay.generation_id)(reset_keys)
    hsm_lane = jax.vmap(
        lambda generation_id, state: replay.initialize_from_authority(
            generation_id=generation_id, authority_state=state
        )
    )(generation_ids, authority_state)
    runtime_keys = jax.vmap(runtime_key_from_game_seed_key)(reset_keys)
    evidence_shape = (num_games, MAX_TRANSITIONS)
    return _RolloutCarry(
        turn=jnp.asarray(0, dtype=jnp.int32),
        authority_state=authority_state,
        hsm_lane=hsm_lane,
        rng=runtime_keys,
        active=jnp.ones(num_games, dtype=jnp.bool_),
        valid=jnp.ones(num_games, dtype=jnp.bool_),
        terminal_turns=jnp.full(num_games, -1, dtype=jnp.int32),
        active_masks=jnp.zeros(evidence_shape, dtype=jnp.bool_),
        classified=jnp.zeros(evidence_shape, dtype=jnp.bool_),
        retained_action_ids=jnp.full(evidence_shape, -1, dtype=jnp.int32),
        inactive_carry_unchanged=jnp.ones(num_games, dtype=jnp.bool_),
        follows=jnp.zeros(evidence_shape, dtype=jnp.bool_),
        violates=jnp.zeros(evidence_shape, dtype=jnp.bool_),
    )


def _representative_tree(tree: Any, active: jnp.ndarray) -> Any:
    """Replace inactive fixed-width inputs with the first active lane."""

    representative = jnp.argmax(active.astype(jnp.int32))

    def select(leaf: jnp.ndarray) -> jnp.ndarray:
        mask = active.reshape((active.shape[0],) + (1,) * (leaf.ndim - 1))
        return jnp.where(mask, leaf, leaf[representative])

    return jax.tree_util.tree_map(select, tree)


def _classify_hsm_on(
    lane: HGroupLaneState,
    action: jnp.ndarray,
    active: jnp.ndarray,
) -> FollowViolation:
    """Invoke the exact selected-action projection for fixed-width safe inputs."""

    safe_lane = _representative_tree(lane, active)
    representative = jnp.argmax(active.astype(jnp.int32))
    safe_action = jnp.where(active, action, action[representative])
    return jax.vmap(
        lambda one_lane, one_action: evaluate_selected_action(
            one_lane,
            selected_action_id=one_action,
            num_players=5,
            mcvp_enabled=False,
        )
    )(safe_lane, safe_action)


def _classify_hsm_off(
    lane: HGroupLaneState,
    action: jnp.ndarray,
    active: jnp.ndarray,
) -> FollowViolation:
    """Return the static instrumentation-floor projection without HSM tracing."""

    del lane
    inert = active & (action < -1)
    return FollowViolation(follows=inert, violates=inert)


def _prevalidate_actions(
    environment: Any,
    authority_state: Any,
    hsm_lane: HGroupLaneState,
    action: jnp.ndarray,
    active: jnp.ndarray,
) -> jnp.ndarray:
    """Validate active recorded actions before semantic or transition work."""

    safe_state = _representative_tree(authority_state, active)
    safe_lane = _representative_tree(hsm_lane, active)
    representative = jnp.argmax(active.astype(jnp.int32))
    safe_action = jnp.where(active, action, action[representative])
    validation = jax.vmap(
        lambda state, lane, action_id: validate_transition(
            environment, state, lane, action_id
        )
    )(safe_state, safe_lane, safe_action)
    return (
        validation.physical_actor_valid
        & validation.roster_mapping_valid
        & validation.action_in_range
        & validation.authority_action_legal
        & validation.chronology_valid
    )


def _advance_lanes(
    environment: Any,
    replay: CanonicalReplay,
    carry: _RolloutCarry,
    actions: jnp.ndarray,
    execution_active: jnp.ndarray,
) -> tuple[Any, HGroupLaneState, jnp.ndarray, Any]:
    """Advance each active lane once while preserving inactive state exactly."""

    def execute_batch() -> tuple[Any, ...]:
        safe_state = _representative_tree(carry.authority_state, execution_active)
        safe_lane = _representative_tree(carry.hsm_lane, execution_active)
        safe_rng = _representative_tree(carry.rng, execution_active)
        representative = jnp.argmax(execution_active.astype(jnp.int32))
        safe_actions = jnp.where(execution_active, actions, actions[representative])
        attempted = jax.vmap(
            lambda state, lane, rng, action: accept_transition(
                environment,
                replay,
                authority_state=state,
                hsm_lane=lane,
                rng=rng,
                action_id=action,
            )
        )(safe_state, safe_lane, safe_rng, safe_actions)

        def mask_tree(old: jnp.ndarray, new: jnp.ndarray) -> jnp.ndarray:
            """Adopt attempted leaves only for lanes accepted for execution."""

            mask = execution_active.reshape(
                (execution_active.shape[0],) + (1,) * (old.ndim - 1)
            )
            return jnp.where(mask, new, old)

        state = jax.tree_util.tree_map(
            mask_tree, carry.authority_state, attempted.authority_state
        )
        lane = jax.tree_util.tree_map(mask_tree, carry.hsm_lane, attempted.hsm_lane)
        rng = mask_tree(carry.rng, attempted.rng)
        evidence = attempted.evidence
        return (
            state,
            lane,
            rng,
            execution_active & evidence.accepted,
            (~execution_active) | evidence.archive_consistent,
            execution_active & evidence.returned_episode,
        )

    def preserve_batch() -> tuple[Any, ...]:
        false = jnp.zeros_like(execution_active)
        return carry.authority_state, carry.hsm_lane, carry.rng, false, ~false, false

    return jax.lax.cond(jnp.any(execution_active), execute_batch, preserve_batch)


def _tree_equal_per_lane(before: Any, after: Any) -> jnp.ndarray:
    """Compare every batched carry leaf independently for each lane."""

    comparisons = []
    for old_leaf, new_leaf in zip(
        jax.tree_util.tree_leaves(before),
        jax.tree_util.tree_leaves(after),
        strict=True,
    ):
        comparisons.append(
            jnp.all(old_leaf == new_leaf, axis=tuple(range(1, old_leaf.ndim)))
        )
    return jnp.all(jnp.stack(comparisons), axis=0)


def _make_rollout(
    environment: Any,
    replay: CanonicalReplay,
    action_array: jnp.ndarray,
    action_counts: jnp.ndarray,
    collector: TimedTurnCollector,
    *,
    hsm_enabled: bool,
) -> Callable[[_RolloutCarry], _RolloutCarry]:
    """Build one requested-width scalar-loop finite rollout."""

    classify = _classify_hsm_on if hsm_enabled else _classify_hsm_off

    def condition(carry: _RolloutCarry) -> jnp.ndarray:
        return (carry.turn < MAX_TRANSITIONS) & jnp.any(carry.active)

    def body(carry: _RolloutCarry) -> _RolloutCarry:
        action = jax.lax.dynamic_index_in_dim(
            action_array, carry.turn, axis=1, keepdims=False
        )
        prevalid = _prevalidate_actions(
            environment,
            carry.authority_state,
            carry.hsm_lane,
            action,
            carry.active,
        )
        execution_active = carry.active & prevalid
        timed_action, classification = jax.lax.cond(
            jnp.any(execution_active),
            lambda: bracket_selected_action(
                carry.turn,
                carry.hsm_lane,
                action,
                execution_active,
                classify=classify,
                collector=collector,
            ),
            lambda: (
                action,
                FollowViolation(
                    follows=jnp.zeros_like(carry.active),
                    violates=jnp.zeros_like(carry.active),
                ),
            ),
        )
        state, lane, rng, accepted, consistent, terminal = _advance_lanes(
            environment, replay, carry, timed_action, execution_active
        )
        unchanged = _tree_equal_per_lane(
            (carry.authority_state, carry.hsm_lane, carry.rng),
            (state, lane, rng),
        )
        next_turn = carry.turn + 1
        final_action = next_turn == action_counts
        step_valid = (~carry.active) | (
            prevalid & accepted & consistent & (terminal == final_action)
        )
        completed = carry.active & terminal
        return _RolloutCarry(
            turn=next_turn,
            authority_state=state,
            hsm_lane=lane,
            rng=rng,
            active=execution_active & ~terminal & (next_turn < action_counts),
            valid=carry.valid & step_valid,
            terminal_turns=jnp.where(completed, carry.turn, carry.terminal_turns),
            active_masks=carry.active_masks.at[:, carry.turn].set(carry.active),
            classified=carry.classified.at[:, carry.turn].set(carry.active),
            retained_action_ids=carry.retained_action_ids.at[:, carry.turn].set(
                jnp.where(carry.active, timed_action, -1)
            ),
            inactive_carry_unchanged=carry.inactive_carry_unchanged
            & (carry.active | unchanged),
            follows=carry.follows.at[:, carry.turn].set(
                carry.active & classification.follows
            ),
            violates=carry.violates.at[:, carry.turn].set(
                carry.active & classification.violates
            ),
        )

    def rollout(carry: _RolloutCarry) -> _RolloutCarry:
        """Run the scalar loop until every finite lane is inactive."""

        return jax.lax.while_loop(condition, body, carry)

    return rollout


def _terminal_archive_facts(
    archive: Any, transition_counts: jnp.ndarray
) -> tuple[jnp.ndarray, ...]:
    """Gather terminal-boundary archive truth for each fixed lane."""

    def gather(values: jnp.ndarray) -> jnp.ndarray:
        """Gather one boundary-indexed fact independently for each lane."""

        return jax.vmap(lambda lane, count: lane[count])(values, transition_counts)

    return (
        gather(archive.terminal),
        gather(archive.terminal_life_exhausted),
        gather(archive.terminal_fireworks_complete),
        gather(archive.terminal_deck_exhausted),
    )


def _project_result(
    final: _RolloutCarry,
    games: tuple[PresetGame, ...],
    action_counts: jnp.ndarray,
    timed_turns: tuple[TimedTurnMeasurement, ...],
) -> SelectedRolloutResult:
    """Project synchronized carry owners and complete terminal facts."""

    transition_counts = final.hsm_lane.archive.transition_count
    archive_facts = _terminal_archive_facts(final.hsm_lane.archive, transition_counts)
    firework_heights = jnp.sum(final.authority_state.fireworks, axis=2)
    physical_score = jnp.sum(firework_heights, axis=1)
    return SelectedRolloutResult(
        batch_width=len(games),
        timed_turns=timed_turns,
        game_indexes=jnp.asarray([game.game_index for game in games]),
        game_seeds=jnp.asarray([game.game_seed for game in games]),
        action_counts=action_counts,
        generation_ids=final.hsm_lane.archive.generation_id,
        authority_state=final.authority_state,
        hsm_lane=final.hsm_lane,
        authority_terminal=final.authority_state.terminal,
        archive_terminal=archive_facts[0],
        terminal_turns=final.terminal_turns,
        active_masks=final.active_masks.T,
        classified=final.classified,
        retained_action_ids=final.retained_action_ids,
        transition_counts=transition_counts,
        authority_turn_counts=final.authority_state.turn,
        inactive_carry_unchanged=final.inactive_carry_unchanged,
        raw_jaxmarl_score=final.authority_state.score,
        physical_fireworks_score=physical_score,
        firework_heights=firework_heights,
        information_tokens=jnp.sum(final.authority_state.info_tokens, axis=1),
        life_tokens=jnp.sum(final.authority_state.life_tokens, axis=1),
        remaining_deck_count=jnp.maximum(0, 50 - final.authority_state.num_cards_dealt),
        raw_last_round_count=final.authority_state.last_round_count,
        life_exhausted=final.authority_state.out_of_lives,
        fireworks_complete=physical_score == 25,
        deck_exhausted=final.authority_state.num_cards_dealt >= 50,
        archive_life_exhausted=archive_facts[1],
        archive_fireworks_complete=archive_facts[2],
        archive_deck_exhausted=archive_facts[3],
        follows=final.follows,
        violates=final.violates,
    )


def _validate_result(
    result: SelectedRolloutResult, games: tuple[PresetGame, ...]
) -> None:
    """Reject any chronology, layout, archive, or terminal-fact divergence."""

    if not bool(jnp.all(result.inactive_carry_unchanged)):
        lane = int(np.flatnonzero(~np.asarray(result.inactive_carry_unchanged))[0])
        game = games[lane]
        raise SelectedRolloutTimingError(
            TimingFailureCode.HISTORY_DIVERGENCE,
            "Selected Rollout terminal carry changed after completion.",
            diagnostic=TimingDiagnostic.from_facts(
                game_index=game.game_index,
                game_seed=game.game_seed,
                fact="terminal carry",
                expected="frozen",
                observed="changed",
            ),
        )
    for lane, game in enumerate(games):
        _validate_game_result(result, game, lane)


def _validate_game_result(
    result: SelectedRolloutResult,
    game: PresetGame,
    lane: int,
) -> None:
    """Validate one synchronized lane against its complete corpus record."""

    expected = game.terminal_facts
    count = len(game.canonical_action_ids)
    observed = (
        int(result.authority_turn_counts[lane]),
        int(result.transition_counts[lane]),
        int(result.raw_jaxmarl_score[lane]),
        int(result.physical_fireworks_score[lane]),
        tuple(int(value) for value in result.firework_heights[lane]),
        int(result.information_tokens[lane]),
        int(result.life_tokens[lane]),
        int(result.remaining_deck_count[lane]),
        int(result.raw_last_round_count[lane]),
        bool(result.life_exhausted[lane]),
        bool(result.fireworks_complete[lane]),
        bool(result.deck_exhausted[lane]),
        bool(result.authority_terminal[lane]),
        bool(result.archive_terminal[lane]),
    )
    expected_values = tuple(vars(expected).values())
    archived = np.asarray(
        result.hsm_lane.archive.transition_action_id[lane, :count]
    ).tolist()
    if observed != expected_values or archived != list(game.canonical_action_ids):
        raise SelectedRolloutTimingError(
            TimingFailureCode.HISTORY_DIVERGENCE,
            f"Game Index {game.game_index} terminal facts diverged.",
            diagnostic=TimingDiagnostic.from_facts(
                game_index=game.game_index,
                game_seed=game.game_seed,
                timed_turn=int(result.terminal_turns[lane]),
                action=game.canonical_action_ids[-1],
                fact="terminal facts and replay",
                expected={
                    "terminal": expected_values,
                    "actions": list(game.canonical_action_ids),
                },
                observed={"terminal": observed, "actions": archived},
            ),
        )
    observed_seats = np.asarray(result.authority_state.seat_order[lane]).tolist()
    if observed_seats != list(game.seat_order):
        raise SelectedRolloutTimingError(
            TimingFailureCode.HISTORY_DIVERGENCE,
            f"Game Index {game.game_index} Seat Order diverged.",
            diagnostic=TimingDiagnostic.from_facts(
                game_index=game.game_index,
                game_seed=game.game_seed,
                fact="Seat Order",
                expected=game.seat_order,
                observed=observed_seats,
            ),
        )
    expected_deck = [color * 5 + rank for color, rank in game.deck_order]
    observed_deck = np.asarray(
        result.hsm_lane.archive.card_identity[lane, :50]
    ).tolist()
    if observed_deck != expected_deck:
        raise SelectedRolloutTimingError(
            TimingFailureCode.HISTORY_DIVERGENCE,
            f"Game Index {game.game_index} Deck Order diverged.",
            diagnostic=TimingDiagnostic.from_facts(
                game_index=game.game_index,
                game_seed=game.game_seed,
                fact="Deck Order",
                expected=expected_deck,
                observed=observed_deck,
            ),
        )
    archive_causes = (
        bool(result.archive_life_exhausted[lane]),
        bool(result.archive_fireworks_complete[lane]),
        bool(result.archive_deck_exhausted[lane]),
    )
    if archive_causes != expected_values[9:12]:
        raise SelectedRolloutTimingError(
            TimingFailureCode.HISTORY_DIVERGENCE,
            f"Game Index {game.game_index} archive terminal facts diverged.",
            diagnostic=TimingDiagnostic.from_facts(
                game_index=game.game_index,
                game_seed=game.game_seed,
                timed_turn=int(result.terminal_turns[lane]),
                action=game.canonical_action_ids[-1],
                fact="archive terminal causes",
                expected=expected_values[9:12],
                observed=archive_causes,
            ),
        )


def _timed_turn_diagnostic(
    result: SelectedRolloutResult,
    turn: int,
    expected_lanes: tuple[int, ...],
    observed_lanes: tuple[int, ...],
    *,
    fact: str,
) -> TimingDiagnostic:
    """Retain available game and action coordinates for a callback defect."""

    changed = sorted(set(expected_lanes) ^ set(observed_lanes))
    lane = changed[0] if changed else (expected_lanes[0] if expected_lanes else None)
    action = None
    if lane is not None and 0 <= turn < result.retained_action_ids.shape[1]:
        observed_action = int(result.retained_action_ids[lane, turn])
        action = observed_action if observed_action >= 0 else None
    return TimingDiagnostic.from_facts(
        game_index=None if lane is None else int(result.game_indexes[lane]),
        game_seed=None if lane is None else int(result.game_seeds[lane]),
        timed_turn=turn,
        action=action,
        fact=fact,
        expected=expected_lanes,
        observed=observed_lanes,
    )


def _validate_timed_turns(result: SelectedRolloutResult) -> None:
    """Match every single batch timing to the synchronized device active mask."""

    expected_count = int(jnp.max(result.action_counts))
    if len(result.timed_turns) != expected_count:
        raise SelectedRolloutTimingError(
            TimingFailureCode.CALLBACK_PROTOCOL,
            "Selected Rollout Timed Turn count diverged.",
            diagnostic=TimingDiagnostic.from_facts(
                fact="Timed Turn count",
                expected=expected_count,
                observed=len(result.timed_turns),
            ),
        )
    masks = np.asarray(result.active_masks)
    for expected_turn, measurement in enumerate(result.timed_turns):
        if (
            type(measurement.turn) is not int
            or measurement.turn != expected_turn
            or type(measurement.duration_ns) is not int
            or measurement.duration_ns < 0
        ):
            raise SelectedRolloutTimingError(
                TimingFailureCode.CALLBACK_PROTOCOL,
                f"Selected Rollout Timed Turn {expected_turn} diverged.",
                diagnostic=TimingDiagnostic.from_facts(
                    timed_turn=expected_turn,
                    fact="Timed Turn record",
                    expected={"turn": expected_turn, "duration": "nonnegative integer"},
                    observed={
                        "turn": measurement.turn,
                        "duration_ns": measurement.duration_ns,
                    },
                ),
            )
        expected_lanes = tuple(
            int(index) for index in np.flatnonzero(masks[measurement.turn])
        )
        if measurement.active_lanes != expected_lanes:
            raise SelectedRolloutTimingError(
                TimingFailureCode.CALLBACK_MASK,
                f"Selected Rollout Timed Turn {measurement.turn} mask diverged.",
                diagnostic=_timed_turn_diagnostic(
                    result,
                    measurement.turn,
                    expected_lanes,
                    measurement.active_lanes,
                    fact="callback active mask",
                ),
            )


def validate_selected_rollout_result(
    result: SelectedRolloutResult,
    games: tuple[PresetGame, ...],
) -> None:
    """Revalidate all collector, chronology, replay, layout, and terminal facts."""

    _validate_timed_turns(result)
    _validate_result(result, games)


def _invalid_history_error(
    final: _RolloutCarry,
    games: tuple[PresetGame, ...],
) -> SelectedRolloutTimingError:
    """Describe the first failed lane without publishing its completed peers."""

    invalid_lanes = np.flatnonzero(~np.asarray(final.valid))
    lane = int(invalid_lanes[0])
    game = games[lane]
    action_count = len(game.canonical_action_ids)
    transition_count = int(final.hsm_lane.archive.transition_count[lane])
    terminal_turn = int(final.terminal_turns[lane])
    if 0 <= terminal_turn < action_count - 1:
        code = TimingFailureCode.TERMINAL_CHRONOLOGY
        timed_turn = terminal_turn
        expected, observed = action_count - 1, terminal_turn
        fact = "terminal Timed Turn"
    elif transition_count >= action_count:
        code = TimingFailureCode.TERMINAL_CHRONOLOGY
        timed_turn = max(0, action_count - 1)
        expected, observed = True, False
        fact = "final action terminal"
    else:
        code = TimingFailureCode.ILLEGAL_ACTION
        timed_turn = transition_count
        expected, observed = "authority-legal action", "rejected action"
        fact = "pre-action legality"
    action = game.canonical_action_ids[timed_turn]
    return SelectedRolloutTimingError(
        code,
        f"Game Index {game.game_index} history failed at Timed Turn {timed_turn}.",
        diagnostic=TimingDiagnostic.from_facts(
            game_index=game.game_index,
            game_seed=game.game_seed,
            timed_turn=timed_turn,
            action=action,
            fact=fact,
            expected=expected,
            observed=observed,
        ),
    )


def execute_corpus_prefix(
    num_games: int,
    *,
    hsm_enabled: bool = True,
    corpus: PresetGameCorpus | None = None,
    clock_ns: Callable[[], int] = perf_counter_ns,
    event_sink: TimedTurnEventSink | None = None,
) -> SelectedRolloutResult:
    """Compile and execute one complete consecutive corpus prefix.

    Args:
        num_games: Number of consecutive corpus games selected from Game Seed zero.
        hsm_enabled: Whether each Timed Turn evaluates the selected-action HSM.
        corpus: Validated corpus override; the package-owned corpus is the default.
        clock_ns: Authoritative worker clock sampled around each concurrent HSM
            makespan after the start event and before the completion event.
        event_sink: Optional receiver for transport copies emitted outside the
            authoritative Timed Turn timestamps.

    Returns:
        The validated finite-rollout result and complete authoritative timings.
    """

    if type(num_games) is not int or not 1 <= num_games <= 10:
        raise ValueError("Selected Rollout game count must be an integer from 1 to 10.")
    if type(hsm_enabled) is not bool:
        raise ValueError("Selected Rollout HSM state must be Boolean.")
    if jax.default_backend() != "cpu":
        raise ValueError("Selected Rollout Timing supports only the CPU backend.")
    try:
        selected_corpus = load_preset_game_corpus() if corpus is None else corpus
    except (OSError, ValueError) as error:
        raise SelectedRolloutTimingError(
            TimingFailureCode.CORPUS_INVALID,
            "Selected Rollout Preset Game Corpus could not be validated.",
            diagnostic=TimingDiagnostic.from_facts(
                fact="corpus validation",
                expected="complete checksum-pinned corpus v1",
                observed=type(error).__name__,
            ),
        ) from error
    games = _select_corpus_prefix(selected_corpus, num_games)
    actions, action_counts = _rectangular_actions(selected_corpus, num_games)
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = CanonicalReplay()
    initial = _initialize_carry(environment, replay, num_games)
    collector = TimedTurnCollector(
        capacity=MAX_TRANSITIONS,
        clock_ns=clock_ns,
        event_sink=event_sink,
    )
    rollout = jax.jit(
        _make_rollout(
            environment,
            replay,
            actions,
            action_counts,
            collector,
            hsm_enabled=hsm_enabled,
        )
    )
    final, timed_turns = execute_compiled_rollout(rollout, initial, collector)
    if not bool(jnp.all(final.valid & ~final.active)):
        raise _invalid_history_error(final, games)
    result = _project_result(final, games, action_counts, timed_turns)
    validate_selected_rollout_result(result, games)
    return result
