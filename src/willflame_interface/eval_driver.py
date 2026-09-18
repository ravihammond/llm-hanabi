"""Headless trained-policy-vs-WillFlame Bot eval driver."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from rl.game_seed import (
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)

from willflame_interface.bridge import (
    ACTION_END,
    HandOrderTracker,
    bot_action_to_jax,
    extract_deck_order,
    fireworks_score,
    jax_action_to_bot,
    pairs_to_bot_deck,
)
from willflame_interface.client import WillFlameAdapterError, WillFlameClient

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "src" / "willflame_interface" / "server.js"
PROXY_EVAL_DIR = ROOT / "src" / "obl" / "obl_train" / "proxy_eval"
DEFAULT_RESULTS_DIR = Path("willflame-results")


@dataclass(frozen=True)
class GameResult:
    """Outcome of one completed cross-play game."""

    game_index: int
    policy_seat: int
    bot_seat: int
    score: int
    bombed: bool
    turns: int


@dataclass(frozen=True)
class SeatAggregate:
    """Score summary for one bot seat."""

    requested_games: int
    completed_games: int
    bot_seat: int
    policy_seat: int
    mean: float | None
    standard_error: float | None
    bomb_out_rate: float | None
    crash_count: int
    scores: list[int]


@dataclass(frozen=True)
class EvalResult:
    """Aggregate outcome of a WillFlame cross-play eval run."""

    requested_games: int
    completed_games: int
    # These are concrete only for single-seat debug runs. Both-seat evals carry
    # the concrete seat identities in per_seat and per-game results instead.
    policy_seat: int | None
    bot_seat: int | None
    level: int
    action_selection: str
    run_seed: int
    policy_config: str | None
    checkpoint_dir: str | None
    seed_file: str | None
    adapter_pid: int | None
    mean: float | None
    standard_error: float | None
    bomb_out_rate: float | None
    crash_count: int
    per_seat: dict[str, SeatAggregate]
    games: list[GameResult]


class WillFlameGameCrash(RuntimeError):
    """A bot-adapter failure for one game that can be excluded from scoring."""


def run_eval(
    *,
    policy_config: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    seed_file: str | Path | None = None,
    bot_url: str | None = None,
    num_games: int = 2,
    policy_seat: int | None = None,
    bot_seat: int | None = None,
    level: int = 1,
    action_selection: str = "greedy",
    run_seed: int = 0,
    output_path: str | Path | None = None,
    verbose: bool = False,
    strict: bool = False,
) -> EvalResult:
    """Run a trained-policy-vs-WillFlame Bot evaluation.

    Args:
        policy_config: Explicit policy configuration path, when supplied.
        checkpoint_dir: Checkpoint directory used to synthesize a policy configuration.
        seed_file: Optional model parameter file within the checkpoint directory.
        bot_url: WebSocket endpoint of the bot adapter.
        num_games: Number of requested games.
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.
        level: Bot convention level.
        action_selection: Policy action selection mode.
        run_seed: First public game seed in the consecutive seed schedule.
        output_path: Explicit result artifact path, or None for the default location.
        verbose: Whether to print each selected game action.
        strict: Whether an adapter failure aborts the evaluation.

    Returns:
        Aggregate results for completed games, including per-seat crash counts.
    """

    _validate_eval_request(num_games, policy_seat, bot_seat)

    action_selection = _normalize_action_selection(action_selection)

    # Resolve the policy before acquiring any adapter process.
    env, policy_config_path, policy = _prepare_eval_policy(
        policy_config, checkpoint_dir, seed_file, action_selection
    )

    return _run_with_adapter(
        bot_url, run_seed, num_games, policy_seat, bot_seat, env, policy, level,
        action_selection, verbose, strict, policy_config_path, checkpoint_dir,
        seed_file, output_path
    )


def _resolve_policy_config(
    *,
    policy_config: str | Path | None,
    checkpoint_dir: str | Path | None,
    seed_file: str | Path | None,
) -> Path:
    """Resolve an explicit configuration or synthesize one for a checkpoint.

    Args:
        policy_config: Explicit policy configuration path, when supplied.
        checkpoint_dir: Checkpoint directory used to synthesize a policy configuration.
        seed_file: Optional model parameter file within the checkpoint directory.

    Returns:
        Explicit or synthesized policy configuration path.
    """

    # An explicit configuration wins; otherwise resolve checkpoint inputs before writing
    # the temporary YAML.
    if policy_config is not None:
        return Path(policy_config)
    if checkpoint_dir is None:
        raise ValueError("Provide either policy_config or checkpoint_dir.")

    _ensure_proxy_eval_on_path()
    from obl.obl_train.proxy_eval.run_pipeline_eval import make_model_cfg

    resolved_checkpoint_dir = Path(checkpoint_dir).resolve()
    resolved_seed_file = Path(seed_file).resolve() if seed_file is not None else None
    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    tmp.close()

    return Path(
        make_model_cfg(
            resolved_checkpoint_dir,
            tmp.name,
            params_path=resolved_seed_file,
        )
    )


def _build_policy(policy_config: Path, *, env: HanabiEnv, action_selection: str) -> Any:
    """Load the existing cross-play policy with the established CLI defaults.

    Args:
        policy_config: Explicit policy configuration path, when supplied.
        env: Hanabi environment used for this evaluation.
        action_selection: Policy action selection mode.

    Returns:
        First policy constructed by the existing cross-play factory.
    """

    _ensure_proxy_eval_on_path()
    from obl.obl_train.proxy_eval.sample_crossplay import get_agents

    # Reuse sample_crossplay's policy factory without refactoring it into a
    # library API in this slice; the namespace mirrors its CLI defaults.
    args = SimpleNamespace(
        pol1_cfg=str(policy_config),
        pol2_cfg=str(policy_config),
        preprocessing_features=[1024],
        lstm_features=[512],
        postprocessing_features=[256],
        dropout=0.0,
        act_fn="gelu",
        pol1_preprocessing_features=None,
        pol1_lstm_features=None,
        pol1_postprocessing_features=None,
        pol1_act_fn=None,
        pol2_preprocessing_features=None,
        pol2_lstm_features=None,
        pol2_postprocessing_features=None,
        pol2_act_fn=None,
        pol1_type=None,
        pol2_type=None,
        pol1_params=None,
        pol2_params=None,
        pol1_z_npy=None,
        pol1_yaml_with_z=None,
        pol2_z_npy=None,
        pol2_yaml_with_z=None,
        pol1_config_yaml=None,
        pol2_config_yaml=None,
        eval_mode=action_selection,
        action_dim=int(env.num_moves),
    )

    return get_agents(args, env, action_dim=int(env.num_moves))[0]


def _play_one_game(
    *,
    game_index: int,
    rng: jax.Array,
    env: HanabiEnv,
    policy: Any,
    bot_url: str,
    policy_seat: int,
    level: int,
    action_selection: str,
    verbose: bool,
) -> GameResult:
    """Play one seeded game with synchronized policy and bot state.

    Args:
        game_index: Zero-based game index within the evaluation.
        rng: JAX key at the current evaluation phase.
        env: Hanabi environment used for this evaluation.
        policy: Loaded policy with its existing inference interface.
        bot_url: WebSocket endpoint of the bot adapter.
        policy_seat: Concrete trained-policy seat for this scheduled game.
        level: Bot convention level.
        action_selection: Policy action selection mode.
        verbose: Whether to print each selected game action.

    Returns:
        Score, terminal status, seats, and turn count for this game.
    """

    # Reset with the public game key, then derive the separate key used for policy
    # decisions.
    bot_seat = 1 - policy_seat
    reset_key = rng
    rng = runtime_key_from_game_seed_key(reset_key)
    obs, state = env.reset(reset_key)
    deck = pairs_to_bot_deck(extract_deck_order(state))
    tracker = HandOrderTracker(deck_size=len(deck))
    legal_moves = env.get_legal_moves(state)
    hidden_state = _initialize_policy_hidden(policy, len(env.agents))
    done = False
    turns = 0

    with WillFlameClient(bot_url) as client:
        client.start_game(
            deck=deck,
            players=["Alice", "Bob"],
            bot_seat=bot_seat,
            convention="HGroup",
            level=level,
        )
        state, turns = _play_client_turns(
            state, rng, legal_moves, policy, env, obs, done, hidden_state,
            action_selection, bot_seat, client, game_index, turns, tracker, verbose
        )

    return GameResult(
        game_index=game_index,
        policy_seat=policy_seat,
        bot_seat=bot_seat,
        score=fireworks_score(state.fireworks),
        bombed=bool(np.asarray(state.out_of_lives)),
        turns=turns,
    )


def _policy_act(
    policy: Any,
    *,
    obs: dict[str, Any],
    done: bool,
    legal_moves: dict[str, Any],
    rng: jax.Array,
    hidden_state: Any,
    env_state: Any,
    action_selection: str,
) -> tuple[np.ndarray, Any]:
    # RLConvPolicy needs raw env state for convention-aware observation repair;
    # actor-only policies use the smaller sample_crossplay act signature.
    """Invoke the policy signature appropriate to its existing policy family.

    Args:
        policy: Loaded policy with its existing inference interface.
        obs: Current observations keyed by environment agent.
        done: Whether the previous transition ended the game.
        legal_moves: Legal-action masks keyed by environment agent.
        rng: JAX key at the current evaluation phase.
        hidden_state: Policy recurrent state carried between turns.
        env_state: Current unbatched environment state.
        action_selection: Policy action selection mode.

    Returns:
        Policy actions as a NumPy array and updated recurrent state.
    """

    if policy.__class__.__name__ == "RLConvPolicy":
        actions, hidden_state = policy.act(
            obs,
            done,
            legal_moves,
            rng,
            hidden_state,
            env_state=env_state,
            eval_mode=action_selection,
        )
    else:
        actions, hidden_state = policy.act(
            obs,
            done,
            legal_moves,
            rng,
            hidden_state,
            eval_mode=action_selection,
        )

    return np.asarray(actions), hidden_state


def _initialize_policy_hidden(policy: Any, num_agents: int) -> Any:
    # sample_crossplay wraps actor-only and ActorCritic policies with different
    # hidden-state signatures; support both without changing that module.
    """Initialize either supported policy hidden-state signature.

    Args:
        policy: Loaded policy with its existing inference interface.
        num_agents: Number of policy observation streams.

    Returns:
        Initial hidden state produced by the policy.
    """

    try:
        return policy.initialize_hidden_state()
    except TypeError:
        return policy.initialize_hidden_state(num_agents)


def _aggregate_results(
    *,
    results: list[GameResult],
    requested_games: int,
    policy_seat: int | None,
    bot_seat: int | None = None,
    seat_requested_games: dict[int, int] | None = None,
    seat_crash_counts: dict[int, int] | None = None,
    level: int,
    action_selection: str,
    run_seed: int,
    policy_config: str | None = None,
    checkpoint_dir: str | None = None,
    seed_file: str | None = None,
    adapter_pid: int | None = None,
    crash_count: int,
) -> EvalResult:
    """Build combined and per-seat summaries without changing game weights.

    Args:
        results: Successfully completed games in their original order.
        requested_games: Number of games requested for this aggregate.
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.
        seat_requested_games: Requested game counts indexed by bot seat.
        seat_crash_counts: Excluded adapter failure counts indexed by bot seat.
        level: Bot convention level.
        action_selection: Policy action selection mode.
        run_seed: First public game seed in the consecutive seed schedule.
        policy_config: Explicit policy configuration path, when supplied.
        checkpoint_dir: Checkpoint directory used to synthesize a policy configuration.
        seed_file: Optional model parameter file within the checkpoint directory.
        adapter_pid: Process identifier of the locally spawned adapter, if any.
        crash_count: Number of excluded adapter failures.

    Returns:
        Combined evaluation result with per-seat and individual game details.
    """

    # Preserve completed-game weighting while retaining requested budgets and per-seat
    # crash counts.
    seat_requested_games, seat_crash_counts = _resolve_seat_counts(
        seat_requested_games, bot_seat, policy_seat, results, seat_crash_counts
    )

    per_seat = _aggregate_by_seat(seat_requested_games, seat_crash_counts, results)

    mean, sem, bomb_out_rate = _score_summary(results)
    resolved_policy_seat, resolved_bot_seat = _resolve_result_seats(
        policy_seat, bot_seat
    )

    return EvalResult(
        requested_games=requested_games,
        completed_games=len(results),
        policy_seat=resolved_policy_seat,
        bot_seat=resolved_bot_seat,
        level=level,
        action_selection=action_selection,
        run_seed=run_seed,
        policy_config=policy_config,
        checkpoint_dir=checkpoint_dir,
        seed_file=seed_file,
        adapter_pid=adapter_pid,
        mean=mean,
        standard_error=sem,
        bomb_out_rate=bomb_out_rate,
        crash_count=crash_count,
        per_seat=per_seat,
        games=results,
    )


def _aggregate_seat_results(
    *,
    seat: int,
    requested_games: int,
    crash_count: int,
    results: list[GameResult],
) -> SeatAggregate:
    """Summarize scores and excluded failures for one bot seat.

    Args:
        seat: Bot seat whose results are being summarized.
        requested_games: Number of games requested for this aggregate.
        crash_count: Number of excluded adapter failures.
        results: Successfully completed games in their original order.

    Returns:
        Requested counts, completed scores, and metrics for this bot seat.
    """

    # Keep the individual score list alongside the metrics used for the seat summary.
    mean, sem, bomb_out_rate = _score_summary(results)

    return SeatAggregate(
        requested_games=requested_games,
        completed_games=len(results),
        bot_seat=seat,
        policy_seat=1 - seat,
        mean=mean,
        standard_error=sem,
        bomb_out_rate=bomb_out_rate,
        crash_count=crash_count,
        scores=[game.score for game in results],
    )


def _score_summary(
    results: list[GameResult],
) -> tuple[float | None, float | None, float | None]:
    """Compute the established score, standard error, and bomb-out summaries.

    Args:
        results: Successfully completed games in their original order.

    Returns:
        Mean score, standard error, and bomb-out rate, or None without games.
    """

    # Use the original float32 scores and sample standard error; empty runs have no
    # metrics.
    scores = np.asarray([game.score for game in results], dtype=np.float32)
    mean = float(np.mean(scores)) if len(scores) else None
    sem = (
        float(np.std(scores, ddof=1) / np.sqrt(len(scores)))
        if len(scores) > 1
        else 0.0 if len(scores) else None
    )
    bomb_out_rate = (
        float(np.mean([game.bombed for game in results])) if results else None
    )

    return mean, sem, bomb_out_rate


def _combined_seat_summary(
    seats: Iterable[SeatAggregate],
) -> tuple[float | None, float | None, float | None]:
    """Combine completed seat summaries with their existing weighting.

    Args:
        seats: Per-seat aggregates to combine.

    Returns:
        Combined mean, standard error, and bomb-out rate.
    """

    # Combine only completed seats and propagate their standard errors with the original
    # weighting.
    completed_seats = [seat for seat in seats if seat.mean is not None]
    if not completed_seats:
        return None, None, None
    mean = float(np.mean([seat.mean for seat in completed_seats]))
    sem = float(
        np.sqrt(sum((seat.standard_error or 0.0) ** 2 for seat in completed_seats))
        / len(completed_seats)
    )
    bomb_out_rate = float(np.mean([seat.bomb_out_rate for seat in completed_seats]))

    return mean, sem, bomb_out_rate


def _print_progress(
    result: GameResult,
    results: list[GameResult],
    crash_count: int,
    *,
    seat_requested_games: dict[int, int],
) -> None:
    """Print the completed game and current evaluation summary.

    Args:
        result: Game or evaluation result to report.
        results: Successfully completed games in their original order.
        crash_count: Number of excluded adapter failures.
        seat_requested_games: Requested game counts indexed by bot seat.
    """

    # Build the same aggregate used by final reporting before formatting this game
    # progress line.
    aggregate = _aggregate_results(
        results=results,
        requested_games=sum(seat_requested_games.values()),
        policy_seat=result.policy_seat if len(seat_requested_games) == 1 else None,
        bot_seat=result.bot_seat if len(seat_requested_games) == 1 else None,
        seat_requested_games=seat_requested_games,
        level=1,
        action_selection="greedy",
        run_seed=0,
        crash_count=crash_count,
    )
    seat_summary = _format_seat_breakdown(aggregate.per_seat)
    print(
        f"Game {result.game_index + 1}: score={result.score} "
        f"mean={aggregate.mean:.3f} +/- {aggregate.standard_error:.3f} "
        f"bomb_out_rate={aggregate.bomb_out_rate:.4f}; {seat_summary}",
        flush=True,
    )


def _write_results(path: Path, result: EvalResult) -> None:
    """Serialize the complete evaluation dataclass to the JSON artifact.

    Args:
        path: Destination result artifact path.
        result: Game or evaluation result to report.
    """

    # Create the destination directory and serialize nested dataclasses with the
    # established JSON layout.
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(result)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _results_artifact_path(output_path: str | Path | None, result: EvalResult) -> Path:
    """Resolve the caller-supplied or default per-run results artifact path.

    Args:
        output_path: Explicit result artifact path, or None for the default location.
        result: Game or evaluation result to report.

    Returns:
        Explicit destination or a unique default result artifact path.
    """

    if output_path is not None:
        return Path(output_path)

    # Prefer the most specific model identity available, then include run
    # parameters that distinguish otherwise similar result artifacts.
    model_path = (
        result.seed_file or result.policy_config or result.checkpoint_dir or "policy"
    )
    model_id = _filename_slug(Path(model_path).stem or Path(model_path).name)
    seat_id = (
        f"bot-seat-{result.bot_seat}" if result.bot_seat is not None else "both-seats"
    )
    filename = (
        f"{model_id}-seed-{result.run_seed}-level-{result.level}-"
        f"{seat_id}-{time.time_ns()}.json"
    )

    return DEFAULT_RESULTS_DIR / filename


def _filename_slug(value: str) -> str:
    """Convert a model identity to the established safe filename component.

    Args:
        value: Value to format for output.

    Returns:
        Model identity containing only the permitted filename characters.
    """

    # Retain safe model-name characters and provide a stable fallback for an empty
    # identity.
    slug = "".join(
        character if character.isalnum() or character in ("-", "_", ".") else "_"
        for character in value
    )

    return slug.strip("._") or "policy"


def _free_port() -> int:
    """Ask the operating system for an available loopback port.

    Returns:
        Available loopback port number.
    """

    # Bind a temporary loopback socket so the operating system selects the candidate
    # adapter port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn_adapter(*, port: int) -> subprocess.Popen[str]:
    """Launch the local Node adapter with the established command and pipes.

    Args:
        port: Loopback port used by the local adapter.

    Returns:
        Spawned adapter process with captured standard output and error.
    """

    # Keep the adapter command arguments and captured streams identical to the existing
    # launcher.
    return subprocess.Popen(
        [
            "node",
            "--experimental-strip-types",
            str(SERVER),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_server(port: int, *, timeout: float = 10.0) -> None:
    """Wait for the adapter to accept loopback connections.

    Args:
        port: Loopback port used by the local adapter.
        timeout: Maximum time to wait, in seconds.
    """

    # Poll the loopback listener until the existing deadline, without issuing any bot
    # requests.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise TimeoutError(f"WillFlame adapter did not listen on 127.0.0.1:{port}.")


def _terminate_process(process: subprocess.Popen[str]) -> tuple[str, str]:
    """Terminate the adapter, escalating to kill after the existing timeout.

    Args:
        process: Locally spawned adapter process.

    Returns:
        Captured adapter standard output and standard error.
    """

    # Allow graceful termination first, then kill only if the original five-second wait
    # expires.
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)

    return _read_process_output(process)


def _read_process_output(process: subprocess.Popen[str]) -> tuple[str, str]:
    """Read available adapter output streams after termination.

    Args:
        process: Locally spawned adapter process.

    Returns:
        Captured standard output and standard error strings.
    """

    # Missing output streams are valid for externally supplied process doubles.
    stdout = _read_pipe_snapshot(getattr(process, "stdout", None))
    stderr = _read_pipe_snapshot(getattr(process, "stderr", None))

    return stdout, stderr


def _read_pipe_snapshot(pipe: Any) -> str:
    """Read an optional output stream while tolerating read failures.

    Args:
        pipe: Optional adapter output stream.

    Returns:
        Available stream contents, or an empty string when unavailable.
    """

    # Shutdown diagnostics must tolerate absent or unreadable pipes.
    if pipe is None:
        return ""
    try:
        return pipe.read() or ""
    except Exception:
        return ""


def _format_adapter_failure(message: str, stdout: str, stderr: str) -> str:
    """Include both adapter output streams in a startup failure message.

    Args:
        message: Original adapter startup failure description.
        stdout: Captured adapter standard output.
        stderr: Captured adapter standard error.

    Returns:
        Failure message followed by captured adapter output.
    """

    # Include both streams even when one is empty so startup failures retain their
    # context.
    return (
        f"{message}\n"
        f"Adapter stdout:\n{stdout.strip() or '<empty>'}\n"
        f"Adapter stderr:\n{stderr.strip() or '<empty>'}"
    )


def _format_game_failure(
    exc: Exception,
    *,
    game_index: int,
    turn: int,
    actor: int,
    jax_action: int | None,
    bot_action: Any,
) -> str:
    """Include game, turn, actor, and action context in a bot failure.

    Args:
        exc: Original adapter exception.
        game_index: Zero-based game index within the evaluation.
        turn: Zero-based turn index used in failure diagnostics.
        actor: Seat taking the current action.
        jax_action: Action expressed in the JAXMARL action space, if available.
        bot_action: Action expressed in the bot protocol.

    Returns:
        Failure message containing the original game and action context.
    """

    # Preserve the attempted action and the original adapter error in the same
    # diagnostic.
    return (
        f"WillFlame game failed: game={game_index} turn={turn} actor={actor} "
        f"jax_action={jax_action} bot_action={bot_action!r}: {exc}"
    )


def _format_metric(value: float | None, *, precision: int) -> str:
    """Format an optional metric with the requested precision.

    Args:
        value: Value to format for output.
        precision: Number of digits after the decimal point.

    Returns:
        Formatted metric or the established unavailable-value marker.
    """

    # All-excluded runs use the established unavailable marker instead of numeric
    # formatting.
    if value is None:
        return "n/a"

    return f"{value:.{precision}f}"


def _format_seat_breakdown(per_seat: dict[str, SeatAggregate]) -> str:
    """Format the per-seat completion counts and score summaries.

    Args:
        per_seat: Aggregate results indexed by bot-seat label.

    Returns:
        Semicolon-separated completion and score summaries.
    """

    # Report seats in the insertion order of the aggregate mapping.
    return "; ".join(
        (
            f"bot_seat {seat.bot_seat}: {seat.completed_games}/{seat.requested_games} "
            f"mean={_format_metric(seat.mean, precision=3)} +/- "
            f"{_format_metric(seat.standard_error, precision=3)}"
        )
        for seat in per_seat.values()
    )


def _bot_seat_key(seat: int) -> str:
    """Return the established result mapping key for a bot seat.

    Args:
        seat: Bot seat whose results are being summarized.

    Returns:
        Bot seat label used in serialized evaluation results.
    """

    # Keep the serialized seat label stable for existing result consumers.
    return f"bot_seat_{seat}"


def _policy_seat_schedule(
    *, num_games: int, policy_seat: int | None, bot_seat: int | None
) -> list[int]:
    """Construct the stable fixed-seat or nearly balanced seat schedule.

    Args:
        num_games: Number of requested games.
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.

    Returns:
        Policy seats in the established game order.
    """

    if policy_seat is not None:
        return [policy_seat] * num_games
    if bot_seat is not None:
        return [1 - bot_seat] * num_games
    # In both-seat mode the caller has already supplied an even game budget, so
    # each bot seat gets the same number of games in a stable, reproducible order.
    bot_seat_zero_games = (num_games + 1) // 2
    bot_seat_one_games = num_games // 2

    return [1] * bot_seat_zero_games + [0] * bot_seat_one_games


def _bot_seat_requested_games(policy_seat_schedule: list[int]) -> dict[int, int]:
    """Count requested games for each bot seat in the schedule.

    Args:
        policy_seat_schedule: Policy seats in scheduled game order.

    Returns:
        Requested game counts indexed by bot seat.
    """

    # Count the complementary bot seats without changing the scheduled game order.
    bot_seat_schedule = [1 - policy_seat for policy_seat in policy_seat_schedule]

    return {
        seat: sum(scheduled_seat == seat for scheduled_seat in bot_seat_schedule)
        for seat in sorted(set(bot_seat_schedule))
    }


def _ensure_proxy_eval_on_path() -> None:
    # Qualified proxy modules still depend on some legacy sibling imports.
    # Keep their lookup paths until the namespace activation ticket removes them.
    """Retain legacy sibling-import lookup until namespace activation.

    """

    for path in (PROXY_EVAL_DIR, PROXY_EVAL_DIR.parent):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _normalize_action_selection(action_selection: str) -> str:
    """Resolve the sampled alias and reject unsupported action modes.

    Args:
        action_selection: Policy action selection mode.

    Returns:
        Canonical greedy or sample selection mode.
    """

    # The public sampled spelling aliases the existing sample policy mode.
    if action_selection == "sampled":
        return "sample"
    if action_selection in ("greedy", "sample"):
        return action_selection
    raise ValueError("action_selection must be 'greedy', 'sample', or 'sampled'.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the eval driver.

    Args:
        argv: Command-line arguments, or None to use the process arguments.

    Returns:
        Parsed command-line namespace with the established defaults.
    """

    # Keep mutually exclusive model sources and seat selectors alongside the established
    # CLI defaults.
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--policy-config", type=Path)
    source.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--seed-file", type=Path)
    parser.add_argument("--bot-url")
    parser.add_argument("--num-games", type=int, default=2)
    seat = parser.add_mutually_exclusive_group()
    seat.add_argument("--policy-seat", type=int, choices=[0, 1])
    seat.add_argument("--bot-seat", type=int, choices=[0, 1])
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument(
        "--action-selection", choices=["greedy", "sample", "sampled"], default="greedy"
    )
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--strict", action="store_true")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the CLI entry point.

    Args:
        argv: Command-line arguments, or None to use the process arguments.
    """

    # Forward parsed options unchanged, then print the aggregate produced by the
    # evaluation.
    args = parse_args(argv)
    result = run_eval(
        policy_config=args.policy_config,
        checkpoint_dir=args.checkpoint_dir,
        seed_file=args.seed_file,
        bot_url=args.bot_url,
        num_games=args.num_games,
        policy_seat=args.policy_seat,
        bot_seat=args.bot_seat,
        level=args.level,
        action_selection=args.action_selection,
        run_seed=args.run_seed,
        output_path=args.output,
        verbose=args.verbose,
        strict=args.strict,
    )
    print(
        f"WillFlame eval over {result.completed_games}/{result.requested_games} games: "
        f"{_format_metric(result.mean, precision=3)} +/- {_format_metric(result.standard_error, precision=3)}; "
        f"bomb-out rate {_format_metric(result.bomb_out_rate, precision=4)}; crashes {result.crash_count}; "
        f"{_format_seat_breakdown(result.per_seat)}",
        flush=True,
    )


def _validate_eval_request(num_games, policy_seat, bot_seat):
    """Validate the game budget and optional seat selection.

    Args:
        num_games: Number of requested games.
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.
    """

    # Reject invalid budgets and seat combinations before constructing the environment
    # or policy.
    if num_games < 1:
        raise ValueError("num_games must be at least 1.")
    if policy_seat is not None and policy_seat not in (0, 1):
        raise ValueError("policy_seat must be 0 or 1.")
    if bot_seat is not None and bot_seat not in (0, 1):
        raise ValueError("bot_seat must be 0 or 1.")
    if policy_seat is not None and bot_seat is not None:
        raise ValueError("Provide only one of policy_seat or bot_seat.")


def _prepare_eval_policy(policy_config, checkpoint_dir, seed_file, action_selection):
    """Create the environment and load the requested trained policy.

    Args:
        policy_config: Explicit policy configuration path, when supplied.
        checkpoint_dir: Checkpoint directory used to synthesize a policy configuration.
        seed_file: Optional model parameter file within the checkpoint directory.
        action_selection: Policy action selection mode.

    Returns:
        Environment, resolved policy path, and loaded policy.
    """

    # Construct the two-player environment before resolving and loading the existing
    # policy factory.
    env = HanabiEnv(num_agents=2, shuffle_player_order=False)
    policy_config_path = _resolve_policy_config(
        policy_config=policy_config,
        checkpoint_dir=checkpoint_dir,
        seed_file=seed_file,
    )
    policy = _build_policy(
        policy_config_path,
        env=env,
        action_selection=action_selection,
    )

    return env, policy_config_path, policy


def _run_scheduled_games(
    run_seed, num_games, policy_seat, bot_seat, env, policy, bot_url, level,
    action_selection, verbose, strict, results, crashes
):
    """Play the consecutive seed schedule and count excluded bot failures.

    Args:
        run_seed: First public game seed in the consecutive seed schedule.
        num_games: Number of requested games.
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.
        env: Hanabi environment used for this evaluation.
        policy: Loaded policy with its existing inference interface.
        bot_url: WebSocket endpoint of the bot adapter.
        level: Bot convention level.
        action_selection: Policy action selection mode.
        verbose: Whether to print each selected game action.
        strict: Whether an adapter failure aborts the evaluation.
        results: Successfully completed games in their original order.
        crashes: Number of adapter failures encountered so far.

    Returns:
        Total crash count, requested seat counts, and per-seat crash counts.
    """

    game_seed_keys = keys_from_game_seed_range(run_seed, num_games)
    policy_seat_schedule = _policy_seat_schedule(
        num_games=num_games,
        policy_seat=policy_seat,
        bot_seat=bot_seat,
    )
    seat_requested_games = _bot_seat_requested_games(policy_seat_schedule)
    seat_crash_counts = {seat: 0 for seat in seat_requested_games}

    # Seed order stays tied to game order even when a bot game is excluded.
    for game_index, game_policy_seat in enumerate(policy_seat_schedule):
        game_rng = game_seed_keys[game_index]
        try:
            result = _play_one_game(
                game_index=game_index,
                rng=game_rng,
                env=env,
                policy=policy,
                bot_url=bot_url,
                policy_seat=game_policy_seat,
                level=level,
                action_selection=action_selection,
                verbose=verbose,
            )
        except WillFlameGameCrash:
            crashes += 1
            seat_crash_counts[1 - game_policy_seat] += 1
            if strict:
                raise
            continue
        results.append(result)
        _print_progress(
            result, results, crashes, seat_requested_games=seat_requested_games
        )

    return crashes, seat_requested_games, seat_crash_counts


def _finish_eval(
    results, num_games, policy_seat, bot_seat, seat_requested_games, seat_crash_counts,
    level, action_selection, run_seed, policy_config_path, checkpoint_dir, seed_file,
    adapter_pid, crashes, output_path
):
    """Aggregate completed games and write the requested result artifact.

    Args:
        results: Successfully completed games in their original order.
        num_games: Number of requested games.
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.
        seat_requested_games: Requested game counts indexed by bot seat.
        seat_crash_counts: Excluded adapter failure counts indexed by bot seat.
        level: Bot convention level.
        action_selection: Policy action selection mode.
        run_seed: First public game seed in the consecutive seed schedule.
        policy_config_path: Resolved or synthesized policy configuration path.
        checkpoint_dir: Checkpoint directory used to synthesize a policy configuration.
        seed_file: Optional model parameter file within the checkpoint directory.
        adapter_pid: Process identifier of the locally spawned adapter, if any.
        crashes: Number of adapter failures encountered so far.
        output_path: Explicit result artifact path, or None for the default location.

    Returns:
        Aggregate evaluation results written to the artifact.
    """

    # Record resolved model identities in the aggregate before choosing and writing its
    # artifact.
    aggregate = _aggregate_results(
        results=results,
        requested_games=num_games,
        policy_seat=policy_seat,
        bot_seat=bot_seat,
        seat_requested_games=seat_requested_games,
        seat_crash_counts=seat_crash_counts,
        level=level,
        action_selection=action_selection,
        run_seed=run_seed,
        policy_config=str(policy_config_path),
        checkpoint_dir=(
            str(Path(checkpoint_dir)) if checkpoint_dir is not None else None
        ),
        seed_file=str(Path(seed_file)) if seed_file is not None else None,
        adapter_pid=adapter_pid,
        crash_count=crashes,
    )
    _write_results(_results_artifact_path(output_path, aggregate), aggregate)

    return aggregate


def _choose_game_action(
    actor, bot_seat, client, game_index, turns, tracker, policy_actions
):
    """Translate the acting seat action while preserving bot failure context.

    Args:
        actor: Seat taking the current action.
        bot_seat: Concrete bot seat for this scheduled game.
        client: Connected bot adapter client.
        game_index: Zero-based game index within the evaluation.
        turns: Number of completed game turns.
        tracker: Current mapping between hand positions and bot card orders.
        policy_actions: Policy actions indexed by seat.

    Returns:
        Bot protocol action and corresponding JAXMARL action identifier.
    """

    # Only adapter failures are excluded; local action-conversion errors must still
    # propagate.
    bot_action: Any = None
    jax_action: int | None = None
    if actor == bot_seat:
        try:
            bot_action = client.request_action()
        except (WillFlameAdapterError, TimeoutError) as exc:
            raise WillFlameGameCrash(
                _format_game_failure(
                    exc,
                    game_index=game_index,
                    turn=turns,
                    actor=actor,
                    jax_action=jax_action,
                    bot_action=bot_action,
                )
            ) from exc
        jax_action = bot_action_to_jax(bot_action, actor=actor, tracker=tracker)
    else:
        jax_action = int(np.asarray(policy_actions[actor]))
        bot_action = jax_action_to_bot(jax_action, actor=actor, tracker=tracker)

    return bot_action, jax_action


def _notify_game_action(client, actor, bot_action, game_index, turns, jax_action):
    """Notify the adapter after stepping and attach context to bot failures.

    Args:
        client: Connected bot adapter client.
        actor: Seat taking the current action.
        bot_action: Action expressed in the bot protocol.
        game_index: Zero-based game index within the evaluation.
        turns: Number of completed game turns.
        jax_action: Action expressed in the JAXMARL action space, if available.
    """

    # Wrap adapter notification failures after the environment step without swallowing
    # bridge errors.
    try:
        client.notify_action(actor=actor, action=bot_action)
    except (WillFlameAdapterError, TimeoutError) as exc:
        raise WillFlameGameCrash(
            _format_game_failure(
                exc,
                game_index=game_index,
                turn=turns,
                actor=actor,
                jax_action=jax_action,
                bot_action=bot_action,
            )
        ) from exc


def _play_client_turns(
    state, rng, legal_moves, policy, env, obs, done, hidden_state, action_selection,
    bot_seat, client, game_index, turns, tracker, verbose
):
    """Advance policy state on every turn and apply the acting seat action.

    Args:
        state: Current unbatched environment state.
        rng: JAX key at the current evaluation phase.
        legal_moves: Legal-action masks keyed by environment agent.
        policy: Loaded policy with its existing inference interface.
        env: Hanabi environment used for this evaluation.
        obs: Current observations keyed by environment agent.
        done: Whether the previous transition ended the game.
        hidden_state: Policy recurrent state carried between turns.
        action_selection: Policy action selection mode.
        bot_seat: Concrete bot seat for this scheduled game.
        client: Connected bot adapter client.
        game_index: Zero-based game index within the evaluation.
        turns: Number of completed game turns.
        tracker: Current mapping between hand positions and bot card orders.
        verbose: Whether to print each selected game action.

    Returns:
        Final game state and completed turn count.
    """

    while not bool(np.asarray(state.terminal)):
        actor = int(np.asarray(jnp.argmax(state.cur_player_idx)))
        rng, action_rng = jax.random.split(rng)

        # Advance the policy carry on bot turns as well as policy turns.
        legal_for_policy = legal_moves
        if hasattr(policy, "mask_legal_moves"):
            legal_for_policy = policy.mask_legal_moves(env, state, legal_moves)
        policy_actions, hidden_state = _policy_act(
            policy,
            obs=obs,
            done=done,
            legal_moves=legal_for_policy,
            rng=action_rng,
            hidden_state=hidden_state,
            env_state=state,
            action_selection=action_selection,
        )

        bot_action, jax_action = _choose_game_action(
            actor, bot_seat, client, game_index, turns, tracker, policy_actions
        )

        if verbose:
            print(
                f"game={game_index} turn={turns} actor={actor} action={jax_action} bot={bot_action}"
            )

        if bot_action["type"] == ACTION_END:
            break

        actions = {
            "agent_0": jax_action if actor == 0 else env.num_moves - 1,
            "agent_1": jax_action if actor == 1 else env.num_moves - 1,
        }
        # Apply the environment action before notifying and updating hand order.
        obs, state, _, dones, _ = env.step_env(None, state, actions)
        _notify_game_action(client, actor, bot_action, game_index, turns, jax_action)

        tracker.apply_bot_action(actor=actor, action=bot_action)
        legal_moves = env.get_legal_moves(state)
        done = bool(np.asarray(dones["__all__"]))
        turns += 1

    return state, turns


def _run_with_adapter(
    bot_url, run_seed, num_games, policy_seat, bot_seat, env, policy, level,
    action_selection, verbose, strict, policy_config_path, checkpoint_dir, seed_file,
    output_path
):
    """Own local adapter cleanup while running the evaluation schedule.

    Args:
        bot_url: WebSocket endpoint of the bot adapter.
        run_seed: First public game seed in the consecutive seed schedule.
        num_games: Number of requested games.
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.
        env: Hanabi environment used for this evaluation.
        policy: Loaded policy with its existing inference interface.
        level: Bot convention level.
        action_selection: Policy action selection mode.
        verbose: Whether to print each selected game action.
        strict: Whether an adapter failure aborts the evaluation.
        policy_config_path: Resolved or synthesized policy configuration path.
        checkpoint_dir: Checkpoint directory used to synthesize a policy configuration.
        seed_file: Optional model parameter file within the checkpoint directory.
        output_path: Explicit result artifact path, or None for the default location.

    Returns:
        Aggregate evaluation results after all requested games.
    """

    process: subprocess.Popen[str] | None = None
    adapter_pid: int | None = None
    results: list[GameResult] = []
    crashes = 0

    # The outer owner also cleans up failures while collecting adapter metadata.
    try:
        if bot_url is None:
            port = _free_port()
            process = _spawn_adapter(port=port)
            adapter_pid = getattr(process, "pid", None)
            try:
                _wait_for_server(port)
            except Exception as exc:
                stdout, stderr = _terminate_process(process)
                process = None
                raise RuntimeError(
                    _format_adapter_failure(str(exc), stdout, stderr)
                ) from exc
            bot_url = f"ws://127.0.0.1:{port}"

        crashes, seat_requested_games, seat_crash_counts = _run_scheduled_games(
            run_seed, num_games, policy_seat, bot_seat, env, policy, bot_url, level,
            action_selection, verbose, strict, results, crashes
        )

        aggregate = _finish_eval(
            results, num_games, policy_seat, bot_seat, seat_requested_games,
            seat_crash_counts, level, action_selection, run_seed, policy_config_path,
            checkpoint_dir, seed_file, adapter_pid, crashes, output_path
        )

        return aggregate
    finally:
        if process is not None:
            _terminate_process(process)


def _resolve_seat_counts(
    seat_requested_games, bot_seat, policy_seat, results, seat_crash_counts
):
    """Resolve omitted seat budgets and default per-seat crash counts.

    Args:
        seat_requested_games: Requested game counts indexed by bot seat.
        bot_seat: Optional fixed seat for the bot.
        policy_seat: Optional fixed seat for the trained policy.
        results: Successfully completed games in their original order.
        seat_crash_counts: Excluded adapter failure counts indexed by bot seat.

    Returns:
        Requested game counts and crash counts indexed by bot seat.
    """

    # Infer missing budgets from completed results and preserve any explicitly supplied
    # crash counts.
    if seat_requested_games is None:
        if bot_seat is not None:
            seats = [bot_seat]
        elif policy_seat is not None:
            seats = [1 - policy_seat]
        else:
            seats = sorted({game.bot_seat for game in results})
        seat_requested_games = {
            seat: sum(game.bot_seat == seat for game in results) for seat in seats
        }
    if seat_crash_counts is None:
        seat_crash_counts = {seat: 0 for seat in seat_requested_games}

    return seat_requested_games, seat_crash_counts


def _resolve_result_seats(policy_seat, bot_seat):
    """Resolve the complementary fixed seat for single-seat results.

    Args:
        policy_seat: Optional fixed seat for the trained policy.
        bot_seat: Optional fixed seat for the bot.

    Returns:
        Resolved policy seat and bot seat for the result.
    """

    # A fixed policy or bot seat determines its complementary seat; mixed-seat runs
    # retain None.
    resolved_policy_seat = policy_seat
    resolved_bot_seat = bot_seat
    if resolved_policy_seat is not None and resolved_bot_seat is None:
        resolved_bot_seat = 1 - resolved_policy_seat
    if resolved_bot_seat is not None and resolved_policy_seat is None:
        resolved_policy_seat = 1 - resolved_bot_seat

    return resolved_policy_seat, resolved_bot_seat


def _aggregate_by_seat(seat_requested_games, seat_crash_counts, results):
    """Summarize completed games and excluded failures for each bot seat.

    Args:
        seat_requested_games: Requested game counts indexed by bot seat.
        seat_crash_counts: Excluded adapter failure counts indexed by bot seat.
        results: Successfully completed games in their original order.

    Returns:
        Per-seat aggregates keyed by the established bot-seat labels.
    """

    # Sort seat keys while keeping completed games in their original order within each
    # seat.
    per_seat = {
        _bot_seat_key(seat): _aggregate_seat_results(
            seat=seat,
            requested_games=seat_requested_games[seat],
            crash_count=seat_crash_counts.get(seat, 0),
            results=[game for game in results if game.bot_seat == seat],
        )
        for seat in sorted(seat_requested_games)
    }

    return per_seat


if __name__ == "__main__":
    main()
