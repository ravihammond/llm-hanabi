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

from llm_hanabi.game_seed import (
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
    """Run a trained-policy-vs-WillFlame Bot evaluation."""

    if num_games < 1:
        raise ValueError("num_games must be at least 1.")
    if policy_seat is not None and policy_seat not in (0, 1):
        raise ValueError("policy_seat must be 0 or 1.")
    if bot_seat is not None and bot_seat not in (0, 1):
        raise ValueError("bot_seat must be 0 or 1.")
    if policy_seat is not None and bot_seat is not None:
        raise ValueError("Provide only one of policy_seat or bot_seat.")
    action_selection = _normalize_action_selection(action_selection)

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

    process: subprocess.Popen[str] | None = None
    adapter_pid: int | None = None
    results: list[GameResult] = []
    crashes = 0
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

        game_seed_keys = keys_from_game_seed_range(run_seed, num_games)
        policy_seat_schedule = _policy_seat_schedule(
            num_games=num_games,
            policy_seat=policy_seat,
            bot_seat=bot_seat,
        )
        seat_requested_games = _bot_seat_requested_games(policy_seat_schedule)
        seat_crash_counts = {seat: 0 for seat in seat_requested_games}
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
    finally:
        if process is not None:
            _terminate_process(process)


def _resolve_policy_config(
    *,
    policy_config: str | Path | None,
    checkpoint_dir: str | Path | None,
    seed_file: str | Path | None,
) -> Path:
    if policy_config is not None:
        return Path(policy_config)
    if checkpoint_dir is None:
        raise ValueError("Provide either policy_config or checkpoint_dir.")

    _ensure_proxy_eval_on_path()
    from run_pipeline_eval import make_model_cfg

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
    _ensure_proxy_eval_on_path()
    from sample_crossplay import get_agents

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
        while not bool(np.asarray(state.terminal)):
            actor = int(np.asarray(jnp.argmax(state.cur_player_idx)))
            rng, action_rng = jax.random.split(rng)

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
            obs, state, _, dones, _ = env.step_env(None, state, actions)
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
            tracker.apply_bot_action(actor=actor, action=bot_action)
            legal_moves = env.get_legal_moves(state)
            done = bool(np.asarray(dones["__all__"]))
            turns += 1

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
    per_seat = {
        _bot_seat_key(seat): _aggregate_seat_results(
            seat=seat,
            requested_games=seat_requested_games[seat],
            crash_count=seat_crash_counts.get(seat, 0),
            results=[game for game in results if game.bot_seat == seat],
        )
        for seat in sorted(seat_requested_games)
    }
    mean, sem, bomb_out_rate = _score_summary(results)
    resolved_policy_seat = policy_seat
    resolved_bot_seat = bot_seat
    if resolved_policy_seat is not None and resolved_bot_seat is None:
        resolved_bot_seat = 1 - resolved_policy_seat
    if resolved_bot_seat is not None and resolved_policy_seat is None:
        resolved_policy_seat = 1 - resolved_bot_seat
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
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(result)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _results_artifact_path(output_path: str | Path | None, result: EvalResult) -> Path:
    """Resolve the caller-supplied or default per-run results artifact path."""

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
    slug = "".join(
        character if character.isalnum() or character in ("-", "_", ".") else "_"
        for character in value
    )
    return slug.strip("._") or "policy"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn_adapter(*, port: int) -> subprocess.Popen[str]:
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
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise TimeoutError(f"WillFlame adapter did not listen on 127.0.0.1:{port}.")


def _terminate_process(process: subprocess.Popen[str]) -> tuple[str, str]:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    return _read_process_output(process)


def _read_process_output(process: subprocess.Popen[str]) -> tuple[str, str]:
    stdout = _read_pipe_snapshot(getattr(process, "stdout", None))
    stderr = _read_pipe_snapshot(getattr(process, "stderr", None))
    return stdout, stderr


def _read_pipe_snapshot(pipe: Any) -> str:
    if pipe is None:
        return ""
    try:
        return pipe.read() or ""
    except Exception:
        return ""


def _format_adapter_failure(message: str, stdout: str, stderr: str) -> str:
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
    return (
        f"WillFlame game failed: game={game_index} turn={turn} actor={actor} "
        f"jax_action={jax_action} bot_action={bot_action!r}: {exc}"
    )


def _format_metric(value: float | None, *, precision: int) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def _format_seat_breakdown(per_seat: dict[str, SeatAggregate]) -> str:
    return "; ".join(
        (
            f"bot_seat {seat.bot_seat}: {seat.completed_games}/{seat.requested_games} "
            f"mean={_format_metric(seat.mean, precision=3)} +/- "
            f"{_format_metric(seat.standard_error, precision=3)}"
        )
        for seat in per_seat.values()
    )


def _bot_seat_key(seat: int) -> str:
    return f"bot_seat_{seat}"


def _policy_seat_schedule(
    *, num_games: int, policy_seat: int | None, bot_seat: int | None
) -> list[int]:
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
    bot_seat_schedule = [1 - policy_seat for policy_seat in policy_seat_schedule]
    return {
        seat: sum(scheduled_seat == seat for scheduled_seat in bot_seat_schedule)
        for seat in sorted(set(bot_seat_schedule))
    }


def _ensure_proxy_eval_on_path() -> None:
    # The existing eval scripts import sibling modules as top-level names.
    # Mirror that runtime path setup so the driver can reuse them one-way.
    for path in (PROXY_EVAL_DIR, PROXY_EVAL_DIR.parent):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _normalize_action_selection(action_selection: str) -> str:
    if action_selection == "sampled":
        return "sample"
    if action_selection in ("greedy", "sample"):
        return action_selection
    raise ValueError("action_selection must be 'greedy', 'sample', or 'sampled'.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the eval driver."""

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
    """Run the CLI entry point."""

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


if __name__ == "__main__":
    main()
