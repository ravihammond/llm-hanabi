"""Headless trained-policy-vs-WillFlame Bot eval driver."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from willflame_interface.bridge import (
    ACTION_END,
    HandOrderTracker,
    bot_action_to_jax,
    extract_deck_order,
    fireworks_score,
    jax_action_to_bot,
    pairs_to_bot_deck,
)
from willflame_interface.client import WillFlameClient

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "src" / "willflame_interface" / "server.js"
PROXY_EVAL_DIR = ROOT / "src" / "obl" / "obl_train" / "proxy_eval"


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
class EvalResult:
    """Aggregate outcome of a WillFlame cross-play eval run."""

    requested_games: int
    completed_games: int
    policy_seat: int
    bot_seat: int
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
    games: list[GameResult]


class WillFlameGameCrash(RuntimeError):
    """A bot-adapter failure for one game that can be excluded from scoring."""


def run_eval(
    *,
    policy_config: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    seed_file: str | Path | None = None,
    bot_url: str | None = None,
    num_games: int = 1,
    policy_seat: int = 0,
    level: int = 1,
    action_selection: str = "greedy",
    run_seed: int = 0,
    output_path: str | Path | None = None,
    verbose: bool = False,
    strict: bool = False,
) -> EvalResult:
    """Run a one-seat trained-policy-vs-WillFlame Bot evaluation."""

    if num_games < 1:
        raise ValueError("num_games must be at least 1.")
    if policy_seat not in (0, 1):
        raise ValueError("policy_seat must be 0 or 1.")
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
                raise RuntimeError(_format_adapter_failure(str(exc), stdout, stderr)) from exc
            bot_url = f"ws://127.0.0.1:{port}"

        rng = jax.random.PRNGKey(run_seed)
        for game_index in range(num_games):
            rng, game_rng = jax.random.split(rng)
            try:
                result = _play_one_game(
                    game_index=game_index,
                    rng=game_rng,
                    env=env,
                    policy=policy,
                    bot_url=bot_url,
                    policy_seat=policy_seat,
                    level=level,
                    action_selection=action_selection,
                    verbose=verbose,
                )
            except WillFlameGameCrash:
                crashes += 1
                if strict:
                    raise
                continue
            results.append(result)
            _print_progress(result, results, crashes)

        aggregate = _aggregate_results(
            results=results,
            requested_games=num_games,
            policy_seat=policy_seat,
            level=level,
            action_selection=action_selection,
            run_seed=run_seed,
            policy_config=str(policy_config_path),
            checkpoint_dir=str(Path(checkpoint_dir)) if checkpoint_dir is not None else None,
            seed_file=str(Path(seed_file)) if seed_file is not None else None,
            adapter_pid=adapter_pid,
            crash_count=crashes,
        )
        if output_path is not None:
            _write_results(Path(output_path), aggregate)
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

    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    tmp.close()
    return Path(
        make_model_cfg(
            Path(checkpoint_dir),
            tmp.name,
            params_path=Path(seed_file) if seed_file is not None else None,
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
    obs, state = env.reset(rng)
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
            try:
                if actor == bot_seat:
                    bot_action = client.request_action()
                    jax_action = bot_action_to_jax(bot_action, actor=actor, tracker=tracker)
                else:
                    jax_action = int(np.asarray(policy_actions[actor]))
                    bot_action = jax_action_to_bot(jax_action, actor=actor, tracker=tracker)

                if verbose:
                    print(f"game={game_index} turn={turns} actor={actor} action={jax_action} bot={bot_action}")

                if bot_action["type"] == ACTION_END:
                    break

                actions = {
                    "agent_0": jax_action if actor == 0 else env.num_moves - 1,
                    "agent_1": jax_action if actor == 1 else env.num_moves - 1,
                }
                obs, state, _, dones, _ = env.step_env(None, state, actions)
                client.notify_action(actor=actor, action=bot_action)
                tracker.apply_bot_action(actor=actor, action=bot_action)
            except Exception as exc:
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
    policy_seat: int,
    level: int,
    action_selection: str,
    run_seed: int,
    policy_config: str | None = None,
    checkpoint_dir: str | None = None,
    seed_file: str | None = None,
    adapter_pid: int | None = None,
    crash_count: int,
) -> EvalResult:
    scores = np.asarray([game.score for game in results], dtype=np.float32)
    mean = float(np.mean(scores)) if len(scores) else None
    sem = float(np.std(scores, ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else 0.0 if len(scores) else None
    bomb_out_rate = float(np.mean([game.bombed for game in results])) if results else None
    return EvalResult(
        requested_games=requested_games,
        completed_games=len(results),
        policy_seat=policy_seat,
        bot_seat=1 - policy_seat,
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
        games=results,
    )


def _print_progress(result: GameResult, results: list[GameResult], crash_count: int) -> None:
    aggregate = _aggregate_results(
        results=results,
        requested_games=len(results),
        policy_seat=result.policy_seat,
        level=1,
        action_selection="greedy",
        run_seed=0,
        crash_count=crash_count,
    )
    print(
        f"Game {result.game_index + 1}: score={result.score} "
        f"mean={aggregate.mean:.3f} +/- {aggregate.standard_error:.3f} "
        f"bomb_out_rate={aggregate.bomb_out_rate:.4f}",
        flush=True,
    )


def _write_results(path: Path, result: EvalResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(result)
    path.write_text(json.dumps(data, indent=2) + "\n")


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
    parser.add_argument("--num-games", type=int, default=1)
    parser.add_argument("--policy-seat", type=int, choices=[0, 1], default=0)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--action-selection", choices=["greedy", "sample", "sampled"], default="greedy")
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
        f"bomb-out rate {_format_metric(result.bomb_out_rate, precision=4)}; crashes {result.crash_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
