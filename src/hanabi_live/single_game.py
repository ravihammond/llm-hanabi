"""Run authoritative Hanabi.live Single Game sessions and preserve shared APIs."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from hanabi_live.bot_game_mirror import BotGameMirror as BotGameMirror
from hanabi_live.bot_protocol import BotFailureError as BotFailureError
from hanabi_live.bot_protocol import SubprocessBotBridge
from hanabi_live.control_api import CreatedSingleGame, ResearchControlClient
from hanabi_live.single_game_protocol import (
    BotFactory as BotFactory,
    DEFAULT_BOT_ACTION_DELAY_SECONDS as DEFAULT_BOT_ACTION_DELAY_SECONDS,
    _bot_bridge_model_path as _bot_bridge_model_path,
    _bot_runtime_kind as _bot_runtime_kind,
    _replay_payload as _replay_payload,
    _start_game_payload as _start_game_payload,
    _write_failure_artifact as _write_failure_artifact,
    _print_replay_written,
)
from hanabi_live.single_game_runtime import SingleGameRuntime


def run_single_game_live_slice(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    replay_dir: Path,
    control_client: ResearchControlClient,
    bot_factory: BotFactory = SubprocessBotBridge.from_model_path,
    poll_interval_seconds: float = 0.25,
    timeout_seconds: float | None = None,
    bot_action_delay_seconds: float = DEFAULT_BOT_ACTION_DELAY_SECONDS,
    sleeper: Callable[[float], None] = time.sleep,
    willflame_runtime: Any | None = None,
    willflame_specs: list[Any] | None = None,
    willflame_runtime_started: bool = False,
) -> Path:
    """Run one live Single Game through Hanabi.live and write its Saved Replay."""

    return SingleGameRuntime(
        created_game=created_game,
        payload=payload,
        replay_dir=replay_dir,
        control_client=control_client,
        bot_factory=bot_factory,
        poll_interval_seconds=poll_interval_seconds,
        timeout_seconds=timeout_seconds,
        bot_action_delay_seconds=bot_action_delay_seconds,
        sleeper=sleeper,
        willflame_runtime=willflame_runtime,
        willflame_specs=willflame_specs,
        willflame_runtime_started=willflame_runtime_started,
    ).run_once()


def run_persistent_single_game(
    *,
    created_game: CreatedSingleGame,
    payload: dict,
    replay_dir: Path,
    control_client: ResearchControlClient,
    layout_resolver: Callable[..., Any] | None = None,
    bot_factory: BotFactory = SubprocessBotBridge.from_model_path,
    poll_interval_seconds: float = 0.25,
    timeout_seconds: float | None = None,
    bot_action_delay_seconds: float = DEFAULT_BOT_ACTION_DELAY_SECONDS,
    sleeper: Callable[[float], None] = time.sleep,
    replay_written: Callable[[Path], None] | None = None,
    willflame_runtime: Any | None = None,
    willflame_specs: list[Any] | None = None,
    willflame_runtime_started: bool = False,
    stop_after_ready: bool = False,
) -> None:
    """Run a persistent Single Game session until interruption or readiness.

    The function owns bot and optional Willflame runtime startup and shutdown,
    advances each Game Attempt from Hanabi.live Canonical Public Events, and
    writes completed Saved Replays. When ``stop_after_ready`` is true, it stops
    after the runtimes have reached their operational boundary.

    Raises:
        BotFailureError: If a bot runtime fails or the live session cannot be
            advanced safely.
    """

    if layout_resolver is None:
        from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout

        layout_resolver = resolve_seeded_initial_layout
    SingleGameRuntime(
        created_game=created_game,
        payload=payload,
        replay_dir=replay_dir,
        control_client=control_client,
        bot_factory=bot_factory,
        poll_interval_seconds=poll_interval_seconds,
        timeout_seconds=timeout_seconds,
        bot_action_delay_seconds=bot_action_delay_seconds,
        sleeper=sleeper,
        willflame_runtime=willflame_runtime,
        willflame_specs=willflame_specs,
        willflame_runtime_started=willflame_runtime_started,
        layout_resolver=layout_resolver,
        replay_written=replay_written or _print_replay_written,
    ).run_persistent(stop_after_ready=stop_after_ready)
