#!/usr/bin/env python3
"""PROTOTYPE: explore the proposed hsm-profiler command configuration.

Question: Does a default Selected Rollout Timing workload, switched explicitly
with ``--time-rollout`` or ``--inspect-boundary``, preserve the existing
Boundary Catalogue Inspection invocation while keeping each workload's options
separate and unambiguous?

Run from the repository root with:

    uv run python prototypes/hsm_profiler_cli_union_244.py

This is a throwaway interactive model. Enter command arguments and inspect the
fully normalized configuration; it does not execute JAX or HSM code.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import shlex
from typing import Literal, Sequence, TypeAlias


_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_RESET = "\x1b[0m"
_UINT32_MAX = (1 << 32) - 1
_ACTION_WIDTHS = {2: 20, 3: 30, 4: 38, 5: 48}
_MAX_REPLAY_BOUNDARIES = {2: 89, 3: 80, 4: 79, 5: 72}
_LEGACY_ALIASES = {
    "--run-seed": "--seed",
    "--replay-boundary": "--turn",
    "--preset-action-ids": "--preset-actions",
}


class PrototypeArgumentParser(argparse.ArgumentParser):
    """Argument parser that reports errors to the interactive shell."""

    def error(self, message: str) -> None:
        raise ValueError(message)


@dataclass(frozen=True)
class SharedCommandOptions:
    """Command-owned output and worker-supervision settings."""

    json_output: str | None
    timeout_seconds: float
    heartbeat_interval_seconds: float
    sample_interval_seconds: float
    termination_grace_seconds: float


@dataclass(frozen=True)
class SelectedRolloutTimingConfig:
    """Configuration for complete preset-game timing."""

    workload: Literal["selected_rollout_timing"]
    corpus_id: Literal["willflame_hgroup_level1_5p_v1"]
    run_seed: Literal[0]
    first_game_index: Literal[0]
    num_players: Literal[5]
    num_games: int
    hsm_enabled: bool


@dataclass(frozen=True)
class BoundaryCatalogueInspectionConfig:
    """Configuration for read-only inspection at one Replay Boundary."""

    workload: Literal["boundary_catalogue_inspection"]
    run_seed: int
    game_index: int
    replay_boundary: int
    preset_action_ids: tuple[int, ...]
    num_players: int
    include_search_choices: bool


WorkloadConfig: TypeAlias = (
    SelectedRolloutTimingConfig | BoundaryCatalogueInspectionConfig
)


@dataclass(frozen=True)
class ProfilerCommandConfig:
    """Closed command envelope containing one workload variant."""

    workload: WorkloadConfig
    shared: SharedCommandOptions


def _parser() -> PrototypeArgumentParser:
    parser = PrototypeArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--time-rollout", action="store_true")
    selectors.add_argument("--inspect-boundary", action="store_true")

    parser.add_argument("--num-games", type=int)
    parser.add_argument("--disable-hsm", action="store_true")

    parser.add_argument("--seed", type=int)
    parser.add_argument("--game-index", type=int)
    parser.add_argument("--turn", type=int)
    parser.add_argument("--preset-actions")
    parser.add_argument("--num-players", type=int, choices=tuple(_ACTION_WIDTHS))
    parser.add_argument("--show-search-choices", action="store_true")

    parser.add_argument("--json-output")
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--heartbeat-interval-seconds", type=float)
    parser.add_argument("--sample-interval-seconds", type=float)
    parser.add_argument("--termination-grace-seconds", type=float)
    return parser


def _strip_command_prefix(argv: Sequence[str]) -> list[str]:
    tokens = list(argv)
    if tokens[:3] == ["uv", "run", "hsm-profiler"]:
        return tokens[3:]
    if tokens[:1] == ["hsm-profiler"]:
        return tokens[1:]
    return tokens


def _normalize_legacy_aliases(argv: Sequence[str]) -> list[str]:
    return [_LEGACY_ALIASES.get(token, token) for token in argv]


def _logical_option_names(argv: Sequence[str]) -> set[str]:
    names: set[str] = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        names.add(token.split("=", 1)[0].removeprefix("--").replace("-", "_"))
    return names


def _positive_finite(value: float, option: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{option} must be finite and greater than zero")
    return value


def _shared_options(values: argparse.Namespace) -> SharedCommandOptions:
    return SharedCommandOptions(
        json_output=getattr(values, "json_output", None),
        timeout_seconds=_positive_finite(
            getattr(values, "timeout_seconds", 120.0), "--timeout-seconds"
        ),
        heartbeat_interval_seconds=_positive_finite(
            getattr(values, "heartbeat_interval_seconds", 5.0),
            "--heartbeat-interval-seconds",
        ),
        sample_interval_seconds=_positive_finite(
            getattr(values, "sample_interval_seconds", 0.25),
            "--sample-interval-seconds",
        ),
        termination_grace_seconds=_positive_finite(
            getattr(values, "termination_grace_seconds", 2.0),
            "--termination-grace-seconds",
        ),
    )


def _parse_action_ids(raw: str) -> tuple[int, ...]:
    if raw == "":
        return ()
    try:
        return tuple(int(value) for value in raw.split(","))
    except ValueError as exc:
        raise ValueError("--preset-actions must be a comma-separated list of integers") from exc


def _selected_rollout_config(
    values: argparse.Namespace,
) -> SelectedRolloutTimingConfig:
    num_games = getattr(values, "num_games", 1)
    if not 1 <= num_games <= 10:
        raise ValueError("--num-games must be between 1 and 10")
    return SelectedRolloutTimingConfig(
        workload="selected_rollout_timing",
        corpus_id="willflame_hgroup_level1_5p_v1",
        run_seed=0,
        first_game_index=0,
        num_players=5,
        num_games=num_games,
        hsm_enabled=not getattr(values, "disable_hsm", False),
    )


def _boundary_catalogue_config(
    values: argparse.Namespace,
) -> BoundaryCatalogueInspectionConfig:
    if not hasattr(values, "preset_actions"):
        raise ValueError(
            "Boundary Catalogue Inspection requires --preset-actions; "
            "use an empty value for Replay Boundary 0"
        )

    run_seed = getattr(values, "seed", 0)
    game_index = getattr(values, "game_index", 0)
    replay_boundary = getattr(values, "turn", 0)
    num_players = getattr(values, "num_players", 2)
    if run_seed < 0 or game_index < 0:
        raise ValueError("--seed and --game-index must be nonnegative")
    if run_seed + game_index > _UINT32_MAX:
        raise ValueError("Run Seed plus Game Index must fit in an unsigned 32-bit value")
    if replay_boundary < 0:
        raise ValueError("--turn must be nonnegative")
    if replay_boundary > _MAX_REPLAY_BOUNDARIES[num_players]:
        raise ValueError(
            f"--turn must not exceed {_MAX_REPLAY_BOUNDARIES[num_players]} "
            f"for {num_players} players"
        )

    source_actions = _parse_action_ids(values.preset_actions)
    if len(source_actions) < replay_boundary:
        raise ValueError(
            f"--turn {replay_boundary} requires at least {replay_boundary} preset actions"
        )
    retained_actions = source_actions[:replay_boundary]
    action_width = _ACTION_WIDTHS[num_players]
    for action_id in retained_actions:
        if not 0 <= action_id < action_width:
            raise ValueError(
                f"retained preset action IDs must be between 0 and {action_width - 1} "
                f"for {num_players} players"
            )

    return BoundaryCatalogueInspectionConfig(
        workload="boundary_catalogue_inspection",
        run_seed=run_seed,
        game_index=game_index,
        replay_boundary=replay_boundary,
        preset_action_ids=retained_actions,
        num_players=num_players,
        include_search_choices=getattr(values, "show_search_choices", False),
    )


def parse_prototype_argv(argv: Sequence[str]) -> ProfilerCommandConfig:
    """Parse one prototype invocation into the proposed closed union."""

    stripped = _strip_command_prefix(argv)
    normalized = _normalize_legacy_aliases(stripped)
    option_names = _logical_option_names(normalized)
    values = _parser().parse_args(normalized)

    boundary_options = {
        "seed",
        "game_index",
        "turn",
        "preset_actions",
        "num_players",
        "show_search_choices",
    }
    timing_options = {"num_games", "disable_hsm"}
    supplied_boundary = option_names & boundary_options
    supplied_timing = option_names & timing_options

    explicit_timing = getattr(values, "time_rollout", False)
    explicit_boundary = getattr(values, "inspect_boundary", False)
    if explicit_timing and supplied_boundary:
        names = ", ".join(f"--{name.replace('_', '-')}" for name in sorted(supplied_boundary))
        raise ValueError(f"{names} can be used only with --inspect-boundary")
    if explicit_boundary and supplied_timing:
        names = ", ".join(f"--{name.replace('_', '-')}" for name in sorted(supplied_timing))
        raise ValueError(f"{names} can be used only with --time-rollout")
    if not explicit_timing and not explicit_boundary and supplied_boundary and supplied_timing:
        raise ValueError(
            "timing and boundary options cannot be mixed; choose --time-rollout "
            "or --inspect-boundary"
        )

    # Selector-free legacy boundary arguments remain Boundary Catalogue
    # Inspection; a truly bare command defaults to Selected Rollout Timing.
    use_boundary = explicit_boundary or (not explicit_timing and bool(supplied_boundary))
    workload: WorkloadConfig
    if use_boundary:
        workload = _boundary_catalogue_config(values)
    else:
        workload = _selected_rollout_config(values)
    return ProfilerCommandConfig(workload=workload, shared=_shared_options(values))


def _state_json(config: ProfilerCommandConfig | None) -> str:
    if config is None:
        return "No command has been entered yet."
    return json.dumps(asdict(config), indent=2, sort_keys=True)


def _render(
    command: str | None,
    config: ProfilerCommandConfig | None,
    error: str | None,
) -> None:
    print("\033[2J\033[H", end="")
    print(f"{_BOLD}hsm-profiler CLI union prototype{_RESET}")
    print(
        f"{_DIM}Enter arguments only, hsm-profiler ..., or uv run hsm-profiler ...{_RESET}\n"
    )
    print(f"{_BOLD}Last command{_RESET}")
    print(command if command is not None else "(none)")
    print(f"\n{_BOLD}Normalized state{_RESET}")
    if error is not None:
        print(f"ERROR: {error}")
    else:
        print(_state_json(config))
    print(f"\n{_BOLD}Try these{_RESET}")
    print(f"{_DIM}<empty>{_RESET}                         default timing: one game, HSM on")
    print(f"{_DIM}--num-games 10{_RESET}                  seeds 0..9, HSM on")
    print(f"{_DIM}--num-games 3 --disable-hsm{_RESET}     seeds 0..2, HSM off")
    print(f"{_DIM}--inspect-boundary --preset-actions ''{_RESET}")
    print(f"{_DIM}--preset-actions 28,6,9,4 --turn 2 --num-players 5{_RESET}")
    print(f"\n{_BOLD}[q]{_RESET} {_DIM}quit{_RESET}")


def main() -> None:
    """Run the throwaway interactive command parser."""

    command: str | None = None
    config: ProfilerCommandConfig | None = None
    error: str | None = None
    while True:
        _render(command, config, error)
        try:
            command = input("\nargv> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if command.strip().lower() in {"q", "quit", "exit"}:
            return
        try:
            config = parse_prototype_argv(shlex.split(command))
            error = None
        except (ValueError, argparse.ArgumentError) as exc:
            config = None
            error = str(exc)


if __name__ == "__main__":
    main()
