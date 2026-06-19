from __future__ import annotations

import copy
import secrets
from pathlib import Path
from typing import Any, Mapping

import yaml

from hanabi_live.layout import SeededInitialLayout

SUPPORTED_MODES = {"single_game", "pregame_table"}
IDENTITY_DISPLAY_MODES = {"anonymous", "show_display_names"}
HUMAN_LOCATIONS = {"local", "remote"}


class ConfigError(ValueError):
    """Raised when a hanabi-live play config is invalid."""


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML play config."""

    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ConfigError("Config root must be a mapping.")
    return config


def parse_override_value(raw_value: str) -> Any:
    """Parse a CLI override value with YAML scalar semantics."""

    return yaml.safe_load(raw_value)


def apply_dot_path_override(config: dict[str, Any], path: str, value: Any) -> None:
    """Apply a generic dot-path override to a nested config mapping/list."""

    if not path:
        raise ConfigError("Override path must not be empty.")

    current: Any = config
    parts = path.split(".")
    for part in parts[:-1]:
        current = _descend_for_override(current, part)
    _set_override_value(current, parts[-1], value)


def resolve_play_config(
    config: Mapping[str, Any],
    *,
    named_overrides: Mapping[str, Any] | None = None,
    dot_path_overrides: list[tuple[str, Any]] | None = None,
    generated_seed: int | None = None,
) -> dict[str, Any]:
    """Validate and resolve a play config after CLI overrides."""

    mutable_config = copy.deepcopy(dict(config))
    for path, value in (named_overrides or {}).items():
        if value is not None:
            apply_dot_path_override(mutable_config, path, value)
    for path, value in dot_path_overrides or []:
        apply_dot_path_override(mutable_config, path, value)

    mode = mutable_config.get("mode")
    if mode not in SUPPORTED_MODES:
        raise ConfigError(
            f"mode must be one of {sorted(SUPPORTED_MODES)}, got {mode!r}."
        )

    raw_game = mutable_config.get("game") or {}
    if not isinstance(raw_game, dict):
        raise ConfigError("game must be a mapping.")

    game = _resolve_game(mode, raw_game, generated_seed=generated_seed)
    roster_players = _resolve_roster_players(mutable_config.get("roster"))
    return {
        "mode": mode,
        "game": game,
        "roster_players": roster_players,
    }


def attach_layout(
    resolved_config: Mapping[str, Any], layout: SeededInitialLayout
) -> dict[str, Any]:
    """Attach a Seeded Initial Layout artifact payload to a resolved config."""

    payload = copy.deepcopy(dict(resolved_config))
    payload["seeded_initial_layout"] = layout.to_dict()
    return payload


def generate_seed() -> int:
    """Generate a random positive Game Seed base."""

    return secrets.randbelow(2**31 - 1)


def _resolve_game(
    mode: str, raw_game: Mapping[str, Any], *, generated_seed: int | None
) -> dict[str, Any]:
    seed = raw_game.get("seed")
    if seed is None:
        seed = generated_seed if generated_seed is not None else generate_seed()
    seed = _coerce_non_negative_int(seed, "game.seed")

    if mode == "pregame_table" and "game_index" in raw_game:
        raise ConfigError("pregame_table configs must not include game.game_index.")

    game_index = raw_game.get("game_index", 0)
    game_index = _coerce_non_negative_int(game_index, "game.game_index")

    identity_display = raw_game.get("identity_display", "anonymous")
    if identity_display not in IDENTITY_DISPLAY_MODES:
        raise ConfigError(
            "game.identity_display must be one of "
            f"{sorted(IDENTITY_DISPLAY_MODES)}, got {identity_display!r}."
        )

    chat_enabled = raw_game.get("chat_enabled", False)
    if not isinstance(chat_enabled, bool):
        raise ConfigError("game.chat_enabled must be a boolean.")

    game_seed = seed + game_index
    return {
        "seed": seed,
        "game_index": game_index,
        "game_seed": game_seed,
        "identity_display": identity_display,
        "chat_enabled": chat_enabled,
    }


def _resolve_roster_players(raw_roster: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_roster, list) or len(raw_roster) < 2:
        raise ConfigError("roster must contain at least two Roster Players.")

    roster_players = []
    for roster_index, raw_player in enumerate(raw_roster):
        if not isinstance(raw_player, dict):
            raise ConfigError(f"roster.{roster_index} must be a mapping.")
        player_type = raw_player.get("type")
        player: dict[str, Any] = {
            "roster_index": roster_index,
            "roster_player_id": f"roster_player_{roster_index}",
            "type": player_type,
        }
        if player_type == "human":
            location = raw_player.get("location")
            if location not in HUMAN_LOCATIONS:
                raise ConfigError(
                    f"roster.{roster_index}.location must be local or remote for human players."
                )
            player["location"] = location
        elif player_type == "bot":
            model_path = raw_player.get("model_path")
            if not isinstance(model_path, str) or not model_path:
                raise ConfigError(
                    f"roster.{roster_index}.model_path is required for bot players."
                )
            player["model_path"] = model_path
        else:
            raise ConfigError(f"roster.{roster_index}.type must be human or bot.")
        _attach_optional_display_name(player, raw_player, roster_index)
        roster_players.append(player)
    return roster_players


def _attach_optional_display_name(
    player: dict[str, Any], raw_player: Mapping[str, Any], roster_index: int
) -> None:
    display_name = raw_player.get("display_name")
    if display_name is None:
        return
    if not isinstance(display_name, str) or not display_name:
        raise ConfigError(f"roster.{roster_index}.display_name must be a string.")
    player["display_name"] = display_name


def _coerce_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{field_name} must be a non-negative integer.")
    if isinstance(value, int):
        integer = value
    elif isinstance(value, str) and value.strip().isdecimal():
        integer = int(value)
    else:
        raise ConfigError(f"{field_name} must be a non-negative integer.")
    if integer < 0:
        raise ConfigError(f"{field_name} must be a non-negative integer.")
    return integer


def _descend_for_override(current: Any, part: str) -> Any:
    if isinstance(current, list):
        try:
            return current[int(part)]
        except (ValueError, IndexError) as exc:
            raise ConfigError(
                f"Cannot resolve list override component {part!r}."
            ) from exc
    if isinstance(current, dict):
        if part not in current:
            current[part] = {}
        return current[part]
    raise ConfigError(f"Cannot descend into override component {part!r}.")


def _set_override_value(current: Any, part: str, value: Any) -> None:
    if isinstance(current, list):
        try:
            current[int(part)] = value
        except (ValueError, IndexError) as exc:
            raise ConfigError(f"Cannot set list override component {part!r}.") from exc
    elif isinstance(current, dict):
        current[part] = value
    else:
        raise ConfigError(f"Cannot set override component {part!r}.")
