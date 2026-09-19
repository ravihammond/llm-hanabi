"""Validate play configuration and resolve reproducible live-session inputs."""

from __future__ import annotations

import copy
import re
import secrets
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from rl.game.game_seed_contract import MAX_GAME_SEED

from hanabi_live.layout import (
    SeededInitialLayout,
    seeded_initial_layout_from_mapping,
    validate_seeded_initial_layout,
)

SUPPORTED_MODES = {"single_game", "pregame_table"}
IDENTITY_DISPLAY_MODES = {"anonymous", "seat_names", "show_display_names"}
HUMAN_LOCATIONS = {"local", "remote"}
PLAYER_KINDS = {"human", "random", "model", "willflame"}
PLAYER_DISPLAY_NAME_KEYS = ("name", "display_name")
PLAYER_TOP_LEVEL_DISPLAY_NAME_KEYS = ("display_name",)
WILLFLAME_CONVENTIONS = {"h-group", "ref-sieve", "playful-sieve"}
WILLFLAME_H_GROUP_LEVELS = {*range(1, 12), 13}
MIN_PLAYERS = 2
MAX_PLAYERS = 6
PLAY_CONFIG_KEYS = {
    "anonymous",
    "game",
    "mode",
    "players",
    "seeded_initial_layout",
    "unified",
}
PLAYERS_CONFIG_HELP = """Allowed player config forms:
players:
  - human
  - human: local
  - human: remote
  - human:
      name: Ravi
  - human:
      location: remote
      name: Alicia
  - random
  - random:
      name: Random Bot
  - model: /path/to/model-folder
  - model:
      path: /path/to/model-folder
      name: Model Bot
  - willflame
  - willflame: h-group
  - willflame: ref-sieve
  - willflame: playful-sieve
  - willflame:
      convention: h-group
      level: 1
      name: Willflame
# Use nested name for player display names.
# display_name is accepted as a compatibility alias for older configs.
"""


class ConfigError(ValueError):
    """Raised when a hanabi-live play config is invalid."""


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML play config.

    Args:
        path: Path of the YAML play configuration.

    Returns:
        Configuration mapping loaded from YAML.
    """

    # Treat an empty YAML document as an empty configuration mapping.
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ConfigError("Config root must be a mapping.")
    return config


def parse_override_value(raw_value: str) -> Any:
    """Parse a CLI override value with YAML scalar semantics.

    Args:
        raw_value: CLI override text parsed with YAML scalar semantics.

    Returns:
        Value parsed using YAML scalar semantics.
    """

    # Share YAML scalar rules with values read from configuration files.
    return yaml.safe_load(raw_value)


def apply_dot_path_override(config: dict[str, Any], path: str, value: Any) -> None:
    """Apply a generic dot-path override to a nested config mapping/list.

    Args:
        config: Play configuration before normalization.
        path: Dot-separated mapping or list path to replace.
        value: Replacement value assigned at the terminal path component.
    """

    # Traverse containers in order before assigning the final component.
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
    player_overrides: Mapping[int, Any] | None = None,
    generated_seed: int | None = None,
) -> dict[str, Any]:
    """Validate and resolve a play config after CLI overrides.

    Args:
        config: Play configuration before normalization.
        named_overrides: Named CLI override values by configuration path.
        dot_path_overrides: Ordered dot-path override assignments.
        player_overrides: Replacement player definitions by zero-based roster index.
        generated_seed: Optional generated seed used when configuration omits one.

    Returns:
        A normalized configuration with resolved players and game settings.

    Raises:
        ConfigError: If the configuration or an override is invalid.
    """

    mutable_config = copy.deepcopy(dict(config))
    for path, value in (named_overrides or {}).items():
        if value is not None:
            apply_dot_path_override(mutable_config, path, value)
    for path, value in dot_path_overrides or []:
        apply_dot_path_override(mutable_config, path, value)
    _apply_player_overrides(mutable_config, player_overrides or {})

    if "roster" in mutable_config:
        raise _players_config_error(
            "Legacy play config key `roster` is not supported; use `players`."
        )
    unsupported_keys = set(mutable_config) - PLAY_CONFIG_KEYS
    if unsupported_keys:
        raise ConfigError(f"unsupported play config keys: {sorted(unsupported_keys)}.")
    mode = mutable_config.get("mode")
    if mode not in SUPPORTED_MODES:
        raise ConfigError(
            f"mode must be one of {sorted(SUPPORTED_MODES)}, got {mode!r}."
        )

    raw_game = mutable_config.get("game") or {}
    if not isinstance(raw_game, dict):
        raise ConfigError("game must be a mapping.")

    game = _resolve_game(
        mode,
        raw_game,
        anonymous=mutable_config.get("anonymous"),
        generated_seed=generated_seed,
    )
    roster_players = _resolve_players(
        mutable_config.get("players"),
        reveal_identities=game["identity_display"] == "show_display_names",
    )
    # Seat constraints depend on the complete normalized roster.
    _validate_roster_seats(roster_players, game)
    resolved = {
        "mode": mode,
        "game": game,
        "roster_players": roster_players,
    }
    # Attach the artifact only after ordinary configuration validation succeeds.
    resolved = _resolve_optional_layout(
        mutable_config, mode, roster_players, resolved
    )
    return resolved


def attach_layout(
    resolved_config: Mapping[str, Any], layout: SeededInitialLayout
) -> dict[str, Any]:
    """Attach a Seeded Initial Layout artifact payload to a resolved config.

    Args:
        resolved_config: Normalized play configuration.
        layout: Validated seeded deck and seat assignment artifact.

    Returns:
        Copied configuration containing the layout and controller assignments.
    """

    # Copy the configuration so attaching an artifact does not mutate its caller.
    payload = copy.deepcopy(dict(resolved_config))
    payload["seeded_initial_layout"] = layout.to_dict()
    payload["controller_seat_assignments"] = _controller_seat_assignments(
        payload["roster_players"],
        layout,
    )
    return payload


def _controller_seat_assignments(
    roster_players: list[dict[str, Any]], layout: SeededInitialLayout
) -> dict[str, str]:
    """Resolve configured controllers onto seats after layout resolution.

    Args:
        roster_players: Resolved players in configured roster order.
        layout: Validated seeded deck and seat assignment artifact.

    Returns:
        Controller IDs mapped to physical seat IDs.
    """

    natural_seat_by_roster_index = {
        roster_index: seat_index
        for seat_index, roster_index in enumerate(layout.seat_order)
    }
    constrained = {
        str(player["roster_player_id"]): int(player["required_seat"])
        for player in roster_players
        if "required_seat" in player
    }
    assignments = {
        controller_id: f"seat_{seat_index}"
        for controller_id, seat_index in constrained.items()
    }
    reserved_seats = set(constrained.values())
    unconstrained = sorted(
        (
            natural_seat_by_roster_index[int(player["roster_index"])],
            str(player["roster_player_id"]),
        )
        for player in roster_players
        if "required_seat" not in player
    )
    available_seats = (
        seat_index
        for seat_index in range(len(roster_players))
        if seat_index not in reserved_seats
    )
    # Preserve the natural controller order across the seats left by constraints.
    for (_, controller_id), seat_index in zip(unconstrained, available_seats):
        assignments[controller_id] = f"seat_{seat_index}"
    return assignments


def generate_seed() -> int:
    """Generate a random nonnegative Game Seed base.

    Returns:
        Generated seed base in the existing nonnegative 31-bit range.
    """

    # Keep generated bases within the existing range before game-index addition.
    return secrets.randbelow(2**31 - 1)


def parse_player_override(raw_value: str) -> Any:
    """Parse a numbered --playerN replacement value.

    Args:
        raw_value: Numbered player flag value in the accepted shorthand syntax.

    Returns:
        Player shorthand or normalized player-kind mapping.
    """

    # Normalize only the documented player shorthand forms.
    value = raw_value.strip()
    if not value:
        raise _players_config_error("--playerN override value must not be empty.")
    if value in {"human", "random", "willflame"}:
        return value
    if value in {"human.local", "human.remote"}:
        return {"human": value.split(".", 1)[1]}
    if value.startswith("willflame."):
        convention = value.split(".", 1)[1]
        return {"willflame": convention}
    if "=" in value:
        key, path = value.split("=", 1)
        if key == "model.path":
            return {"model": {"path": path}}
        if key == "model":
            return {"model": path}
    raise _players_config_error(f"Unsupported --playerN override value {raw_value!r}.")


def _apply_player_overrides(
    mutable_config: dict[str, Any], player_overrides: Mapping[int, Any]
) -> None:
    """Apply numbered player replacements without skipping roster slots.

    Args:
        mutable_config: Play configuration before normalization.
        player_overrides: Replacement player definitions by zero-based roster index.
    """

    # Apply replacements in index order so newly appended slots are contiguous.
    if not player_overrides:
        return

    raw_players = mutable_config.get("players")
    if raw_players is None:
        raw_players = []
        mutable_config["players"] = raw_players
    if not isinstance(raw_players, list):
        raise _players_config_error("players must be a YAML list.")

    for index, raw_player in sorted(player_overrides.items()):
        if index < 0:
            raise _players_config_error("--playerN indexes are 1-based.")
        if index < len(raw_players):
            raw_players[index] = raw_player
        elif index == len(raw_players):
            raw_players.append(raw_player)
        else:
            next_player = len(raw_players) + 1
            raise _players_config_error(
                f"--player{index + 1} cannot skip missing slots; "
                f"define --player{next_player} first."
            )


def _resolve_game(
    mode: str,
    raw_game: Mapping[str, Any],
    *,
    anonymous: Any = None,
    generated_seed: int | None,
) -> dict[str, Any]:
    """Resolve seed, identity presentation, and chat settings.

    Args:
        mode: Configured single-game or pregame-table mode.
        raw_game: Unnormalized game settings.
        anonymous: Optional anonymity preference from configuration.
        generated_seed: Optional generated seed used when configuration omits one.

    Returns:
        Validated game settings with the resolved public game seed.
    """

    # Resolve the seed before checking the combined public game-seed range.
    seed = raw_game.get("seed")
    if seed is None:
        seed = generated_seed if generated_seed is not None else generate_seed()
    seed = _coerce_non_negative_int(seed, "game.seed")

    if mode == "pregame_table" and "game_index" in raw_game:
        raise ConfigError("pregame_table configs must not include game.game_index.")

    game_index = raw_game.get("game_index", 0)
    game_index = _coerce_non_negative_int(game_index, "game.game_index")

    identity_display, anonymous = _resolve_identity_display(
        raw_game,
        root_anonymous=anonymous,
    )

    chat_enabled = raw_game.get("chat_enabled", False)
    if not isinstance(chat_enabled, bool):
        raise ConfigError("game.chat_enabled must be a boolean.")

    game_seed = seed + game_index
    if game_seed > MAX_GAME_SEED:
        raise ConfigError(
            f"game.seed + game.game_index must be an unsigned 32-bit integer "
            f"no greater than {MAX_GAME_SEED}."
        )
    resolved_game = {
        "seed": seed,
        "game_index": game_index,
        "game_seed": game_seed,
        "identity_display": identity_display,
        "anonymous": anonymous,
        "chat_enabled": chat_enabled,
    }
    _attach_seat_display_names(identity_display, raw_game, resolved_game)
    return resolved_game


def _resolve_identity_display(
    raw_game: Mapping[str, Any], *, root_anonymous: Any = None
) -> tuple[str, bool]:
    """Validate and reconcile identity and anonymity preferences.

    Args:
        raw_game: Unnormalized game settings.
        root_anonymous: Optional anonymity preference from configuration.

    Returns:
        Identity presentation mode and its corresponding anonymity flag.
    """

    # Reject conflicting aliases before selecting the effective display mode.
    identity_display = raw_game.get("identity_display")
    game_anonymous = raw_game.get("anonymous")
    if root_anonymous is not None and not isinstance(root_anonymous, bool):
        raise ConfigError("anonymous must be a boolean.")
    if game_anonymous is not None and not isinstance(game_anonymous, bool):
        raise ConfigError("game.anonymous must be a boolean.")
    if (
        root_anonymous is not None
        and game_anonymous is not None
        and root_anonymous != game_anonymous
    ):
        raise ConfigError("anonymous conflicts with game.anonymous.")
    anonymous = root_anonymous if root_anonymous is not None else game_anonymous

    if identity_display is None:
        identity_display = "anonymous" if anonymous is True else "show_display_names"
    if identity_display not in IDENTITY_DISPLAY_MODES:
        raise ConfigError(
            "game.identity_display must be one of "
            f"{sorted(IDENTITY_DISPLAY_MODES)}, got {identity_display!r}."
        )

    display_is_anonymous = identity_display == "anonymous"
    if anonymous is not None and anonymous != display_is_anonymous:
        raise ConfigError("anonymous conflicts with game.identity_display.")
    return identity_display, display_is_anonymous


def _resolve_players(
    raw_players: Any, *, reveal_identities: bool = False
) -> list[dict[str, Any]]:
    """Resolve the ordered roster and requested display names.

    Args:
        raw_players: Unnormalized player list.
        reveal_identities: Whether resolved display names should be attached.

    Returns:
        Normalized players in configured roster order.
    """

    # Retain roster order while collecting generated names for disambiguation.
    if not isinstance(raw_players, list):
        raise _players_config_error("players must be a YAML list.")
    if not MIN_PLAYERS <= len(raw_players) <= MAX_PLAYERS:
        raise _players_config_error(
            f"players must contain {MIN_PLAYERS} through {MAX_PLAYERS} entries."
        )

    roster_players = []
    generated_bases: list[str] = []
    for roster_index, raw_player in enumerate(raw_players):
        player, explicit_display_name, display_base = _resolve_player_entry(
            raw_player,
            roster_index,
        )
        if reveal_identities:
            if explicit_display_name is None:
                player["_generated_display_base"] = display_base
                generated_bases.append(display_base)
            else:
                player["display_name"] = explicit_display_name
        roster_players.append(player)

    if reveal_identities:
        _attach_generated_display_names(roster_players, generated_bases)
    return roster_players


def _resolve_player_entry(
    raw_player: Any, roster_index: int
) -> tuple[dict[str, Any], str | None, str]:
    """Resolve one player kind and its display-name base.

    Args:
        raw_player: One unnormalized player definition.
        roster_index: Zero-based configured roster index.

    Returns:
        Resolved player, explicit display name, and generated name base.
    """

    # Attach stable roster identity before dispatching player-specific settings.
    kind, raw_settings, explicit_display_name = _extract_player_kind(
        raw_player,
        roster_index,
    )
    base_player = {
        "roster_index": roster_index,
        "roster_player_id": f"roster_player_{roster_index}",
    }
    if kind == "human":
        player = _resolve_human_player(base_player, raw_settings, roster_index)
    elif kind == "random":
        player = _resolve_random_player(base_player, raw_settings, roster_index)
    elif kind == "model":
        player = _resolve_model_player(base_player, raw_settings, roster_index)
    elif kind == "willflame":
        player = _resolve_willflame_player(base_player, raw_settings, roster_index)
    else:
        raise _players_config_error(
            f"players.{roster_index} kind must be one of {sorted(PLAYER_KINDS)}."
        )
    return player, explicit_display_name, _generated_display_base(player)


def _extract_player_kind(
    raw_player: Any, roster_index: int
) -> tuple[str, Any, str | None]:
    """Validate player syntax and extract its kind and settings.

    Args:
        raw_player: One unnormalized player definition.
        roster_index: Zero-based configured roster index.

    Returns:
        Player kind, cleaned settings, and optional explicit display name.
    """

    # Validate legacy forms before interpreting nested display-name aliases.
    if isinstance(raw_player, str):
        if raw_player == "builtin://random":
            raise _players_config_error(
                "Legacy builtin://random is not supported; use `random`."
            )
        if raw_player not in {"human", "random", "willflame"}:
            raise _players_config_error(
                f"players.{roster_index} string form must be human, random, or willflame."
            )
        return raw_player, None, None

    if not isinstance(raw_player, Mapping):
        raise _players_config_error(
            f"players.{roster_index} must be a string or single-key mapping."
        )
    if "type" in raw_player:
        raise _players_config_error(
            "Legacy player field `type` is not supported; use a player kind key."
        )
    if "model_path" in raw_player:
        raise _players_config_error(
            "Legacy player field `model_path` is not supported; use `model.path`."
        )

    display_name_candidates = _display_name_candidates(
        raw_player,
        field_name=f"players.{roster_index}",
        keys=PLAYER_TOP_LEVEL_DISPLAY_NAME_KEYS,
    )
    player_items = [
        (key, value)
        for key, value in raw_player.items()
        if key not in PLAYER_TOP_LEVEL_DISPLAY_NAME_KEYS
    ]
    if len(player_items) != 1:
        raise _players_config_error(
            f"players.{roster_index} must contain exactly one player kind key."
        )
    kind, settings = player_items[0]
    if kind == "builtin://random":
        raise _players_config_error(
            "Legacy builtin://random is not supported; use `random`."
        )
    if kind not in PLAYER_KINDS:
        raise _players_config_error(
            f"players.{roster_index} kind must be one of {sorted(PLAYER_KINDS)}."
        )
    return _resolve_player_display_name(settings, kind, roster_index, display_name_candidates)


def _resolve_human_player(
    base_player: dict[str, Any], raw_settings: Any, roster_index: int
) -> dict[str, Any]:
    """Resolve a human location and optional required seat.

    Args:
        base_player: Shared roster identity fields for the player.
        raw_settings: Settings for the selected player kind.
        roster_index: Zero-based configured roster index.

    Returns:
        Human roster metadata with location and any required physical seat.
    """

    # Location defaults remain identical for omitted and mapping settings.
    if raw_settings is None:
        location = "local"
    elif isinstance(raw_settings, str):
        location = raw_settings
    elif isinstance(raw_settings, Mapping):
        _reject_unknown_player_settings(
            raw_settings,
            allowed={
                "location",
                "required_seat",
            },
            field_name=f"players.{roster_index}.human",
        )
        location = raw_settings.get("location", "local")
    else:
        raise _players_config_error(
            f"players.{roster_index}.human must be local or remote."
        )
    if location not in HUMAN_LOCATIONS:
        raise _players_config_error(
            f"players.{roster_index}.human must be local or remote."
        )
    player = {
        **base_player,
        "type": "human",
        "location": location,
        "runtime": {"kind": "human", "location": location},
    }
    if isinstance(raw_settings, Mapping) and "required_seat" in raw_settings:
        player["required_seat"] = _coerce_non_negative_int(
            raw_settings["required_seat"],
            f"players.{roster_index}.human.required_seat",
        )
    return player


def _resolve_random_player(
    base_player: dict[str, Any], raw_settings: Any, roster_index: int
) -> dict[str, Any]:
    """Resolve the random bot without accepting runtime settings.

    Args:
        base_player: Shared roster identity fields for the player.
        raw_settings: Settings for the selected player kind.
        roster_index: Zero-based configured roster index.

    Returns:
        Roster metadata selecting the built-in random bot runtime.
    """

    # Random bots accept no runtime options beyond an empty configuration.
    if raw_settings not in (None, "") and raw_settings != {}:
        raise _players_config_error(
            f"players.{roster_index}.random does not accept settings."
        )
    return {
        **base_player,
        "type": "bot",
        "runtime": {"kind": "random"},
    }


def _resolve_model_player(
    base_player: dict[str, Any], raw_settings: Any, roster_index: int
) -> dict[str, Any]:
    """Resolve the configured model path for a trained bot.

    Args:
        base_player: Shared roster identity fields for the player.
        raw_settings: Settings for the selected player kind.
        roster_index: Zero-based configured roster index.

    Returns:
        Roster metadata selecting the configured trained-model runtime.
    """

    # Validate the model path without loading or executing its checkpoint.
    if isinstance(raw_settings, str):
        path = raw_settings
    elif isinstance(raw_settings, Mapping):
        if "model_path" in raw_settings:
            raise _players_config_error(
                "Legacy player field `model_path` is not supported; use `model.path`."
            )
        _reject_unknown_player_settings(
            raw_settings,
            allowed={"path"},
            field_name=f"players.{roster_index}.model",
        )
        path = raw_settings.get("path")
    else:
        path = None
    if not isinstance(path, str) or not path:
        raise _players_config_error(
            f"players.{roster_index}.model.path is required for model players."
        )
    if path == "builtin://random":
        raise _players_config_error(
            "Legacy builtin://random is not supported; use `random`."
        )
    return {
        **base_player,
        "type": "bot",
        "runtime": {"kind": "model", "path": path},
    }


def _resolve_willflame_player(
    base_player: dict[str, Any], raw_settings: Any, roster_index: int
) -> dict[str, Any]:
    """Attach resolved Willflame settings to roster metadata.

    Args:
        base_player: Shared roster identity fields for the player.
        raw_settings: Settings for the selected player kind.
        roster_index: Zero-based configured roster index.

    Returns:
        Roster metadata containing the validated Willflame runtime settings.
    """

    # Reuse convention validation before adding the common bot identity.
    settings = _resolve_willflame_settings(raw_settings, roster_index)
    return {
        **base_player,
        "type": "bot",
        "runtime": {"kind": "willflame", **settings},
    }


def _resolve_willflame_settings(raw_settings: Any, roster_index: int) -> dict[str, Any]:
    """Validate Willflame convention and supported H-Group level.

    Args:
        raw_settings: Settings for the selected player kind.
        roster_index: Zero-based configured roster index.

    Returns:
        Validated convention and optional H-Group level.
    """

    # Remember explicit levels so non-H-Group conventions can reject them.
    level_was_configured = False
    if raw_settings is None:
        convention = "h-group"
        level: Any = 1
    elif isinstance(raw_settings, str):
        convention = raw_settings
        level = 1 if convention == "h-group" else None
    elif isinstance(raw_settings, Mapping):
        allowed = {"convention", "level"}
        unknown = set(raw_settings) - allowed
        if unknown:
            raise _players_config_error(
                f"players.{roster_index}.willflame has unsupported settings: {sorted(unknown)}."
            )
        convention = raw_settings.get("convention", "h-group")
        level_was_configured = "level" in raw_settings
        level = raw_settings.get("level", 1 if convention == "h-group" else None)
    else:
        raise _players_config_error(
            f"players.{roster_index}.willflame must be a convention name or mapping."
        )

    if convention not in WILLFLAME_CONVENTIONS:
        raise _players_config_error(
            "willflame.convention must be h-group, ref-sieve, or playful-sieve."
        )
    if convention != "h-group":
        if level_was_configured and level is not None:
            raise _players_config_error(
                "willflame.level is only supported for convention h-group."
            )
        return {"convention": convention}

    normalized_level = _coerce_non_negative_int(level, "willflame.level")
    if normalized_level not in WILLFLAME_H_GROUP_LEVELS:
        raise _players_config_error(
            "willflame.level must be one of 1 through 11 or 13 for h-group."
        )
    return {"convention": "h-group", "level": normalized_level}


def _extract_nested_display_name_settings(
    raw_settings: Any, *, kind: str, roster_index: int
) -> tuple[Any, list[tuple[str, Any]]]:
    """Separate nested display names from runtime settings.

    Args:
        raw_settings: Settings for the selected player kind.
        kind: Configured player runtime kind.
        roster_index: Zero-based configured roster index.

    Returns:
        Settings without name aliases and the extracted name candidates.
    """

    # Remove name aliases only from a copied settings mapping.
    if not isinstance(raw_settings, Mapping):
        return raw_settings, []

    field_name = f"players.{roster_index}.{kind}"
    candidates = _display_name_candidates(raw_settings, field_name=field_name)
    cleaned_settings = {
        key: value
        for key, value in raw_settings.items()
        if key not in PLAYER_DISPLAY_NAME_KEYS
    }
    return cleaned_settings, candidates


def _display_name_candidates(
    raw_settings: Mapping[str, Any],
    *,
    field_name: str,
    keys: tuple[str, ...] = PLAYER_DISPLAY_NAME_KEYS,
) -> list[tuple[str, Any]]:
    """Collect configured display-name aliases in order.

    Args:
        raw_settings: Settings for the selected player kind.
        field_name: Configuration field used in validation diagnostics.
        keys: Allowed display-name field aliases in preference order.

    Returns:
        Configured name fields and values in the requested alias order.
    """

    # Alias order is retained for stable duplicate-name diagnostics.
    return [
        (f"{field_name}.{key}", raw_settings[key])
        for key in keys
        if key in raw_settings and raw_settings[key] is not None
    ]


def _resolve_explicit_display_name(
    candidates: list[tuple[str, Any]], *, roster_index: int
) -> str | None:
    """Validate that one explicit display name was supplied.

    Args:
        candidates: Candidate explicit display-name fields and values.
        roster_index: Zero-based configured roster index.

    Returns:
        Validated display name, or None when no name was configured.
    """

    # Report duplicate aliases before validating the selected name value.
    if not candidates:
        return None
    if len(candidates) > 1:
        fields = ", ".join(field_name for field_name, _value in candidates)
        raise _players_config_error(
            f"players.{roster_index} must set only one player name field; "
            f"found {fields}."
        )
    field_name, display_name = candidates[0]
    if not isinstance(display_name, str) or not display_name:
        raise _players_config_error(f"{field_name} must be a non-empty string.")
    return display_name


def _attach_generated_display_names(
    roster_players: list[dict[str, Any]], generated_bases: list[str]
) -> None:
    """Disambiguate repeated generated names with ordered suffixes.

    Args:
        roster_players: Resolved players in configured roster order.
        generated_bases: Generated display-name bases needing disambiguation.
    """

    # Only repeated generated bases receive ordinal suffixes.
    counts = Counter(generated_bases)
    ordinals: defaultdict[str, int] = defaultdict(int)
    for player in roster_players:
        base = player.pop("_generated_display_base", None)
        if base is None:
            continue
        if counts[base] > 1:
            ordinals[base] += 1
            player["display_name"] = f"{base} {ordinals[base]}"
        else:
            player["display_name"] = base


def _generated_display_base(player: Mapping[str, Any]) -> str:
    """Choose the display-name base for a configured runtime.

    Args:
        player: Resolved player metadata.

    Returns:
        Human-readable base name for the configured runtime.
    """

    # Use runtime metadata rather than physical seat position for naming.
    runtime = player["runtime"]
    kind = runtime["kind"]
    if kind == "human":
        location = runtime["location"]
        return "Local Human" if location == "local" else "Remote Human"
    if kind == "random":
        return "Random"
    if kind == "model":
        return _default_model_display_name(runtime["path"])
    if kind == "willflame":
        convention = runtime["convention"]
        if convention == "h-group":
            return f"Willflame H-Group Level-{runtime['level']}"
        return f"Willflame {_display_convention_name(convention)}"
    return "Player"


def _display_convention_name(convention: str) -> str:
    """Return the presentation name for a Willflame convention.

    Args:
        convention: Willflame convention identifier.

    Returns:
        Presentation spelling of the selected convention.
    """

    # Keep user-facing convention spelling separate from configuration IDs.
    return {
        "h-group": "H-Group",
        "ref-sieve": "Ref-Sieve",
        "playful-sieve": "Playful-Sieve",
    }[convention]


def _default_model_display_name(model_path: str) -> str:
    """Resolve model naming metadata before filename fallback.

    Args:
        model_path: Configured checkpoint file or model directory.

    Returns:
        Preferred metadata name or the existing checkpoint/path fallback.
    """

    # Metadata takes precedence over checkpoint and directory-name fallbacks.
    path = Path(model_path).expanduser()
    checkpoint = _display_checkpoint_path(path)
    config = _load_model_display_config(path, checkpoint)
    metadata_name = _metadata_display_name(config)
    if metadata_name is not None:
        return metadata_name

    checkpoint_name = _display_name_from_checkpoint(checkpoint, config)
    if checkpoint_name is not None:
        return checkpoint_name
    return path.name or "Bot"


def _players_config_error(message: str) -> ConfigError:
    """Build a player diagnostic including accepted configuration forms.

    Args:
        message: Validation diagnostic before player syntax help is appended.

    Returns:
        Configuration error carrying the original diagnostic and syntax help.
    """

    # Append the same accepted syntax to every player configuration diagnostic.
    return ConfigError(f"{message}\n\n{PLAYERS_CONFIG_HELP}")


def _reject_unknown_player_settings(
    raw_settings: Mapping[str, Any],
    *,
    allowed: set[str],
    field_name: str,
) -> None:
    """Reject unsupported settings for the selected player kind.

    Args:
        raw_settings: Settings for the selected player kind.
        allowed: Supported player setting names.
        field_name: Configuration field used in validation diagnostics.
    """

    # Sort unsupported keys so diagnostics remain deterministic.
    unknown = set(raw_settings) - allowed
    if unknown:
        raise _players_config_error(
            f"{field_name} has unsupported settings: {sorted(unknown)}."
        )


def _display_checkpoint_path(path: Path) -> Path | None:
    """Find the preferred checkpoint used for display metadata.

    Args:
        path: Model file or directory searched for naming metadata.

    Returns:
        Preferred checkpoint, or None when no checkpoint is available.
    """

    # Prefer seed-zero naming metadata while preserving sorted fallback order.
    if path.is_file():
        return path if path.suffix == ".safetensors" else None
    if not path.is_dir():
        return None

    checkpoints = sorted(path.glob("*.safetensors"))
    if not checkpoints:
        return None
    for checkpoint in checkpoints:
        if checkpoint.stem.endswith("_seed_0") or checkpoint.stem == "seed_0":
            return checkpoint
    return checkpoints[0]


def _load_model_display_config(
    path: Path, checkpoint: Path | None
) -> Mapping[str, Any] | None:
    """Load the first available model naming configuration.

    Args:
        path: Model file or directory containing candidate configurations.
        checkpoint: Preferred checkpoint, or None when none is available.

    Returns:
        First model configuration mapping found, or None.
    """

    # Checkpoint-specific metadata precedes pipeline and generic configuration.
    base_dir = path if path.is_dir() else path.parent
    candidates = [
        checkpoint.with_suffix(".yaml") if checkpoint is not None else None,
        base_dir / "pipeline_config.yaml",
        base_dir / "config.yaml",
    ]
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        with candidate.open("r", encoding="utf-8") as stream:
            loaded = yaml.safe_load(stream) or {}
        if isinstance(loaded, Mapping):
            return loaded
    return None


def _metadata_display_name(config: Mapping[str, Any] | None) -> str | None:
    """Find the first nonempty configured model display name.

    Args:
        config: Loaded model configuration, or None when unavailable.

    Returns:
        First nonempty metadata display name, or None.
    """

    # Preserve historical naming aliases and their precedence.
    if config is None:
        return None
    for key in (
        "display_name",
        "wandb_run_name",
        "WANDB_RUN_NAME",
        "run_name",
        "RUN_NAME",
        "wandb_name",
        "WANDB_NAME",
    ):
        value = config.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _display_name_from_checkpoint(
    checkpoint: Path | None, config: Mapping[str, Any] | None
) -> str | None:
    """Derive a checkpoint display name and optional suffix.

    Args:
        checkpoint: Preferred checkpoint, or None when unavailable.
        config: Optional model configuration providing the SUFFIX value.

    Returns:
        Checkpoint name with its configured suffix, or None.
    """

    # Strip only the trailing seed suffix before applying configured naming.
    if checkpoint is None:
        return None
    name = re.sub(r"_seed_\d+$", "", checkpoint.stem)
    suffix = "" if config is None else config.get("SUFFIX", "")
    if isinstance(suffix, str):
        name += suffix
    return name


def _coerce_non_negative_int(value: Any, field_name: str) -> int:
    """Validate an integer or decimal string without accepting booleans.

    Args:
        value: Integer or decimal string to validate.
        field_name: Configuration field used in validation diagnostics.

    Returns:
        Validated nonnegative integer.
    """

    # Reject booleans explicitly because Python otherwise treats them as integers.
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
    """Traverse one mapping or list component for an override.

    Args:
        current: Current mapping or list while traversing an override.
        part: Current dot-path component.

    Returns:
        Nested mapping or list value selected by the path component.
    """

    # Create missing mapping branches while retaining list-index diagnostics.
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
    """Assign the terminal component of a dot-path override.

    Args:
        current: Current mapping or list while traversing an override.
        part: Current dot-path component.
        value: Replacement value to assign in the current container.
    """

    # Keep list and mapping assignment errors tied to the requested component.
    if isinstance(current, list):
        try:
            current[int(part)] = value
        except (ValueError, IndexError) as exc:
            raise ConfigError(f"Cannot set list override component {part!r}.") from exc
    elif isinstance(current, dict):
        current[part] = value
    else:
        raise ConfigError(f"Cannot set override component {part!r}.")


def _validate_roster_seats(roster_players, game):
    """Validate constrained physical seats and their display names.

    Args:
        roster_players: Resolved players in configured roster order.
        game: Resolved game settings.
    """

    # Validate the whole roster before assigning constrained physical seats.
    required_seats = [
        int(player["required_seat"])
        for player in roster_players
        if "required_seat" in player
    ]
    if any(seat >= len(roster_players) for seat in required_seats):
        raise ConfigError(
            "human.required_seat must identify a configured physical seat."
        )
    if len(set(required_seats)) != len(required_seats):
        raise ConfigError("human.required_seat values must be unique.")
    if game["identity_display"] == "seat_names":
        seat_display_names = game["seat_display_names"]
        if len(seat_display_names) != len(roster_players):
            raise ConfigError(
                "game.seat_display_names must contain exactly one name per "
                "physical seat."
            )


def _resolve_optional_layout(mutable_config, mode, roster_players, resolved):
    """Attach an optional validated layout after resolving unified mode.

    Args:
        mutable_config: Play configuration before normalization.
        mode: Configured single-game or pregame-table mode.
        roster_players: Resolved players in configured roster order.
        resolved: Normalized play configuration.

    Returns:
        Resolved configuration with an optional validated layout.
    """

    # Unified-mode validation precedes optional layout parsing and attachment.
    unified = mutable_config.get("unified", False)
    if not isinstance(unified, bool):
        raise ConfigError("unified must be a boolean.")
    if unified:
        resolved["unified"] = True
    raw_layout = mutable_config.get("seeded_initial_layout")
    if raw_layout is not None:
        if mode != "single_game":
            raise ConfigError(
                "seeded_initial_layout is only supported for single_game configs."
            )
        try:
            layout = validate_seeded_initial_layout(
                seeded_initial_layout_from_mapping(raw_layout),
                num_players=len(roster_players),
            )
        except ValueError as exc:
            raise ConfigError(f"seeded_initial_layout is invalid: {exc}") from exc
        resolved = attach_layout(resolved, layout)
    return resolved


def _attach_seat_display_names(identity_display, raw_game, resolved_game):
    """Validate and retain explicitly configured physical seat names.

    Args:
        identity_display: Resolved identity presentation mode.
        raw_game: Unnormalized game settings.
        resolved_game: Resolved game settings.
    """

    # Seat names are meaningful only in the explicit seat-name display mode.
    if identity_display != "seat_names" and "seat_display_names" in raw_game:
        raise ConfigError(
            "game.seat_display_names requires identity_display: seat_names."
        )
    if identity_display == "seat_names":
        raw_seat_display_names = raw_game.get("seat_display_names")
        if not isinstance(raw_seat_display_names, list) or any(
            not isinstance(name, str) or not name.strip()
            for name in raw_seat_display_names
        ):
            raise ConfigError(
                "game.seat_display_names must be a list of non-empty strings."
            )
        resolved_game["seat_display_names"] = list(raw_seat_display_names)


def _resolve_player_display_name(settings, kind, roster_index, display_name_candidates):
    """Resolve the single explicit display name for one player.

    Args:
        settings: Settings for the selected player kind.
        kind: Configured player runtime kind.
        roster_index: Zero-based configured roster index.
        display_name_candidates: Candidate explicit display-name fields and values.

    Returns:
        Player kind, cleaned settings, and explicit display name.
    """

    # Combine top-level and nested aliases before rejecting duplicate names.
    settings, nested_display_name_candidates = _extract_nested_display_name_settings(
        settings,
        kind=str(kind),
        roster_index=roster_index,
    )
    explicit_display_name = _resolve_explicit_display_name(
        [*display_name_candidates, *nested_display_name_candidates],
        roster_index=roster_index,
    )
    return str(kind), settings, explicit_display_name
