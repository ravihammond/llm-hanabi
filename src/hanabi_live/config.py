from __future__ import annotations

import copy
import re
import secrets
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from llm_hanabi.game_seed_contract import MAX_GAME_SEED

from hanabi_live.hsm_capability import HSM_DEBUG_CAPABILITIES
from hanabi_live.layout import (
    SeededInitialLayout,
    seeded_initial_layout_from_mapping,
    validate_seeded_initial_layout,
)
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config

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
      hsm_debug: own_perspective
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
    player_overrides: Mapping[int, Any] | None = None,
    generated_seed: int | None = None,
) -> dict[str, Any]:
    """Validate and resolve a play config after CLI overrides."""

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
    resolved = {
        "mode": mode,
        "game": game,
        "roster_players": roster_players,
    }
    unified = mutable_config.get("unified", False)
    if not isinstance(unified, bool):
        raise ConfigError("unified must be a boolean.")
    if unified:
        resolved["unified"] = True
    hsm_debug_spectator = mutable_config.get("hsm_debug_spectator", False)
    if not isinstance(hsm_debug_spectator, bool):
        raise ConfigError("hsm_debug_spectator must be a boolean.")
    spectator_physical_truth = mutable_config.get(
        "hsm_debug_spectator_physical_truth",
        False,
    )
    if not isinstance(spectator_physical_truth, bool):
        raise ConfigError("hsm_debug_spectator_physical_truth must be a boolean.")
    if spectator_physical_truth and not hsm_debug_spectator:
        raise ConfigError(
            "hsm_debug_spectator_physical_truth requires hsm_debug_spectator."
        )
    if hsm_debug_spectator:
        resolved["hsm_debug_spectator"] = {
            "identity": "hsm_debug_spectator",
            "capability": "switchable",
            **({"physical_truth_grant": True} if spectator_physical_truth else {}),
        }
    raw_hsm_diagnostics = mutable_config.get("hsm_diagnostics")
    if raw_hsm_diagnostics is not None:
        if not isinstance(raw_hsm_diagnostics, Mapping):
            raise ConfigError("hsm_diagnostics must be a mapping.")
        unknown = set(raw_hsm_diagnostics) - {"retain", "retention_dir"}
        if unknown:
            raise ConfigError(
                f"hsm_diagnostics has unsupported settings: {sorted(unknown)}."
            )
        retain = raw_hsm_diagnostics.get("retain", False)
        if not isinstance(retain, bool):
            raise ConfigError("hsm_diagnostics.retain must be a boolean.")
        retention_dir = raw_hsm_diagnostics.get("retention_dir")
        if retain and (not isinstance(retention_dir, str) or not retention_dir):
            raise ConfigError(
                "hsm_diagnostics.retention_dir is required when retain is true."
            )
        if not retain and retention_dir is not None:
            raise ConfigError(
                "hsm_diagnostics.retention_dir requires retain to be true."
            )
        resolved["hsm_diagnostics"] = {
            "retain": retain,
            **({"retention_dir": retention_dir} if retain else {}),
        }
    hsm_viewer_enabled = hsm_debug_spectator or any(
        player.get("hsm_debug_capability") is not None for player in roster_players
    )
    hsm_enabled = hsm_viewer_enabled or raw_hsm_diagnostics is not None
    if hsm_enabled and len(roster_players) > 5:
        raise ConfigError("HSM diagnostics support two to five players.")
    if hsm_viewer_enabled and mode != "single_game":
        raise ConfigError("HSM Debug is only supported in single_game mode.")
    if hsm_viewer_enabled:
        raw_hsm = mutable_config.get("hsm", {})
        if not isinstance(raw_hsm, Mapping):
            raise ConfigError("hsm must be a mapping.")
        try:
            semantic_profile = semantic_profile_from_config(raw_hsm)
        except ValueError as exc:
            raise ConfigError(f"hsm configuration is invalid: {exc}") from exc
        resolved["hsm_semantic_profile_id"] = int(semantic_profile.profile_id)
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


def attach_layout(
    resolved_config: Mapping[str, Any], layout: SeededInitialLayout
) -> dict[str, Any]:
    """Attach a Seeded Initial Layout artifact payload to a resolved config."""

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
    """Resolve configured controllers onto seats after layout resolution."""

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
    """Generate a random positive Game Seed base."""

    return secrets.randbelow(2**31 - 1)


def parse_player_override(raw_value: str) -> Any:
    """Parse a numbered --playerN replacement value."""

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
    return resolved_game


def _resolve_identity_display(
    raw_game: Mapping[str, Any], *, root_anonymous: Any = None
) -> tuple[str, bool]:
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


def _resolve_human_player(
    base_player: dict[str, Any], raw_settings: Any, roster_index: int
) -> dict[str, Any]:
    if raw_settings is None:
        location = "local"
    elif isinstance(raw_settings, str):
        location = raw_settings
    elif isinstance(raw_settings, Mapping):
        _reject_unknown_player_settings(
            raw_settings,
            allowed={
                "location",
                "hsm_debug",
                "hsm_physical_truth",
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
    capability = (
        raw_settings.get("hsm_debug", "none")
        if isinstance(raw_settings, Mapping)
        else "none"
    )
    physical_truth = (
        raw_settings.get("hsm_physical_truth", False)
        if isinstance(raw_settings, Mapping)
        else False
    )
    if not isinstance(physical_truth, bool):
        raise _players_config_error(
            f"players.{roster_index}.human.hsm_physical_truth must be a boolean."
        )
    if capability not in HSM_DEBUG_CAPABILITIES:
        raise _players_config_error(
            f"players.{roster_index}.human.hsm_debug must be none, "
            "own_perspective, or switchable."
        )
    if physical_truth and capability == "none":
        raise _players_config_error(
            f"players.{roster_index}.human.hsm_physical_truth requires hsm_debug."
        )
    player = {
        **base_player,
        "type": "human",
        "location": location,
        "runtime": {"kind": "human", "location": location},
    }
    if capability != "none":
        player["hsm_debug_capability"] = capability
    if physical_truth:
        player["hsm_physical_truth_grant"] = True
    if isinstance(raw_settings, Mapping) and "required_seat" in raw_settings:
        player["required_seat"] = _coerce_non_negative_int(
            raw_settings["required_seat"],
            f"players.{roster_index}.human.required_seat",
        )
    return player


def _resolve_random_player(
    base_player: dict[str, Any], raw_settings: Any, roster_index: int
) -> dict[str, Any]:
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
    settings = _resolve_willflame_settings(raw_settings, roster_index)
    return {
        **base_player,
        "type": "bot",
        "runtime": {"kind": "willflame", **settings},
    }


def _resolve_willflame_settings(raw_settings: Any, roster_index: int) -> dict[str, Any]:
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
    return [
        (f"{field_name}.{key}", raw_settings[key])
        for key in keys
        if key in raw_settings and raw_settings[key] is not None
    ]


def _resolve_explicit_display_name(
    candidates: list[tuple[str, Any]], *, roster_index: int
) -> str | None:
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
    return {
        "h-group": "H-Group",
        "ref-sieve": "Ref-Sieve",
        "playful-sieve": "Playful-Sieve",
    }[convention]


def _default_model_display_name(model_path: str) -> str:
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
    return ConfigError(f"{message}\n\n{PLAYERS_CONFIG_HELP}")


def _reject_unknown_player_settings(
    raw_settings: Mapping[str, Any],
    *,
    allowed: set[str],
    field_name: str,
) -> None:
    unknown = set(raw_settings) - allowed
    if unknown:
        raise _players_config_error(
            f"{field_name} has unsupported settings: {sorted(unknown)}."
        )


def _display_checkpoint_path(path: Path) -> Path | None:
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
    if checkpoint is None:
        return None
    name = re.sub(r"_seed_\d+$", "", checkpoint.stem)
    suffix = "" if config is None else config.get("SUFFIX", "")
    if isinstance(suffix, str):
        name += suffix
    return name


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
