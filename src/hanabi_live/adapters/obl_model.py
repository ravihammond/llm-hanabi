from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


class OblModelAdapterError(RuntimeError):
    """Raised when a Bot Model Path cannot be used by the OBL adapter."""


@dataclass
class OblModelPathAdapter:
    """Narrow live-play adapter around an OBL checkpoint directory."""

    model_path: Path
    checkpoint_path: Path
    config_path: Path | None
    inference: Any
    hidden_state: Any | None = None
    start_games: int = 0

    @classmethod
    def load(cls, model_path: str) -> "OblModelPathAdapter":
        """Resolve a Bot Model Path into checkpoint metadata."""

        path = Path(model_path).expanduser()
        if not path.exists():
            raise OblModelAdapterError(f"Bot Model Path does not exist: {path}")
        checkpoint_path = _resolve_checkpoint_path(path)
        config_path = _resolve_config_path(path, checkpoint_path)
        checkpoint_dir = path if path.is_dir() else path.parent
        try:
            from obl.obl_train.eval_inference import load_eval_inference_policy

            inference = load_eval_inference_policy(
                checkpoint_dir,
                config_path=config_path,
                checkpoint_path=checkpoint_path,
            )
        except Exception as exc:
            raise OblModelAdapterError(str(exc)) from exc
        return cls(
            model_path=path,
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            inference=inference,
        )

    def start_game(self, payload: dict[str, Any]) -> None:
        """Reset per-game model state for a new Seed-Resolved Game."""

        self.start_games += 1
        required_fields = {
            "game_seed",
            "game_index",
            "deck_order",
            "seat_order",
            "roster_player_to_seat_id",
            "roster_player_id",
            "current_seat_id",
        }
        missing = sorted(required_fields.difference(payload))
        if missing:
            raise OblModelAdapterError(
                f"start_game missing required fields: {', '.join(missing)}"
            )
        self.hidden_state = self.inference.initial_hidden_state(batch_size=1)

    def observe_public_event(self, event: dict[str, Any]) -> None:
        """Receive one Canonical Public Event from the live bridge."""

        if not isinstance(event.get("type"), str):
            raise OblModelAdapterError("Canonical Public Event must include type.")

    def choose_action(self, request: dict[str, Any]) -> str:
        """Choose a canonical action for a legal action request."""

        legal_actions = request.get("legal_actions")
        if not isinstance(legal_actions, list) or not legal_actions:
            raise OblModelAdapterError("action_request legal_actions must be non-empty.")
        if self.hidden_state is None:
            raise OblModelAdapterError("start_game must run before action_request.")
        if "observation" not in request or "legal_action_mask" not in request:
            raise OblModelAdapterError(
                "action_request requires observation and legal_action_mask for "
                "trained-model inference."
            )

        result = self.inference.greedy_action(
            observation=request["observation"],
            legal_actions=request["legal_action_mask"],
            hidden_state=self.hidden_state,
        )
        self.hidden_state = result.hidden_state
        canonical_action = self.inference.canonical_action_label(result.action_index)
        if canonical_action in legal_actions:
            return canonical_action
        live_action = _live_action_for_canonical_label(canonical_action, legal_actions)
        if live_action is not None:
            return live_action
        if result.action_label in legal_actions:
            return result.action_label
        if str(result.action_index) in legal_actions:
            return str(result.action_index)
        raise OblModelAdapterError(
            f"greedy eval action {result.action_label!r} is not in legal_actions."
        )

    def end_game(self, payload: dict[str, Any]) -> None:
        """Receive terminal game metadata for logging/cleanup."""

        if "final_score" not in payload or "terminal_reason" not in payload:
            raise OblModelAdapterError(
                "end_game requires final_score and terminal_reason."
            )


def load_model_adapter(model_path: str) -> OblModelPathAdapter:
    """Load the repository OBL adapter for a Bot Model Path."""

    return OblModelPathAdapter.load(model_path)


def _resolve_checkpoint_path(path: Path) -> Path:
    if path.is_file():
        if path.suffix != ".safetensors":
            raise OblModelAdapterError(
                f"Bot Model Path file must be a .safetensors checkpoint: {path}"
            )
        return path

    checkpoints = sorted(path.glob("*.safetensors"))
    if not checkpoints:
        raise OblModelAdapterError(
            f"Bot Model Path directory contains no .safetensors checkpoints: {path}"
        )
    seed_zero_checkpoint = _seed_zero_checkpoint(checkpoints)
    if seed_zero_checkpoint is not None:
        return seed_zero_checkpoint
    return checkpoints[0]


def _resolve_config_path(path: Path, checkpoint_path: Path) -> Path | None:
    candidates = [
        checkpoint_path.with_suffix(".yaml"),
        path / "pipeline_config.yaml",
        path / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _live_action_for_canonical_label(
    canonical_action: str, legal_actions: list[str]
) -> str | None:
    if canonical_action == "noop":
        return None

    parsed_actions = []
    for action in legal_actions:
        try:
            parsed = json.loads(action)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            parsed_actions.append((action, parsed))

    if canonical_action.startswith("play_slot_"):
        return _nth_action_of_type(
            parsed_actions, action_type=0, slot=_slot_index(canonical_action)
        )
    if canonical_action.startswith("discard_slot_"):
        return _nth_action_of_type(
            parsed_actions, action_type=1, slot=_slot_index(canonical_action)
        )
    if canonical_action.startswith("clue_color_"):
        return _matching_clue_action(
            parsed_actions, action_type=2, value=_slot_index(canonical_action)
        )
    if canonical_action.startswith("clue_rank_"):
        return _matching_clue_action(
            parsed_actions, action_type=3, value=_slot_index(canonical_action)
        )
    return None


def _slot_index(label: str) -> int:
    return int(label.rsplit("_", 1)[1])


def _nth_action_of_type(
    parsed_actions: list[tuple[str, dict[str, Any]]],
    *,
    action_type: int,
    slot: int,
) -> str | None:
    matching_actions = [
        raw for raw, parsed in parsed_actions if parsed.get("type") == action_type
    ]
    if 0 <= slot < len(matching_actions):
        return matching_actions[slot]
    return None


def _matching_clue_action(
    parsed_actions: list[tuple[str, dict[str, Any]]],
    *,
    action_type: int,
    value: int,
) -> str | None:
    for raw, parsed in parsed_actions:
        if parsed.get("type") == action_type and parsed.get("value") == value:
            return raw
    return None


def _seed_zero_checkpoint(checkpoints: list[Path]) -> Path | None:
    for checkpoint in checkpoints:
        stem = checkpoint.stem.lower()
        if stem in {"seed_0", "seed0"}:
            return checkpoint
        if stem.endswith("_seed_0") or stem.endswith("_seed0"):
            return checkpoint
    return None
