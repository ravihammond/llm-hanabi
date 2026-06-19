from __future__ import annotations

from dataclasses import dataclass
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
