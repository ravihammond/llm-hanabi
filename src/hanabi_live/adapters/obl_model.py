"""Translate repository checkpoint inference into live bot actions."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from hanabi_live.layout import hanabi_live_suit_from_jaxmarl_color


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
    _pending_policy_result: Any | None = field(default=None, init=False, repr=False)
    _pending_policy_signature: str | None = field(default=None, init=False, repr=False)

    @classmethod
    def load(cls, model_path: str) -> "OblModelPathAdapter":
        """Resolve a Bot Model Path into checkpoint metadata.

        Args:
            model_path: Configured bot model file or directory.

        Returns:
            Initialized adapter with resolved checkpoint, configuration, and policy.
        """

        # Resolve model artifacts before loading the shared evaluation policy.
        path = Path(model_path).expanduser()
        if not path.exists():
            raise OblModelAdapterError(f"Bot Model Path does not exist: {path}")
        checkpoint_path = _resolve_checkpoint_path(path)
        config_path = _resolve_config_path(path, checkpoint_path)
        checkpoint_dir = path if path.is_dir() else path.parent
        try:
            from rl.evaluation.eval_inference import load_eval_inference_policy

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
        """Reset per-game model state for a new Seed-Resolved Game.

        Args:
            payload: Game configuration and authoritative layout payload.
        """

        # Require the seeded-layout contract before resetting recurrent policy state.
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
        self._pending_policy_result = None
        self._pending_policy_signature = None

    def observe_public_event(self, event: dict[str, Any]) -> None:
        """Receive one Canonical Public Event from the live bridge.

        Args:
            event: Canonical public event received from the bridge.
        """

        # The adapter validates public event shape without advancing the policy.
        if not isinstance(event.get("type"), str):
            raise OblModelAdapterError("Canonical Public Event must include type.")

    def observe_policy_state(self, request: dict[str, Any]) -> None:
        """Advance model state for one policy observation without acting.

        Args:
            request: Bot request containing legal actions or policy observations.
        """

        # Cache the inference result so the next matching action request can reuse it.
        if self.hidden_state is None:
            raise OblModelAdapterError("start_game must run before policy_observation.")
        observation, legal_action_mask = _policy_inputs_from_request(
            request,
            context="policy_observation",
        )
        result = self.inference.greedy_action(
            observation=observation,
            legal_actions=legal_action_mask,
            hidden_state=self.hidden_state,
        )
        self.hidden_state = result.hidden_state
        self._pending_policy_result = result
        self._pending_policy_signature = _policy_signature(
            observation,
            legal_action_mask,
        )

    def choose_action(self, request: dict[str, Any]) -> str:
        """Choose a canonical action for a legal action request.

        Args:
            request: Bot request containing legal actions or policy observations.

        Returns:
            Legal live action matching the greedy policy result.
        """

        # Validate bridge lifecycle and legal actions before consulting the policy result.
        legal_actions = request.get("legal_actions")
        if not isinstance(legal_actions, list) or not legal_actions:
            raise OblModelAdapterError("action_request legal_actions must be non-empty.")
        if self.hidden_state is None:
            raise OblModelAdapterError("start_game must run before action_request.")

        result = self._policy_result_for_action_request(request)
        return self._live_action_from_policy_result(result, legal_actions)

    def _policy_result_for_action_request(self, request: dict[str, Any]) -> Any:
        """Reuse an observed policy result or evaluate the current request.

        Args:
            request: Bot request containing legal actions or policy observations.

        Returns:
            Cached or newly evaluated greedy policy result.
        """

        # A matching observation signature reuses the already advanced hidden state.
        if "observation" in request and "legal_action_mask" in request:
            observation, legal_action_mask = _policy_inputs_from_request(
                request,
                context="action_request",
            )
            signature = _policy_signature(observation, legal_action_mask)
            if (
                self._pending_policy_result is not None
                and self._pending_policy_signature == signature
            ):
                return self._pending_policy_result
            result = self.inference.greedy_action(
                observation=observation,
                legal_actions=legal_action_mask,
                hidden_state=self.hidden_state,
            )
            self.hidden_state = result.hidden_state
            self._pending_policy_result = result
            self._pending_policy_signature = signature
            return result
        if self._pending_policy_result is not None:
            return self._pending_policy_result
        raise OblModelAdapterError(
            "action_request requires observation and legal_action_mask for "
            "trained-model inference unless policy_observation already ran."
        )

    def _live_action_from_policy_result(
        self,
        result: Any,
        legal_actions: list[str],
    ) -> str:
        """Translate the greedy policy result into a legal live action.

        Args:
            result: Greedy inference result with canonical action metadata.
            legal_actions: Canonical live action strings legal for this request.

        Returns:
            Matching legal action string using the existing fallback order.
        """

        # Prefer protocol translation before the legacy label and index fallbacks.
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
        """Receive terminal game metadata for logging/cleanup.

        Args:
            payload: Game configuration and authoritative layout payload.
        """

        # Require terminal outcome fields even though the adapter needs no cleanup work.
        if "final_score" not in payload or "terminal_reason" not in payload:
            raise OblModelAdapterError(
                "end_game requires final_score and terminal_reason."
            )


def load_model_adapter(model_path: str) -> OblModelPathAdapter:
    """Load the repository OBL adapter for a Bot Model Path.

    Args:
        model_path: Configured bot model file or directory.

    Returns:
        Loaded checkpoint adapter with inference metadata.
    """

    # Keep the public loader bound to the repository checkpoint adapter.
    return OblModelPathAdapter.load(model_path)


def _resolve_checkpoint_path(path: Path) -> Path:
    """Choose the preferred checkpoint from a model file or directory.

    Args:
        path: Existing model checkpoint file or directory.

    Returns:
        Preferred checkpoint file for the supplied model path.
    """

    # Prefer recognized seed-zero files within the existing sorted candidates.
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
    """Find the first available configuration beside a checkpoint.

    Args:
        path: Model path used to search for fallback configurations.
        checkpoint_path: Selected model checkpoint path.

    Returns:
        First existing checkpoint configuration path, or None.
    """

    # Checkpoint-specific configuration precedes directory-wide fallbacks.
    candidates = [
        checkpoint_path.with_suffix(".yaml"),
        path / "pipeline_config.yaml",
        path / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _policy_inputs_from_request(
    request: dict[str, Any],
    *,
    context: str,
) -> tuple[Any, Any]:
    """Require and extract the observation and legal action mask.

    Args:
        request: Bot request containing legal actions or policy observations.
        context: Request name included in validation diagnostics.

    Returns:
        Observation and legal action mask supplied by the request.
    """

    # Require both arrays before attempting any trained-model inference.
    if "observation" not in request or "legal_action_mask" not in request:
        raise OblModelAdapterError(
            f"{context} requires observation and legal_action_mask for "
            "trained-model inference."
        )
    return request["observation"], request["legal_action_mask"]


def _policy_signature(observation: Any, legal_action_mask: Any) -> str:
    """Serialize policy inputs to identify an already observed state.

    Args:
        observation: Policy observation for the current physical player.
        legal_action_mask: Policy action mask paired with the observation.

    Returns:
        Stable JSON representation of the paired policy inputs.
    """

    # Stable JSON identifies repeated observations independently of array wrappers.
    return json.dumps(
        {
            "observation": _json_safe(observation),
            "legal_action_mask": _json_safe(legal_action_mask),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _json_safe(value: Any) -> Any:
    """Convert array values to their JSON-compatible list representation.

    Args:
        value: Array or scalar policy input to serialize.

    Returns:
        Array contents as a list, or the original non-array value.
    """

    # Convert array wrappers without changing ordinary JSON-compatible values.
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _live_action_for_canonical_label(
    canonical_action: str, legal_actions: list[str]
) -> str | None:
    """Match a canonical policy label to a legal live action.

    Args:
        canonical_action: Canonical JAXMARL action label.
        legal_actions: Canonical live action strings legal for this request.

    Returns:
        Matching legal live action string, or None.
    """

    # Preserve legal-action order when translating policy slots and clues.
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
        jaxmarl_color = _slot_index(canonical_action)
        return _matching_clue_action(
            parsed_actions,
            action_type=2,
            value=hanabi_live_suit_from_jaxmarl_color(jaxmarl_color),
        )
    if canonical_action.startswith("clue_rank_"):
        return _matching_clue_action(
            parsed_actions, action_type=3, value=_slot_index(canonical_action) + 1
        )
    return None


def _slot_index(label: str) -> int:
    """Parse the numeric suffix of a canonical action label.

    Args:
        label: Canonical action label ending in an integer slot.

    Returns:
        Integer suffix identifying the canonical action slot.
    """

    # Canonical labels encode the slot in their final underscore-delimited suffix.
    return int(label.rsplit("_", 1)[1])


def _nth_action_of_type(
    parsed_actions: list[tuple[str, dict[str, Any]]],
    *,
    action_type: int,
    slot: int,
) -> str | None:
    """Find the legal action at the requested slot within its type.

    Args:
        parsed_actions: Legal action strings paired with their parsed payloads.
        action_type: Live protocol action-type integer.
        slot: Zero-based card slot selected by the policy.

    Returns:
        Requested action within its type, or None for an unavailable slot.
    """

    # Slot indices address only actions of the requested live action type.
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
    """Find the first legal clue with the requested type and value.

    Args:
        parsed_actions: Legal action strings paired with their parsed payloads.
        action_type: Live protocol action-type integer.
        value: Live protocol suit or rank value of the requested clue.

    Returns:
        First matching clue action string, or None.
    """

    # Return the first legal match without reordering the action catalogue.
    for raw, parsed in parsed_actions:
        if parsed.get("type") == action_type and parsed.get("value") == value:
            return raw
    return None


def _seed_zero_checkpoint(checkpoints: list[Path]) -> Path | None:
    """Find the first checkpoint whose name identifies seed zero.

    Args:
        checkpoints: Candidate checkpoints in stable filename order.

    Returns:
        First recognized seed-zero checkpoint, or None.
    """

    # Recognize the existing seed-zero filename spellings case-insensitively.
    for checkpoint in checkpoints:
        stem = checkpoint.stem.lower()
        if stem in {"seed_0", "seed0"}:
            return checkpoint
        if stem.endswith("_seed_0") or stem.endswith("_seed0"):
            return checkpoint
    return None
