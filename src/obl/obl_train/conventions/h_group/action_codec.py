"""Milestone 1 action codec aligned with ``env.hanabi.HanabiEnv``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

from .config import HanabiGameLayout


class ActionKind(str, Enum):
    """Public action families exposed by the Milestone 1 codec."""

    DISCARD = "discard"
    PLAY = "play"
    REVEAL_COLOR = "reveal_color"
    REVEAL_RANK = "reveal_rank"
    NOOP = "noop"


@dataclass(frozen=True)
class DecodedAction:
    """Typed action record for Milestone 1 transition extraction."""

    action_id: int
    kind: ActionKind
    slot: Optional[int] = None
    relative_target: Optional[int] = None
    target_player: Optional[int] = None
    hint_index: Optional[int] = None


class HanabiActionCodec:
    """Encode and decode Hanabi actions without hard-coded 21-action assumptions."""

    def __init__(self, layout: HanabiGameLayout):
        """Bind the codec to one fixed Hanabi topology."""

        self.layout = layout

    @classmethod
    def from_env(cls, env) -> "HanabiActionCodec":
        """Build a codec from a live ``HanabiEnv`` instance."""

        return cls(HanabiGameLayout.from_env(env))

    @classmethod
    def from_state(cls, state) -> "HanabiActionCodec":
        """Build a codec from raw state tensors when no env instance is available."""

        return cls(HanabiGameLayout.from_state(state))

    @property
    def num_moves(self) -> int:
        """The total action-space size for this layout, including NOOP."""

        return self.layout.num_moves

    @property
    def discard_range(self) -> range:
        """The contiguous action-id range reserved for discard actions."""

        return range(0, self.layout.hand_size)

    @property
    def play_range(self) -> range:
        """The contiguous action-id range reserved for play actions."""

        return range(self.layout.hand_size, 2 * self.layout.hand_size)

    @property
    def color_hint_range(self) -> range:
        """The contiguous action-id range reserved for color clues."""

        start = 2 * self.layout.hand_size
        stop = start + ((self.layout.num_players - 1) * self.layout.num_colors)
        return range(start, stop)

    @property
    def rank_hint_range(self) -> range:
        """The contiguous action-id range reserved for rank clues."""

        start = self.color_hint_range.stop
        stop = start + ((self.layout.num_players - 1) * self.layout.num_ranks)
        return range(start, stop)

    def encode_discard(self, slot: int) -> int:
        """Encode a discard from one actor-relative hand slot."""

        self._validate_slot(slot)
        return slot

    def encode_play(self, slot: int) -> int:
        """Encode a play from one actor-relative hand slot."""

        self._validate_slot(slot)
        return self.layout.hand_size + slot

    def encode_color_hint(self, relative_target: int, color_index: int) -> int:
        """Encode a color clue using actor-relative target ordering."""

        self._validate_relative_target(relative_target)
        self._validate_color_index(color_index)
        target_offset = relative_target - 1
        return (2 * self.layout.hand_size) + (target_offset * self.layout.num_colors) + color_index

    def encode_rank_hint(self, relative_target: int, rank_index: int) -> int:
        """Encode a rank clue using actor-relative target ordering."""

        self._validate_relative_target(relative_target)
        self._validate_rank_index(rank_index)
        target_offset = relative_target - 1
        rank_base = (2 * self.layout.hand_size) + ((self.layout.num_players - 1) * self.layout.num_colors)
        return rank_base + (target_offset * self.layout.num_ranks) + rank_index

    def encode_noop(self) -> int:
        """Return the reserved NOOP action id for this layout."""

        return self.num_moves - 1

    def encode(self, action: DecodedAction) -> int:
        """Encode a typed action record back into the flat environment action id.

        Args:
            action: The typed action payload. The required fields depend on
                ``action.kind``.

        Returns:
            The flat action id understood by ``HanabiEnv``.

        Raises:
            ValueError: If the action omits a required field or uses an
                unsupported action kind.
        """

        if action.kind == ActionKind.DISCARD:
            return self.encode_discard(self._require(action.slot, "slot"))
        if action.kind == ActionKind.PLAY:
            return self.encode_play(self._require(action.slot, "slot"))
        if action.kind == ActionKind.REVEAL_COLOR:
            return self.encode_color_hint(
                self._require(action.relative_target, "relative_target"),
                self._require(action.hint_index, "hint_index"),
            )
        if action.kind == ActionKind.REVEAL_RANK:
            return self.encode_rank_hint(
                self._require(action.relative_target, "relative_target"),
                self._require(action.hint_index, "hint_index"),
            )
        if action.kind == ActionKind.NOOP:
            return self.encode_noop()
        raise ValueError(f"Unsupported action kind: {action.kind}")

    def decode(self, action_id: int, *, actor: Optional[int] = None) -> DecodedAction:
        """Decode one flat action id into a typed action record.

        Args:
            action_id: The environment action id to decode.
            actor: Optional absolute seat index of the acting player. When
                provided, hint actions resolve ``target_player`` as an absolute
                seat; otherwise only the relative target is filled.

        Returns:
            A ``DecodedAction`` describing the action geometry.

        Raises:
            ValueError: If ``action_id`` or ``actor`` is outside the layout's
                supported ranges.
        """

        if action_id < 0 or action_id >= self.num_moves:
            raise ValueError(f"Action id out of range: {action_id}")

        if actor is not None and (actor < 0 or actor >= self.layout.num_players):
            raise ValueError(f"Actor index out of range: {actor}")

        if action_id in self.discard_range:
            return DecodedAction(action_id=action_id, kind=ActionKind.DISCARD, slot=action_id)

        if action_id in self.play_range:
            return DecodedAction(
                action_id=action_id,
                kind=ActionKind.PLAY,
                slot=action_id - self.layout.hand_size,
            )

        if action_id in self.color_hint_range:
            action_idx = action_id - self.color_hint_range.start
            target_offset = action_idx // self.layout.num_colors
            hint_index = action_idx % self.layout.num_colors
            relative_target = target_offset + 1
            return DecodedAction(
                action_id=action_id,
                kind=ActionKind.REVEAL_COLOR,
                relative_target=relative_target,
                target_player=self._resolve_target(actor, relative_target),
                hint_index=hint_index,
            )

        if action_id in self.rank_hint_range:
            action_idx = action_id - self.rank_hint_range.start
            target_offset = action_idx // self.layout.num_ranks
            hint_index = action_idx % self.layout.num_ranks
            relative_target = target_offset + 1
            return DecodedAction(
                action_id=action_id,
                kind=ActionKind.REVEAL_RANK,
                relative_target=relative_target,
                target_player=self._resolve_target(actor, relative_target),
                hint_index=hint_index,
            )

        return DecodedAction(action_id=action_id, kind=ActionKind.NOOP)

    def render(self, action_id: int) -> str:
        """Render one action id into a compact human-readable label."""

        decoded = self.decode(action_id)
        if decoded.kind == ActionKind.DISCARD:
            return f"D{decoded.slot}"
        if decoded.kind == ActionKind.PLAY:
            return f"P{decoded.slot}"
        if decoded.kind == ActionKind.REVEAL_COLOR:
            color = self.layout.color_map[self._require(decoded.hint_index, "hint_index")]
            return f"H{color} to P{self._require(decoded.relative_target, 'relative_target')} relative"
        if decoded.kind == ActionKind.REVEAL_RANK:
            rank = self._require(decoded.hint_index, "hint_index") + 1
            return f"H{rank} to P{self._require(decoded.relative_target, 'relative_target')} relative"
        return "N"

    def action_encoding(self) -> Dict[int, str]:
        """Return the full action-id-to-label lookup table for this layout."""

        return {action_id: self.render(action_id) for action_id in range(self.num_moves)}

    def _resolve_target(self, actor: Optional[int], relative_target: int) -> Optional[int]:
        """Resolve an actor-relative clue target into an absolute seat index."""

        if actor is None:
            return None
        return int((actor + relative_target) % self.layout.num_players)

    def _validate_slot(self, slot: int) -> None:
        """Reject hand slots that fall outside the layout's live hand width."""

        if slot < 0 or slot >= self.layout.hand_size:
            raise ValueError(f"Slot out of range: {slot}")

    def _validate_relative_target(self, relative_target: int) -> None:
        """Reject clue targets that do not reference another player."""

        if relative_target < 1 or relative_target >= self.layout.num_players:
            raise ValueError(f"Relative target out of range: {relative_target}")

    def _validate_color_index(self, color_index: int) -> None:
        """Reject color indices outside the layout's clue alphabet."""

        if color_index < 0 or color_index >= self.layout.num_colors:
            raise ValueError(f"Color index out of range: {color_index}")

    def _validate_rank_index(self, rank_index: int) -> None:
        """Reject rank indices outside the layout's clue alphabet."""

        if rank_index < 0 or rank_index >= self.layout.num_ranks:
            raise ValueError(f"Rank index out of range: {rank_index}")

    @staticmethod
    def _require(value: Optional[int], field_name: str) -> int:
        """Return a required decoded-action field or raise a consistent error."""

        if value is None:
            raise ValueError(f"Missing required field: {field_name}")
        return value
