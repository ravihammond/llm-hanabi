"""Maintain policy observations from authoritative live game events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hanabi_live.action_codec import ActionCodec
from hanabi_live.bot_protocol import BotFailureError


@dataclass
class BotGameMirror:
    """Policy-facing mirror initialized from the resolved game layout."""

    roster_player_id: str
    current_seat_id: str
    deck_order: list[dict]
    known_roster_player_ids: set[str] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)
    policy_env: Any | None = None
    policy_state: Any | None = None
    policy_observation: dict[str, Any] | None = None
    hand_order_by_seat: list[list[int | None]] | None = None
    next_draw_order: int = 0
    rng_counter: int = 0
    _codec: ActionCodec | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_start_game(
        cls, start_game: dict, *, enable_policy_inputs: bool = False
    ) -> "BotGameMirror":
        """Initialize a mirror from explicit start_game metadata."""

        assignment = start_game["roster_player_to_seat_id"]
        controlled_roster_index = str(
            start_game.get("controlled_roster_index", start_game["roster_index"])
        )
        current_seat_id = start_game["current_seat_id"]
        if assignment[controlled_roster_index] != current_seat_id:
            message = "Bot seat assignment does not match start_game payload."
            raise BotFailureError(
                message,
                report={
                    "failure_type": "mirror_layout_mismatch",
                    "message": message,
                    "start_game": start_game,
                },
            )
        if not start_game["deck_order"]:
            message = "Bot Game Mirror requires a non-empty Deck Order."
            raise BotFailureError(
                message,
                report={
                    "failure_type": "mirror_layout_mismatch",
                    "message": message,
                    "start_game": start_game,
                },
            )
        mirror = cls(
            roster_player_id=start_game["roster_player_id"],
            current_seat_id=current_seat_id,
            deck_order=start_game["deck_order"],
            known_roster_player_ids=set(start_game.get("known_roster_player_ids", [])),
        )
        if enable_policy_inputs:
            mirror._initialize_policy_inputs(start_game)
        return mirror

    def apply_public_event(self, event: dict) -> None:
        """Apply one Canonical Public Event to the mirror."""

        roster_player_id = event.get("roster_player_id")
        if (
            roster_player_id is not None
            and self.known_roster_player_ids
            and roster_player_id not in self.known_roster_player_ids
        ):
            message = (
                "Bot Game Mirror received event for an unknown Roster Player "
                f"{roster_player_id!r}."
            )
            raise BotFailureError(
                message,
                report={
                    "failure_type": "mirror_event_mismatch",
                    "message": message,
                    "event": event,
                    "known_roster_player_ids": sorted(self.known_roster_player_ids),
                },
            )
        if event.get("type") == "action_applied":
            self._apply_policy_action(event)
        self.events.append(event)

    def policy_action_request_payload(self, *, roster_index: int) -> dict[str, Any]:
        """Return the current eval observation and legal-action mask."""

        if (
            self.policy_env is None
            or self.policy_state is None
            or self.policy_observation is None
        ):
            raise BotFailureError(
                "Bot Game Mirror policy inputs are not initialized.",
                report={
                    "failure_type": "mirror_layout_mismatch",
                    "message": "Bot Game Mirror policy inputs are not initialized.",
                },
            )
        agent_id = self.policy_env.agents[roster_index]
        legal_moves = self.policy_env.get_legal_moves(self.policy_state)[agent_id]
        return {
            "observation": _json_array(self.policy_observation[agent_id]),
            "legal_action_mask": _json_array(legal_moves),
        }

    def _initialize_policy_inputs(self, start_game: dict) -> None:
        """Initialize the policy environment from the explicit seeded layout."""
        import contextlib
        import io

        import jax.numpy as jnp

        with contextlib.redirect_stdout(io.StringIO()):
            from jaxmarl.environments.hanabi import Hanabi

        deck_pairs = _deck_pairs(start_game["deck_order"])
        seat_order = [int(roster_index) for roster_index in start_game["seat_order"]]
        self.policy_env = Hanabi(
            num_agents=len(seat_order),
            shuffle_player_order=True,
        )
        deck = self.policy_env._one_hot_encode_deck(
            jnp.asarray(deck_pairs, dtype=jnp.int32)
        )
        self.policy_state = self.policy_env.get_first_state(
            deck,
            jnp.asarray(seat_order, dtype=jnp.int32),
        )
        self.policy_observation = self.policy_env.get_obs(
            self.policy_state,
            self.policy_state,
            self.policy_env.num_moves - 1,
        )
        self._codec = ActionCodec(len(seat_order), len(self.deck_order))
        self.hand_order_by_seat = self._codec.hands
        self.next_draw_order = self._codec.next_draw_order

    def _apply_policy_action(self, event: dict) -> None:
        """Advance the policy observation for one accepted public action."""
        if self.policy_env is None or self.policy_state is None:
            return
        action = event.get("action")
        if not isinstance(action, dict):
            raise BotFailureError(
                "Canonical Public Event action_applied must include an action object.",
                report={
                    "failure_type": "mirror_event_mismatch",
                    "message": "Canonical Public Event action_applied must include an action object.",
                    "event": event,
                },
            )

        import jax
        import numpy as np

        seat_index = int(np.nonzero(np.asarray(self.policy_state.cur_player_idx))[0][0])
        action_index = self._policy_action_index(action, seat_index=seat_index)
        roster_index = int(np.asarray(self.policy_state.seat_order)[seat_index])
        actions = {
            agent_id: self.policy_env.num_moves - 1
            for agent_id in self.policy_env.agents
        }
        actions[self.policy_env.agents[roster_index]] = action_index
        self.rng_counter += 1
        (
            self.policy_observation,
            self.policy_state,
            _rewards,
            _dones,
            _info,
        ) = self.policy_env.step(
            jax.random.PRNGKey(self.rng_counter),
            self.policy_state,
            actions,
        )

    def _policy_action_index(self, action: dict, *, seat_index: int) -> int:
        """Translate an accepted action through the shared physical hand codec."""
        if self._codec is None:
            self._codec = ActionCodec(
                int(self.policy_env.num_agents), len(self.deck_order)
            )
            if self.hand_order_by_seat is not None:
                self._codec.hands = self.hand_order_by_seat
        try:
            action_id = self._codec.encode(action, actor=seat_index)
        except ValueError as exc:
            raise BotFailureError(
                str(exc),
                report={
                    "failure_type": "mirror_event_mismatch",
                    "message": str(exc),
                    "action": action,
                    "seat_index": seat_index,
                },
            ) from exc
        self.hand_order_by_seat = self._codec.hands
        self.next_draw_order = self._codec.next_draw_order
        return action_id


def _deck_pairs(deck_order: list) -> list[tuple[int, int]]:
    """Normalize serialized card identities for the policy environment."""
    pairs = []
    for card in deck_order:
        if isinstance(card, dict):
            pairs.append((int(card["color"]), int(card["rank"])))
        else:
            pairs.append((int(card[0]), int(card[1])))
    return pairs


def _json_array(value: Any) -> list:
    """Serialize one policy array for the bot protocol."""
    import numpy as np

    return np.asarray(value).tolist()
