"""Test-owned builders for explicit H-Group replay scenarios."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import jax.numpy as jnp

from obl.obl_train.conventions.h_group.replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
)
from obl.obl_train.conventions.h_group.replay.archive import ArchiveReplay
from obl.obl_train.conventions.h_group.replay.normalization import (
    canonical_transition_from_action_id,
)
from obl.obl_train.conventions.h_group.replay.state import (
    BoundaryZeroGame,
    GroundedRepair,
    HSMArchiveState,
)


@dataclass(frozen=True)
class ReplayHistory:
    """Archive carrier used only while arranging behavioral scenarios.

    Attributes:
        archive: Canonical archive produced through production replay behavior.
    """

    archive: HSMArchiveState


class ReplayScenarioBuilder:
    """Build explicit histories through canonical production replay behavior.

    The builder owns test arrangement, including the mechanical conversion of
    an explicit Deck Order into canonical Boundary-zero hand and draw-pile
    geometry. Accepted actions still pass through production normalization and
    replay reduction; the fixture does not reproduce either algorithm.

    Attributes:
        _replay: Canonical reducer retained by reference for all scenarios.
    """

    def __init__(self, replay: ArchiveReplay | None = None) -> None:
        """Initialize a scenario builder with one replay owner.

        Args:
            replay: Optional reducer retained by reference. A fresh reducer is
                created when omitted.
        """

        self._replay = replay or ArchiveReplay()

    def initialize_history(
        self,
        *,
        generation_id: int,
        deck_order: Sequence[Sequence[int]],
        num_players: int,
        first_player: int = 0,
    ) -> ReplayHistory:
        """Create Boundary zero from an explicit worked Deck Order.

        Args:
            generation_id: Nonzero Archive Generation identity.
            deck_order: Complete standard deck in deal-and-draw order.
            num_players: Supported two-to-five-player topology.
            first_player: Seat acting at Replay Boundary zero.

        Returns:
            Test carrier containing the initialized canonical archive.

        Raises:
            ValueError: If the topology, first player, or Deck Order length is
                outside standard Hanabi geometry.
        """

        hand_size = 5 if num_players <= 3 else 4
        if num_players < 2 or num_players > 5:
            raise ValueError("standard Hanabi requires two to five players")
        if first_player < 0 or first_player >= num_players:
            raise ValueError("first player must name a live seat")
        if len(deck_order) != MAX_CARDS:
            raise ValueError(f"Deck Order must contain {MAX_CARDS} cards")

        identities = [int(color) * 5 + int(rank) for color, rank in deck_order]
        dealt = num_players * hand_size
        hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
        hand_identity = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
        for seat in range(num_players):
            for slot in range(hand_size):
                hand_valid = hand_valid.at[seat, slot].set(True)
                hand_identity = hand_identity.at[seat, slot].set(
                    identities[seat * hand_size + slot]
                )
        draw_count = MAX_CARDS - dealt
        draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_).at[:draw_count].set(True)
        draw_identity = (
            jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
            .at[:draw_count]
            .set(jnp.asarray(identities[dealt:], dtype=jnp.uint8))
        )
        game = BoundaryZeroGame(
            num_players=jnp.asarray(num_players, dtype=jnp.int8),
            hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
            first_player=jnp.asarray(first_player, dtype=jnp.int8),
            initial_hand_valid=hand_valid,
            initial_hand_identity=hand_identity,
            draw_pile_valid=draw_valid,
            draw_pile_identity=draw_identity,
        )
        return ReplayHistory(
            archive=self._replay.initialize_archive(
                jnp.asarray(generation_id, dtype=jnp.uint32), game
            )
        )

    def record_action(
        self,
        history: ReplayHistory,
        *,
        action_id: int,
    ) -> ReplayHistory:
        """Advance a scenario through canonical normalization and replay.

        Args:
            history: Scenario at the pre-action Replay Boundary.
            action_id: Authority-legal Canonical Action ID for the current actor.

        Returns:
            A new carrier containing the advanced canonical archive.

        Raises:
            ValueError: If normalization or replay rejects the action.
        """

        transition = canonical_transition_from_action_id(history.archive, action_id)
        return replace(
            history,
            archive=self._replay.record_transition(history.archive, transition),
        )

    def admit_grounded_repair(
        self,
        history: ReplayHistory,
        repair: GroundedRepair,
    ) -> ReplayHistory:
        """Admit one scenario repair through canonical replay ownership.

        Args:
            history: Scenario whose grounded physical domain is restricted.
            repair: Authority-validated Grounded Repair to admit.

        Returns:
            A new carrier containing the repaired canonical archive.

        Raises:
            ValueError: If replay rejects the repair's identity or boundary.
        """

        return replace(
            history,
            archive=self._replay.admit_grounded_repair(history.archive, repair),
        )
