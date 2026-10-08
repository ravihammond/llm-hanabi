# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep native response facts as positions in their unchanged Route windows."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types


_POSITION = 7
_REQUIRED = 64
_SUPPRESSED = 128


def _card_at_position(window, position):
    """Read Stable Card IDs from one-based positions, with zero meaning absent.

    Args:
        window: Original ordered candidates [B, R, W], with W <= 7.
        position: One-based candidate positions [B, V, P, R].

    Returns:
        Original card IDs on the position axes, or -1 for absent positions.
    """
    # Only the short shared window is expanded by the indexed read.
    index = jnp.maximum(position.astype(jnp.int32) - 1, 0)
    cards = jnp.take_along_axis(
        window[:, None, None], index[..., None], axis=-1, mode="clip"
    )[..., 0]
    return jnp.where(position != 0, cards, jnp.asarray(-1, window.dtype))


def _position_of_card(window, card):
    """Locate an original card without treating an empty slot as a candidate.

    Args:
        window: Original ordered candidates [B, R, W].
        card: Native response card IDs [B, V, P, R].

    Returns:
        One-based positions as uint8, with zero for absent IDs.
    """
    # Native response producers choose both IDs from this exact retained window.
    positions = jnp.arange(window.shape[-1], dtype=jnp.uint8) + jnp.uint8(1)
    matches = (card[..., None] == window[:, None, None]) & (card[..., None] >= 0)
    return jnp.max(jnp.where(matches, positions, jnp.uint8(0)), axis=-1)


def position_codes(window, primary, blocker, required_present=False):
    """Encode original supplier positions while keeping required presence distinct.

    Args:
        window: Shared original candidate cards, with at most seven positions.
        primary: One-based conditional or required supplier positions.
        blocker: One-based earlier blocker positions, or zero.
        required_present: Independent flags that a sole supplier was established.

    Returns:
        Uint8 codes with two three-bit positions and a required-presence bit.

    Raises:
        ValueError: The supplied window exceeds the native position capacity.
    """
    # Standard Hanabi windows have at most five cards; zero remains the sentinel.
    if window.shape[-1] > _POSITION:
        raise ValueError("Native response windows must contain at most seven positions")
    return (jnp.asarray(primary, jnp.uint8)
            | (jnp.asarray(blocker, jnp.uint8) << jnp.uint8(3))
            | jnp.where(required_present, jnp.uint8(_REQUIRED), jnp.uint8(0)))


def condition_codes(window, conditional):
    """Encode public conditional pairs using their own original Route window.

    Args:
        window: Original ordered candidate IDs [B, R, W].
        conditional: Native conditional IDs, masks, and paired blocker IDs.

    Returns:
        Lossless uint8 paired-position codes on the original response axes.
    """
    # Both IDs come from the same native window; no identity union chooses them.
    return position_codes(
        window, _position_of_card(window, conditional.card_ids),
        _position_of_card(window, conditional.blocker_card_ids),
    )


class WindowResponses(NamedTuple):
    """Retain original window positions instead of repeated Stable Card IDs.

    Attributes:
        codes: Two three-bit positions, required presence, and ID suppression
            on [B, V, P, R]. A zero blocker denotes no conditional response.
        window_cards: Original candidate IDs [B, R, W], unchanged by role filters.
        route_identity_masks: Arbitrary shared stage masks [B, 1, 1, R].
    """

    codes: jax.Array
    window_cards: jax.Array
    route_identity_masks: jax.Array

    @property
    def conditional_card_ids(self):
        """Return original responder IDs only for records with an earlier blocker."""
        # A sole required supplier shares the primary position but is not conditional.
        primary = self.codes & jnp.uint8(_POSITION)
        blocker = (self.codes >> jnp.uint8(3)) & jnp.uint8(_POSITION)
        return _card_at_position(self.window_cards, jnp.where(blocker != 0, primary, 0))

    @property
    def blocker_card_ids(self):
        """Return the earlier original card paired with each conditional response."""
        # Required-only and absent records retain their original -1 blocker.
        blocker = (self.codes >> jnp.uint8(3)) & jnp.uint8(_POSITION)
        return _card_at_position(self.window_cards, blocker)

    @property
    def required_present(self):
        """Return original requirement presence independently of ID suppression."""
        # Role and readiness filters must not erase the established identity mask.
        return (self.codes & jnp.uint8(_REQUIRED)) != 0

    @property
    def required_card_ids(self):
        """Return required IDs while preserving the separate suppression sentinel."""
        # A conditional response can coexist with a sole earlier supplier when
        # one owner has several original candidates. That supplier is its blocker.
        primary = self.codes & jnp.uint8(_POSITION)
        blocker = (self.codes >> jnp.uint8(3)) & jnp.uint8(_POSITION)
        supplier = jnp.where(blocker != 0, blocker, primary)
        cards = _card_at_position(
            self.window_cards, jnp.where(self.required_present, supplier, 0)
        )
        return jnp.where(
            (self.codes & jnp.uint8(_SUPPRESSED)) != 0,
            jnp.asarray(hsm_types.MAX_CARDS, cards.dtype), cards,
        )

    @property
    def required_identity_masks(self):
        """Expose every original required mask, including suppressed-ID records."""
        # Arbitrary masks remain shared until a consumer needs their frame presence.
        return jnp.where(self.required_present, self.route_identity_masks, jnp.uint32(0))

    @property
    def conditional(self):
        """Restore the unchanged public conditional record at its consuming boundary."""
        # Stable IDs preserve the exact responder/blocker pairing in every frame.
        cards = self.conditional_card_ids
        return hsm_types.ConditionalFinesseProjection(
            cards, jnp.where(cards >= 0, self.route_identity_masks, jnp.uint32(0)),
            self.blocker_card_ids,
        )

    def retain_required(self, eligible):
        """Suppress ineligible required IDs without changing any other response fact.

        Args:
            eligible: Role or readiness flags broadcastable to response frames.

        Returns:
            The same native responses with ineligible IDs set to MAX_CARDS.
        """
        # Preserve earlier suppression, even if another filter accepts the record.
        suppressed = jnp.where(eligible, jnp.uint8(0), jnp.uint8(_SUPPRESSED))
        return self._replace(codes=self.codes | suppressed)
