"""Compile read-only route operands without changing original retained records."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types


class PlayProgram(NamedTuple):
    """Pack scalar lane and stage operands used by prepared joins and sources.

    Original stable IDs and fulfillment histories stay in the retained bank.
    Prepared geometry already supplies their current positions and discharge
    results. This private profile is used only alongside that complete geometry.
    All uint8 role, cursor and enabled values are preserved, including unused
    upper bits; identity bytes retain their signed int8 interpretation.

    Attributes:
        lane_words: Uint16 identity byte, alive bit 8, retired bit 9 and
            connector evidence eligibility bit 10.
        stage_identity_masks: Unchanged uint32 identity words per stage.
        stage_words: Uint16 role byte, conditional bit 8, done bit 9 and
            stage-retired bit 10.
        window_words: Uint16 enabled byte and cursor in bits 8 through 15.
    """

    lane_words: jax.Array
    stage_identity_masks: jax.Array
    stage_words: jax.Array
    window_words: jax.Array

    @property
    def identities(self):
        """Read the exact signed original identity byte.

        Returns:
            Signed original identity bytes, including -1 padding.
        """
        # The low byte keeps its original sign, so padding returns as -1.
        return (self.lane_words & jnp.uint16(255)).astype(jnp.int8)

    @property
    def alive(self):
        """Read original compatibility independently of retirement.

        Returns:
            Original lane compatibility flags.
        """
        # Compatibility stays independent of the lifetime of the named role.
        return (self.lane_words & jnp.uint16(256)) != 0

    @property
    def retired(self):
        """Read original focus-role retirement without discarding identities.

        Returns:
            Original focus-role retirement flags.
        """
        # Retirement ends the duty without deleting the retained identity.
        return (self.lane_words & jnp.uint16(512)) != 0

    @property
    def evidence_allowed(self):
        """Read connector evidence eligibility without changing compatibility.

        Returns:
            Frozen permission for each route to establish supplier evidence.
        """
        # A possible focus meaning need not justify its hidden connectors.
        return (self.lane_words & jnp.uint16(1024)) != 0

    @property
    def identity_masks(self):
        """Match the original route identity projection, including padding.

        Returns:
            One uint32 identity word per lane, with zero for padding.
        """
        # A padded lane contributes no identity, even though its safe shift
        # uses zero.
        indices = jnp.maximum(self.identities, 0).astype(jnp.uint32)
        bits = jnp.left_shift(jnp.uint32(1), indices)
        return jnp.where(self.identities >= 0, bits, jnp.uint32(0))

    @property
    def stage_roles(self):
        """Retain the complete original role byte.

        Returns:
            Complete original uint8 role codes for every stage.
        """
        # Read the whole role byte; packing must not reinterpret unused bits.
        return (self.stage_words & jnp.uint16(255)).astype(jnp.uint8)

    @property
    def conditional(self):
        """Read the original deferrable-window flag.

        Returns:
            Original conditional-window flags for every stage.
        """
        # Each original stage keeps its own deferred-response window.
        return (self.stage_words & jnp.uint16(256)) != 0

    @property
    def done(self):
        """Read public completion without inventing an original certificate.

        Returns:
            Recorded public completion flags for every stage.
        """
        # Completion remains recorded even after the stage role retires.
        return (self.stage_words & jnp.uint16(512)) != 0

    @property
    def stage_retired(self):
        """Read retired stage duties while retaining original source evidence.

        Returns:
            Original stage-role retirement flags.
        """
        # Retirement releases the stage duty while its identity relation
        # remains.
        return (self.stage_words & jnp.uint16(1024)) != 0

    @property
    def candidate_enabled(self):
        """Retain every original enabled-position bit.

        Returns:
            Complete original uint8 candidate-membership bytes.
        """
        # The original enabled positions survive cursor movement unchanged.
        return (self.window_words & jnp.uint16(255)).astype(jnp.uint8)

    @property
    def supplier_withdrawn(self):
        """Read the same supplier correction carried by the retained record.

        Returns:
            Stages whose original supplier assumption has been withdrawn.
        """
        # Packing preserves the whole byte, including the explicit correction bit.
        return (self.candidate_enabled & hsm_types.SUPPLIER_WITHDRAWN) != 0

    @property
    def cursor(self):
        """Retain the exact original cursor byte.

        Returns:
            Complete original uint8 response cursors.
        """
        # The high byte names the next original position without compacting
        # holes.
        return (self.window_words >> jnp.uint16(8)).astype(jnp.uint8)


def lane_labels(routes):
    """Share each alternative's identity and permissions across readers."""
    # Cast through uint8 to keep the exact -1 padding byte.
    lane = routes.identities.astype(jnp.uint8).astype(jnp.uint16)
    lane |= routes.alive.astype(jnp.uint16) << jnp.uint16(8)
    lane |= routes.retired.astype(jnp.uint16) << jnp.uint16(9)
    return lane | (routes.evidence_allowed.astype(jnp.uint16) << jnp.uint16(10))


def prepare(routes):
    """Pack unchanged route fields once for repeated numerical scope readers.

    Args:
        routes: Original Play alternatives and their unchanged response
            progress.

    Returns:
        Packed operands with the same original lane and stage axes.
    """
    # Five-player training already retains the numerical stage program. Its
    # current positions and original memberships are in the shared geometry.
    if hasattr(routes, "lane_words"):
        return routes._replace(originals=None, frame=None)
    lane = lane_labels(routes)
    stage = routes.stage_roles.astype(jnp.uint16)
    stage |= routes.conditional.astype(jnp.uint16) << jnp.uint16(8)
    stage |= routes.done.astype(jnp.uint16) << jnp.uint16(9)
    stage |= routes.stage_retired.astype(jnp.uint16) << jnp.uint16(10)
    window = routes.candidate_enabled.astype(jnp.uint16)
    window |= routes.cursor.astype(jnp.uint16) << jnp.uint16(8)
    return PlayProgram(lane, routes.stage_identity_masks, stage, window)
