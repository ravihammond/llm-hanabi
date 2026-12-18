"""Read retained five-player routes without expanding each historical stage."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, record_program


# The upper field of each stage records an answer as one plus its stable ID.
# Only these progress fields can change after admission to the tracker.
_PROGRESS = {
    "candidate_enabled": (7, 6),
    "cursor": (13, 3),
    "done": (16, 1),
    "stage_retired": (18, 1),
    "fulfilled_by": (19, 6),
}


class Routes(NamedTuple):
    """Keep one lane label and two words for each of its four original stages.

    Attributes:
        lane_words: Prepared identity and evidence bits with equivalence labels.
        stages: Rank, role and all current response progress in one uint32.
        originals: Five stable IDs, omitted for numerical readers with geometry.
        frame: Current positions and prior matching reveals, indexed like stages.
    """

    lane_words: jax.Array
    stages: jax.Array
    originals: jax.Array | None
    frame: jax.Array | None = None

    # The ordinary numerical reader already defines these exact lane fields.
    identities = record_program.PlayProgram.identities
    alive = record_program.PlayProgram.alive
    retired = record_program.PlayProgram.retired
    evidence_allowed = record_program.PlayProgram.evidence_allowed
    identity_masks = record_program.PlayProgram.identity_masks
    supplier_withdrawn = record_program.PlayProgram.supplier_withdrawn
    masks = hsm_types.PlayRoutes.masks
    active_masks = hsm_types.PlayRoutes.active_masks

    @property
    def record_ids(self):
        """Recover the original equivalence label, including unused lanes."""
        # Every original label is either a position zero to four or byte 255.
        label = (self.lane_words >> 11).astype(jnp.uint8)
        return jnp.where(label == 7, jnp.uint8(255), label)

    @property
    def stage_identity_masks(self):
        """Restore the single required identity of each original stage."""
        # An empty stage is label zero and returns the empty word.
        return (jnp.uint32(1) << (self.stages & 31)) >> 1

    @property
    def stage_roles(self):
        """Recover the original four-way role code."""
        # The two low role bits distinguish no duty, Play, Prompt and Finesse.
        return ((self.stages >> 5) & 3).astype(jnp.uint8)

    @property
    def conditional(self):
        """Retain the original conditional status independently of retirement."""
        # Updating cursor or membership cannot strengthen the original role.
        return (self.stages & (1 << 17)) != 0

    @property
    def candidate_enabled(self):
        """Preserve all membership positions and the withdrawal flag."""
        # An original may leave the hand without losing historical membership.
        return ((self.stages >> 7) & 63).astype(jnp.uint8)

    @property
    def cursor(self):
        """Recover the next possible response opportunity."""
        # A complete window can advance through all five positions.
        return ((self.stages >> 13) & 7).astype(jnp.uint8)

    @property
    def done(self):
        """Recognize a previously fulfilled stage."""
        # Completion alone does not identify the responding original.
        return (self.stages & (1 << 16)) != 0

    @property
    def stage_retired(self):
        """Read stage retirement separately from identity and completion."""
        # A retired role can still constrain the identities of original cards.
        return (self.stages & (1 << 18)) != 0

    @property
    def fulfilled_by(self):
        """Recover the original public answer or its missing sentinel."""
        # Adding one at admission made room for an empty answer.
        return ((self.stages >> 19) & 63).astype(jnp.int8) - jnp.int8(1)

    @property
    def candidate_ids(self):
        """Return each original attempt in the original response order."""
        # Six bits include every stable ID and padding, even between candidates.
        shifts = jnp.arange(hsm_types.MAX_CANDIDATES, dtype=jnp.uint32) * 6
        labels = (self.originals[..., None] >> shifts) & 63
        return labels.astype(jnp.int8) - jnp.int8(1)

    def replace(self, **updates):
        """Apply only the response fields that changed at this boundary.

        Args:
            **updates: Mutable fields of an original Play record.

        Returns:
            Updated routes with all unchanged label bits preserved.
        """
        # The static field names determine the overwrite mask at trace time.
        lanes = self.lane_words
        for name, shift in (("alive", 8), ("retired", 9)):
            if name in updates:
                mask = jnp.uint16(1 << shift)
                lanes = (lanes & ~mask) | jnp.where(updates.pop(name), mask, 0)

        clear = 0
        progress = jnp.uint32(0)
        for name, value in updates.items():
            shift, width = _PROGRESS[name]
            clear |= ((1 << width) - 1) << shift
            if name == "fulfilled_by":
                value = value + jnp.int8(1)
            progress |= value.astype(jnp.uint32) << shift
        stages = (self.stages & ~jnp.uint32(clear)) | progress if clear else self.stages
        return self._replace(lane_words=lanes, stages=stages)

    def unpack(self):
        """Restore the full public ledger after leaving the training step."""
        # Publication uses exactly the same fields as every numerical reader.
        return hsm_types.PlayRoutes(
            self.identities, self.alive, self.evidence_allowed, self.retired,
            self.record_ids, self.stage_identity_masks, self.stage_roles,
            self.candidate_ids, self.candidate_enabled, self.cursor, self.done,
            self.conditional, self.stage_retired, self.fulfilled_by)


def pack(routes):
    """Encode one new route or a fresh five-player training bank.

    Args:
        routes: Original generated alternatives before any private packing.

    Returns:
        Three arrays that preserve every retained route and its stable IDs.
    """
    # Equivalence labels are either first matching lane numbers or unused.
    lanes = record_program.lane_labels(routes)
    lanes |= (routes.record_ids.astype(jnp.uint16) & 7) << 11
    stages = jnp.uint32(32) - jax.lax.clz(routes.stage_identity_masks)
    stages |= routes.stage_roles.astype(jnp.uint32) << 5
    stages |= routes.conditional.astype(jnp.uint32) << 17

    # Five independent originals fit in one word. Keep every slot, including
    # the fifth, regardless of the shorter current execution width.
    shifts = jnp.arange(hsm_types.MAX_CANDIDATES, dtype=jnp.uint32) * 6
    ids = (routes.candidate_ids + jnp.int8(1)).astype(jnp.uint32)
    originals = jnp.sum(ids << shifts, axis=-1, dtype=jnp.uint32)
    progress = {name: getattr(routes, name) for name in _PROGRESS}
    return Routes(lanes, stages, originals).replace(**progress)
