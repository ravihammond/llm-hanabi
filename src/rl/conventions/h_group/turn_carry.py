"""Keep small tracker leaves together across a full synchronized training turn."""

from flax import struct
import jax
import jax.numpy as jnp

# Grouping short fields reduces the number of arrays returned by a GPU turn.
# Larger ledger fields are already contiguous and need no extra copying.
_MAX_FIELD_BYTES_PER_GAME = 2048


@struct.dataclass
class Carry:
    """Keep every game on its own row as it crosses the training boundary.

    Attributes:
        blocks: Original large arrays and one block per small field dtype.
        layout: Block index, column bounds and original shape for each field.
        structure: Immutable layout of the tracker and its response history.
    """

    blocks: tuple
    layout: tuple = struct.field(pytree_node=False)
    structure: object = struct.field(pytree_node=False)

    @classmethod
    def pack(cls, tracker, history):
        """Join short arrays with the same element type for each game.

        Args:
            tracker: Private ledger and ready decisions for each game.
            history: Numerical donor hands for the next response.

        Returns:
            Original values stored in type-specific rows or unchanged large arrays.
        """
        # Keep each game intact so any selection between games remains valid.
        leaves, structure = jax.tree.flatten((tracker, history))
        batch = tracker.unresolved.size
        groups = []
        positions = {}
        layout = []
        lengths = []
        for index, field in enumerate(leaves):
            width = field.size // batch
            small = field.nbytes <= batch * _MAX_FIELD_BYTES_PER_GAME
            block = positions.setdefault(field.dtype if small else index, len(groups))
            if block == len(groups):
                groups.append([])
                lengths.append(0)
            start = lengths[block]
            lengths[block] += width
            # Keep the original large array in the same shape its readers
            # already use, so publication never asks XLA for a second copy.
            groups[block].append(field.reshape(batch, width) if small else field)
            layout.append((block, start, lengths[block], field.shape))

        # Compact only at the boundary, after every consumer has finished.
        blocks = tuple(jnp.concatenate(fields, axis=1) if len(fields) > 1 else fields[0]
                       for fields in groups)
        return cls(blocks, tuple(layout), structure)

    def unpack(self):
        """Expose native shapes to the existing tracker and its public readers."""
        # Offsets depend only on the original static shapes, never on gameplay.
        fields = [self.blocks[i] if self.blocks[i].shape == shape else
                  self.blocks[i][:, start:stop].reshape(shape)
                  for i, start, stop, shape in self.layout]
        return jax.tree.unflatten(self.structure, fields)
