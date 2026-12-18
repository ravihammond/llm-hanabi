"""Keep small tracker leaves together across a full synchronized training turn."""

from flax import struct
import jax
import jax.numpy as jnp


@struct.dataclass
class Carry:
    """Retain the exact typed fields with a static map to contiguous rows."""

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
        groups = {}
        layout = []
        lengths = {}
        for index, field in enumerate(leaves):
            width = field.size // batch
            key = field.dtype if field.nbytes <= batch * 2048 else index
            fields = groups.setdefault(key, [])
            offset = lengths.get(key, 0)
            lengths[key] = offset + width
            fields.append(field.reshape(batch, width))
            layout.append((key, offset, offset + width, field.shape))

        # Compact only at the boundary, after every consumer has finished.
        blocks = {key: jnp.concatenate(fields, axis=1) if len(fields) > 1 else fields[0]
                  for key, fields in groups.items()}
        positions = {key: i for i, key in enumerate(blocks)}
        entries = tuple((positions[key], *details) for key, *details in layout)
        return cls(tuple(blocks.values()), entries, structure)

    def unpack(self):
        """Expose native shapes to the existing tracker and its public readers."""
        # Offsets depend only on the original static shapes, never on gameplay.
        fields = [self.blocks[i][:, start:stop].reshape(shape)
                  for i, start, stop, shape in self.layout]
        return jax.tree.unflatten(self.structure, fields)
