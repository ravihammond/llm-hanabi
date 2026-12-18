"""Keep small tracker leaves together across a full synchronized training turn."""

from flax import struct
import jax
import jax.numpy as jnp

# Grouping short fields reduces the number of arrays returned by a GPU turn.
# Larger ledger fields are already contiguous and need no extra copying.
_MAX_FIELD_BYTES_PER_GAME = 2048


def _read_fields(blocks, layout):
    """Expose every packed input with one launch for all short fields.

    Args:
        blocks: Small type-specific rows followed by native ledger arrays.
        layout: Original shapes and fixed block offsets for every leaf.

    Returns:
        Every leaf in its original physical shape.
    """
    from jax.experimental import pallas as pl

    # Host inspection and short repair batches retain their ordinary slices.
    batch = blocks[0].shape[0]
    tracing = isinstance(blocks[0], jax.core.Tracer)
    if batch <= 128 or not tracing or jax.default_backend() != "gpu":
        return [blocks[i] if blocks[i].shape == shape else
                blocks[i][:, start:stop].reshape(shape)
                for i, start, stop, shape in layout]

    # Keep all native ledger arrays out of the launch entirely.
    indices = [i for i, (block, _, _, shape) in enumerate(layout) if blocks[block].shape != shape]
    if not indices:
        return [blocks[i] for i, *_ in layout]
    packed = tuple(dict.fromkeys(layout[i][0] for i in indices))
    position = {block: i for i, block in enumerate(packed)}
    segments = [(position[block], start, stop - start)
                for block, start, stop, _ in (layout[i] for i in indices)]
    rows = tuple(blocks[i] for i in packed)
    outputs = tuple(jax.ShapeDtypeStruct((batch, width), rows[i].dtype)
                    for i, _, width in segments)

    def kernel(inputs, *fields):
        """Read each contiguous interval into its consumer's physical layout."""
        # Each GPU lane works on the same game throughout the launch.
        game = pl.program_id(0)
        for (i, start, width), field in zip(segments, fields, strict=True):
            columns = jnp.arange(pl.next_power_of_2(width))
            used = columns < width
            values = pl.load(inputs[i], (game, start + columns), mask=used)
            pl.store(field, (game, columns), values, mask=used)

    run = pl.pallas_call(
        kernel, out_shape=outputs, grid=(batch,), name="hsm_read_fields",
        compiler_params={"triton": {"num_warps": 2, "num_stages": 1}})
    leaves = dict(zip(indices, run(rows), strict=True))
    return [leaves[i].reshape(shape) if i in leaves else blocks[block]
            for i, (block, _, _, shape) in enumerate(layout)]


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
            tracker: Private ledger or ready decisions for each game.
            history: Numerical donor hands for the next response.

        Returns:
            Original values stored in type-specific rows or unchanged large arrays.
        """
        # Keep each game intact so any selection between games remains valid.
        leaves, structure = jax.tree.flatten((tracker, history))
        batch = leaves[0].shape[0]
        groups = []
        positions = {}
        layout = []
        lengths = []
        # The saved group index is already a compact block. Keep its physical
        # addresses intact so the next response can update changed rows.
        indexed = getattr(history, "indexed", None)
        stop = len(leaves) - len(jax.tree.leaves(indexed))
        for index, field in enumerate(leaves):
            width = field.size // batch
            small = index < stop and field.nbytes <= batch * _MAX_FIELD_BYTES_PER_GAME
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

    def replace_rows(self, indices, updates):
        """Replace the small fields of each changed game together.

        Args:
            indices: Destination game numbers with out-of-range padding.
            updates: Selected games in the same per-game layout.

        Returns:
            A complete set of rows including every unselected game.
        """
        # Every block uses the same game ordering, so padding never writes
        # into the following game, even when only one game needs a repair.
        blocks = tuple(old.at[indices].set(new, mode="drop") for old, new in
                       zip(self.blocks, updates.blocks, strict=True))
        return self.replace(blocks=blocks)

    def unpack(self):
        """Expose native shapes to the existing tracker and its public readers."""
        # Offsets depend only on the original static shapes, never on gameplay.
        fields = _read_fields(self.blocks, self.layout)
        return jax.tree.unflatten(self.structure, fields)
