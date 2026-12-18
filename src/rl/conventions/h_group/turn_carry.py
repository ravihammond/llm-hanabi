"""Keep small tracker leaves together across a full synchronized training turn."""

from flax import struct
import jax
import jax.numpy as jnp

# Grouping short fields reduces the number of arrays returned by a GPU turn.
# Larger ledger fields are already contiguous and need no extra copying.
_MAX_FIELD_BYTES_PER_GAME = 2048


def _use_program(field):
    """Keep CPU calls and small repairs on their ordinary array operations."""
    # Traced training fields arrive with a full game axis on the GPU.
    return (field.shape[0] > 128 and isinstance(field, jax.core.Tracer)
            and jax.default_backend() == "gpu")


def _write_fields(groups):
    """Bundle the short tracker fields using the same rows as the reader.

    Args:
        groups: One list per retained type or contiguous native field.

    Returns:
        Packed training rows in the original group order.
    """
    from jax.experimental import pallas as pl

    # Outside the full synchronized game, XLA can join tiny blocks on its own.
    batch = groups[0][0].shape[0]
    indices = [i for i, group in enumerate(groups) if len(group) > 1]
    if not indices or not _use_program(groups[0][0]):
        return tuple(jnp.concatenate(fields, 1) if len(fields) > 1 else fields[0]
                     for fields in groups)

    # Keep the large arrays out of the kernel. Every short field is consumed
    # once by the same program that writes its destination game.
    rows = tuple(tuple(groups[i]) for i in indices)
    outputs = tuple(jax.ShapeDtypeStruct((batch, sum(f.shape[1] for f in row)), row[0].dtype)
                    for row in rows)

    def kernel(inputs, *blocks):
        """Copy these native fields into contiguous intervals of their row."""
        # Each field may finish before its last vector, without writing padding.
        game = pl.program_id(0)
        for row, block in zip(inputs, blocks, strict=True):
            start = 0
            for field in row:
                width = field.shape[1]
                columns = jnp.arange(pl.next_power_of_2(width))
                used = columns < width
                values = pl.load(field, (game, columns), mask=used)
                pl.store(block, (game, start + columns), values, mask=used)
                start += width

    run = pl.pallas_call(
        kernel, out_shape=outputs, grid=(batch,), name="hsm_write_fields",
        compiler_params={"triton": {"num_warps": 2, "num_stages": 1}})
    blocks = dict(zip(indices, run(rows), strict=True))
    return tuple(blocks.get(i, fields[0]) for i, fields in enumerate(groups))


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
    if not _use_program(blocks[0]):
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
        blocks = _write_fields(groups)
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
