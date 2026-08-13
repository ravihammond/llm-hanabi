"""Dense valid-row packing for workflow projections."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp


def append_valid_rows(prefix: Any, suffix: Any) -> Any:
    """Pack valid prefix rows before valid suffix rows without collisions."""

    prefix_count = jnp.sum(prefix.valid, dtype=jnp.int32)
    suffix_count = jnp.sum(suffix.valid, dtype=jnp.int32)
    row_axis = jnp.arange(prefix.valid.size, dtype=jnp.int32)
    prefix_rows = jnp.nonzero(
        prefix.valid,
        size=prefix.valid.size,
        fill_value=0,
    )[0]
    suffix_rows = jnp.nonzero(
        suffix.valid,
        size=suffix.valid.size,
        fill_value=0,
    )[0]
    prefix_row = prefix_rows[jnp.clip(row_axis, 0, prefix.valid.size - 1)]
    suffix_row = suffix_rows[
        jnp.clip(row_axis - prefix_count, 0, suffix.valid.size - 1)
    ]
    use_prefix = row_axis < prefix_count
    use_suffix = (row_axis >= prefix_count) & (row_axis < prefix_count + suffix_count)
    # A canonical carrier owns canonical padding on every invalid row. When
    # the prefix is full this row is never selected because the output is full.
    padding_row = jnp.argmax(~prefix.valid).astype(jnp.int32)

    def append_leaf(
        prefix_value: jnp.ndarray,
        suffix_value: jnp.ndarray,
    ) -> jnp.ndarray:
        """Pack one pair of aligned leaf arrays into canonical valid-row order."""

        trailing_singletons = (1,) * (prefix_value.ndim - 1)
        prefix_mask = use_prefix.reshape((use_prefix.size,) + trailing_singletons)
        suffix_mask = use_suffix.reshape((use_suffix.size,) + trailing_singletons)
        padding = jnp.broadcast_to(
            prefix_value[padding_row],
            prefix_value.shape,
        )
        return jnp.where(
            prefix_mask,
            prefix_value[prefix_row],
            jnp.where(suffix_mask, suffix_value[suffix_row], padding),
        )

    return jax.tree_util.tree_map(append_leaf, prefix, suffix)
