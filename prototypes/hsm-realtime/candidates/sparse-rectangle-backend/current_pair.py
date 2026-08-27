"""Read-only wrapper around the current grouped pair-matmul prototype."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

_PATH = Path(__file__).parents[1] / "dense-physical-mask" / "dense_mask.py"
_SPEC = importlib.util.spec_from_file_location("sparse_backend_current_pair", _PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load current pair backend from {_PATH}")
dense_mask = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dense_mask)


class CurrentPairResult(NamedTuple):
    """Current grouped result in the common prototype shape."""

    words: jax.Array
    valid_input: jax.Array
    rectangle_count: jax.Array


def compile_current_pair(
    rectangle_valid,
    rectangle_group,
    rectangle_axis_masks,
    *,
    group_count: int,
) -> CurrentPairResult:
    """Invoke the unchanged current grouped pair-matmul implementation."""

    words, valid = dense_mask.compile_rectangle_groups_matmul(
        rectangle_valid,
        rectangle_group,
        rectangle_axis_masks,
        group_count=group_count,
    )
    return CurrentPairResult(
        words, valid, jnp.sum(rectangle_valid, dtype=jnp.int32)
    )
