"""Compatibility patches for known JAX/Flax version mismatches."""

from __future__ import annotations

import jax
import jax._src.api_util as jax_api_util
from jax.extend import linear_util as jax_linear_util


def apply_flax_compat_patches() -> None:
    """Patch Flax 0.10.4 calls that target older JAX debug-info hooks."""

    if not hasattr(jax.api_util, "debug_info"):

        def _flax_debug_info_compat(traced_for, fun, args, kwargs):
            return jax_api_util.debug_info(
                traced_for,
                None,
                None,
                args,
                kwargs,
                (),
                (),
            )

        jax.api_util.debug_info = _flax_debug_info_compat

    if "debug_info" not in jax_linear_util.wrap_init.__code__.co_varnames:
        _jax_wrap_init = jax_linear_util.wrap_init

        def _flax_wrap_init_compat(f, params=None, debug_info=None):
            return _jax_wrap_init(f, params=params)

        jax_linear_util.wrap_init = _flax_wrap_init_compat
