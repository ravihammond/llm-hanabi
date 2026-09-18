"""Set measured profiler compiler defaults before loading computation code."""

import os
from pathlib import Path
import shlex

_DEFAULT_PASS_SELECTION = "--xla_disable_hlo_passes=while-loop-invariant-code-motion"
_PASS_SELECTION_FLAGS = {"--xla_disable_hlo_passes", "--xla_enable_hlo_passes_only"}


def configure_compiler() -> None:
    """Set shared cache and compiler defaults while preserving explicit choices.

    Default the cache directory beneath XDG_CACHE_HOME or ~/.cache. JAX owns
    directory creation, enablement, and write thresholds. Preserve explicit
    directories, including empty values, and inherited compiler flags verbatim.
    Repeated calls leave the same environment across every computation mode.

    Raises:
        ValueError: Existing XLA_FLAGS contains an unterminated quoted value.
    """
    # Configure the persistent location even when the user owns compiler passes.
    if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
        configured_root = os.environ.get("XDG_CACHE_HOME")
        root = Path(configured_root) if configured_root else Path.home() / ".cache"
        os.environ.setdefault(
            "JAX_COMPILATION_CACHE_DIR", str(root / "jax" / "llm-hanabi")
        )

    # Read complete flag names so a quoted diagnostic path cannot select passes.
    existing = os.environ.get("XLA_FLAGS", "")
    if any(
        flag.partition("=")[0] in _PASS_SELECTION_FLAGS
        for flag in shlex.split(existing)
    ):
        return

    # The measured profiler graph compiles faster without this optional pass.
    os.environ["XLA_FLAGS"] = (
        f"{existing} {_DEFAULT_PASS_SELECTION}" if existing else _DEFAULT_PASS_SELECTION
    )
