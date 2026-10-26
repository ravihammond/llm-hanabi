"""Set measured profiler compiler defaults before loading computation code."""

import os
from pathlib import Path
import shlex

_DEFAULT_PASS_SELECTION = "--xla_disable_hlo_passes=while-loop-invariant-code-motion"
_PASS_SELECTION_FLAGS = {"--xla_disable_hlo_passes", "--xla_enable_hlo_passes_only"}
_DEFAULT_FLAGS = (
    _DEFAULT_PASS_SELECTION,
    "--xla_cpu_parallel_codegen_split_count=64",
    "--xla_backend_extra_options=--enable-misched=false",
    "--xla_backend_optimization_level=1",
)


def _flag_names(flags: str) -> set[str]:
    """Read complete compiler flag names without interpreting quoted values.

    Args:
        flags: Inherited compiler flags in shell-token syntax.

    Returns:
        Flag names with equals-form values removed.

    Raises:
        ValueError: The flags contain an unterminated quoted value.
    """
    # Quoted diagnostic paths remain values even when they contain flag names.
    return {flag.partition("=")[0] for flag in shlex.split(flags)}


def hsm_compiler_options() -> dict[str, bool] | None:
    """Select the measured CPU thunk runtime unless the user chose a runtime.

    Initialization, selected updates and inspection share this runtime policy.
    Explicit HLO pass selection remains unchanged; an explicit CPU runtime flag
    controls every operation instead of this default.

    Returns:
        The HSM backend option, or None to inherit an explicit runtime.

    Raises:
        ValueError: XLA_FLAGS contains an unterminated quoted value.
    """
    # An executable override would win over the environment, so defer to users.
    names = _flag_names(os.environ.get("XLA_FLAGS", ""))
    if "--xla_cpu_use_thunk_runtime" in names:
        return None
    # The thunk runtime reduces cold compilation while retaining the measured
    # complete-turn advantage over the frozen Python reference.
    return {"xla_cpu_use_thunk_runtime": True}


def configure_compiler() -> None:
    """Set shared cache and compiler defaults while preserving explicit choices.

    Default the cache directory beneath XDG_CACHE_HOME or ~/.cache. JAX owns
    directory creation, enablement, and write thresholds. Preserve explicit
    directories, including empty values, and inherited compiler flags verbatim.
    Default CPU execution to one worker unless PJRT_NPROC or NPROC is provided.
    An explicit pass policy suppresses added environment flags. Otherwise retain
    explicit compiler choices while defaulting to 64 compilation partitions,
    backend optimization level one, and no pre-register-allocation scheduler.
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

    # Small HSM kernels avoid worker overhead while either user override wins.
    if "NPROC" not in os.environ:
        os.environ.setdefault("PJRT_NPROC", "1")

    # Read complete flag names so a quoted diagnostic path cannot select passes.
    existing = os.environ.get("XLA_FLAGS", "")
    names = _flag_names(existing)
    if names & _PASS_SELECTION_FLAGS:
        return

    # Append only missing defaults without changing inherited spelling or spacing.
    for default in _DEFAULT_FLAGS:
        if default.partition("=")[0] not in names:
            existing = f"{existing} {default}" if existing else default
    os.environ["XLA_FLAGS"] = existing
