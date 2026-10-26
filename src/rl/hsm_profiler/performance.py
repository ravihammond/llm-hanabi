"""Measure profiler operations once and report their recorded performance."""

from collections.abc import Callable
import copy
import math
import statistics
import time
from typing import Any

from . import cache_diagnostics

_COMMAND_STARTED_AT: float | None = None
_IMPORT_STARTED_AT: float | None = None
_IMPORT_SECONDS: float | None = None
_MEMORY_FIELDS = {
    "arguments": "argument_size_in_bytes",
    "outputs": "output_size_in_bytes",
    "temporary": "temp_size_in_bytes",
    "aliases": "alias_size_in_bytes",
    "generated_code": "generated_code_size_in_bytes",
}


def mark_command_start() -> None:
    """Start the readiness clock before the command loads its computation stack.
    """
    global _COMMAND_STARTED_AT
    # Keep help and socket-only clients free of computation dependencies.
    _COMMAND_STARTED_AT = time.perf_counter()


def mark_import_start() -> None:
    """Start the runtime-loading interval before importing computation modules."""
    global _IMPORT_STARTED_AT, _IMPORT_SECONDS
    # Only calculating commands open this interval; capture remains unmeasured.
    _IMPORT_STARTED_AT = time.perf_counter()
    _IMPORT_SECONDS = None


def finish_imports() -> None:
    """Close an explicitly started import interval before game setup begins."""
    global _IMPORT_STARTED_AT, _IMPORT_SECONDS
    # Direct library callers may have imported everything earlier; that is unknown.
    if _IMPORT_STARTED_AT is not None:
        _IMPORT_SECONDS = time.perf_counter() - _IMPORT_STARTED_AT
        _IMPORT_STARTED_AT = None


def _cache_mode(counts) -> str:
    """Classify observed cache events without inferring reuse from elapsed time.

    Args:
        counts: Cache enablement and actual eligible-request/hit counters.

    Returns:
        Cold, cached, mixed, or unknown preparation mode.
    """
    # Disabled caching guarantees compilation; zero eligible events alone does not.
    if not counts.enabled:
        return "cold"
    if not counts.eligible:
        return "unknown"
    if not counts.hits:
        return "cold"
    return "cached" if counts.hits == counts.eligible else "mixed"


def compilation_seconds(compilations: dict) -> float | None:
    """Add required build intervals without counting their overlapping children.

    Args:
        compilations: Recorded operations and the enclosing scope of each timer.

    Returns:
        Required HSM preparation time, or None before any build is recorded.
        Cache evidence separately determines whether this is a cold measurement.
    """
    # Initialization owns its interval. Selected and catalogue timers may instead
    # describe parts of one combined interval, which contributes only once.
    if not compilations:
        return None
    return sum(
        facts["seconds"] for stage, facts in compilations.items()
        if facts["cache_scope"] == stage
    )


class PerformanceMetrics:
    """Retain setup measurements and the current attempt's selected-turn samples."""

    def __init__(
        self,
        num_players: int,
        num_games: int = 1,
        enabled: bool = True,
        *,
        started_at: float | None = None,
    ):
        """Create host-only measurements for one profiler workload.

        Args:
            num_players: Supported game topology being measured.
            num_games: Number of synchronized game lanes in each compiled call.
            enabled: Whether the HSM is enabled for this workload.
            started_at: Optional owner-supplied monotonic startup timestamp.
        """
        # CLI runs include dependency loading; direct runtimes start here instead.
        origin = _COMMAND_STARTED_AT if started_at is None else started_at
        self.started_at = time.perf_counter() if origin is None else origin
        self.imports_seconds = _IMPORT_SECONDS
        self.num_players, self.num_games, self.enabled = num_players, num_games, enabled
        self.compilations: dict[str, dict] = {}
        self.buffers: dict[str, dict] = {}
        self.ready_seconds: float | None = None
        self.initialization_execution_seconds: float | None = None
        self.readiness_scope = "first boundary"
        self.reset_turns()

    def compile(self, stage: str, build: Callable[[], Any]) -> Any:
        """Measure existing compiler work and inspect its completed executables.

        Args:
            stage: Initializer, selected, catalogue, or combined preparation scope.
            build: Existing production compilation call, invoked exactly once.

        Returns:
            The unchanged result of the existing compilation call.
        """
        # Attribute cache events to this complete build scope, including its children.
        with cache_diagnostics.measure_cache() as counts:
            started = time.perf_counter()
            result = build()
            elapsed = time.perf_counter() - started
        facts = dict(
            seconds=elapsed,
            cache=_cache_mode(counts),
            cache_scope=stage,
            hits=counts.hits,
            eligible=counts.eligible,
        )
        self.compilations[stage] = facts
        if stage == "combined":
            for name in ("selected", "catalogue"):
                self.compilations[name] = dict(
                    facts, seconds=getattr(result, f"{name}_seconds")
                )
                self._record_memory(name, getattr(result, name))
        else:
            self._record_memory(stage, result)
        return result

    def _record_memory(self, stage: str, executable: Any) -> None:
        """Read the full compiler allocation report without executing extra work.

        Args:
            stage: Executable's initializer, selected, or catalogue role.
            executable: Existing compiled operation with optional backend statistics.
        """
        # Some backends do not expose memory analysis; absence is never zero usage.
        analyze = getattr(executable, "memory_analysis", lambda: None)
        try:
            memory = analyze()
        except NotImplementedError:
            memory = None
        self.buffers[stage] = {
            label: None if (value := getattr(memory, field, None)) is None else int(value)
            for label, field in _MEMORY_FIELDS.items()
        }

    def run_turn(self, operation: Callable, *arguments: Any) -> Any:
        """Time one synchronized selected HSM call, excluding input preparation.

        Args:
            operation: Compiled selected HSM operation returning ProfiledUpdate.
            *arguments: Existing selected-step arguments, including authority results.

        Returns:
            The ordinary HSMUpdate consumed by the public advancement path.
        """
        # Authority execution must finish before the HSM clock begins.
        result, elapsed = synchronized_call(operation, *arguments)
        self.record_turn(elapsed)
        # Counter transfer happens after timing, from this same completed call.
        # The authority adapter receives its usual update and never sees work.
        work = result.work
        self.graph_work.append(dict(
            logical=work.logical.tolist(), inactive=work.inactive.tolist(),
            worker_padding=work.worker_padding.tolist(),
        ))
        return result.update

    def run_initialization(self, operation: Callable, *arguments: Any) -> Any:
        """Measure initial state creation separately from compiler preparation.

        Args:
            operation: Already compiled production initializer.
            *arguments: Authority inputs for the initializer.

        Returns:
            The completed initial HSM state.
        """
        # Later resets reuse the operation without changing its startup measurement.
        result, elapsed = synchronized_call(operation, *arguments)
        if self.initialization_execution_seconds is None:
            self.initialization_execution_seconds = elapsed
        return result

    def record_turn(self, seconds: float) -> None:
        """Retain an already synchronized HSM duration in its original turn order.

        Args:
            seconds: Duration measured around one actual selected HSM call.
        """
        # Rollouts can reuse their existing samples without timing a second call.
        self.turn_seconds.append(seconds)

    def reset_turns(self) -> None:
        """Begin a fresh attempt while preserving original startup measurements.
        """
        # Reusing an executable does not create another cold or cached compilation.
        self.turn_seconds: list[float] = []
        self.graph_work: list[dict] = []

    def ready(self, scope: str = "first boundary") -> None:
        """Record the first ready point once, excluding later gameplay.

        Args:
            scope: Description of the computation that has become ready.
        """
        # Later reports and compatible resets retain the worker's original startup.
        if self.ready_seconds is None:
            self.ready_seconds = time.perf_counter() - self.started_at
            self.readiness_scope = scope

    def snapshot(self, state_bytes: int) -> dict:
        """Return independent transport/display facts without changing semantic JSON.

        Args:
            state_bytes: Measured persistent HSM bytes per game.

        Returns:
            JSON-safe measurements; unobserved durations remain None.
        """
        modes = {value["cache"] for value in self.compilations.values()}
        mode = next(iter(modes)) if len(modes) == 1 else "mixed" if modes else "unknown"
        # Deep-copy mutable setup facts so published reports cannot change afterward.
        return copy.deepcopy(
            dict(
                num_players=self.num_players,
                num_games=self.num_games,
                enabled=self.enabled,
                compilations=self.compilations,
                buffers=self.buffers,
                ready_seconds=self.ready_seconds,
                imports_seconds=self.imports_seconds,
                initialization_execution_seconds=self.initialization_execution_seconds,
                readiness_scope=self.readiness_scope,
                **turn_statistics(self.turn_seconds),
                graph_work=dict(kinds=["literal", "semantic", "cohort"],
                                turns=self.graph_work),
                state_bytes_per_game=state_bytes,
                cache_mode=mode,
                compilation_seconds=compilation_seconds(self.compilations),
            )
        )


def synchronized_call(operation: Callable, *arguments: Any) -> tuple[Any, float]:
    """Measure a complete device call after its inputs have become ready.

    Args:
        operation: Prepared operation, excluding compilation and input creation.
        *arguments: Existing arguments that may still have device work pending.

    Returns:
        The completed operation result and elapsed seconds for this whole call.
    """
    import jax

    # Waiting at both ends excludes upstream work and includes asynchronous output.
    jax.block_until_ready(arguments)
    started = time.perf_counter()
    result = jax.block_until_ready(operation(*arguments))
    return result, time.perf_counter() - started


def turn_statistics(samples: list[float]) -> dict:
    """Describe complete synchronized calls without dividing by game count.

    Args:
        samples: Selected HSM call durations in their original turn order.

    Returns:
        Samples, their count, and mean, median, nearest-rank p95, and maximum.
        Empty attempts have no duration statistics.
    """
    # The nearest-rank percentile is an observed duration, including the slowest
    # call for short games. It never invents a faster interpolated tail sample.
    ordered = sorted(samples)
    count = len(ordered)
    return dict(
        turn_seconds=list(samples),
        turn_count=count,
        mean_turn_seconds=statistics.fmean(samples) if count else None,
        median_turn_seconds=statistics.median(ordered) if count else None,
        p95_turn_seconds=ordered[math.ceil(0.95 * count) - 1] if count else None,
        max_turn_seconds=ordered[-1] if count else None,
    )


def _milliseconds(seconds: float | None) -> str:
    """Format an observed duration, keeping missing measurements explicit.

    Args:
        seconds: Recorded duration, or None when no measurement was made.

    Returns:
        Milliseconds in the existing profiler format, or N/A.
    """
    # Missing samples must not appear as zero-duration work.
    return "N/A" if seconds is None else f"{seconds * 1000:.3f} ms"


def _bytes(size: int | None) -> str:
    """Format a reported allocation without treating missing evidence as zero.

    Args:
        size: Optional compiler or persistent array payload size.

    Returns:
        A byte count, or N/A when the backend cannot report this allocation.
    """
    # A missing backend field is different from an observed empty buffer.
    return "N/A" if size is None else f"{size:,} bytes"


def _graph_work_rows(snapshot: dict) -> list[str]:
    """Format the last measured selected call without inventing absent work.

    Args:
        snapshot: Published operational measurements, separate from game facts.

    Returns:
        One graph-work row, or no row for an unprofiled workload.
    """
    # Logical game work stays distinct from inactive and padded worker jobs.
    turns = snapshot.get("graph_work", {}).get("turns", [])
    if not turns:
        return []
    last = turns[-1]
    logical = [sum(column) for column in zip(*last["logical"])]
    fields = (("logical", logical), ("inactive", last["inactive"]),
              ("worker padding", last["worker_padding"]))
    counts = "; ".join(
        f"{name} {' / '.join(str(value) for value in values)}"
        for name, values in fields
    )
    return [f"Graph calculations, last turn (literal / semantic / cohort): {counts}"]


def render_performance(
    snapshot: dict | None, *, include_mean: bool = True, include_state: bool = True
) -> str:
    """Render only the requested measurements for the existing report appendix.

    Args:
        snapshot: Recorded operational measurements, or None when unavailable.
        include_mean: Include mean turn time when it is not already in the report.
        include_state: Include state memory when it is not already in the report.

    Returns:
        Measurement rows without headings, thresholds, or verdicts.
    """
    facts = snapshot or {}
    compilations = facts.get("compilations", {})
    cold = facts.get("cache_mode") == "cold"
    compilation = readiness = "N/A (not a cold run)"
    if cold:
        # Combined wall time already contains both selected and catalogue work.
        compilation = _milliseconds(compilation_seconds(compilations))
        readiness = _milliseconds(facts.get("ready_seconds"))
    rows = [f"Cold compilation time: {compilation}"]
    for field, label in (
        ("imports_seconds", "Runtime loading time"),
        ("initialization_execution_seconds", "HSM initialization execution"),
    ):
        if facts.get(field) is not None:
            rows.append(f"{label}: {_milliseconds(facts[field])}")
    if include_mean:
        rows.append(f"Mean turn time: {_milliseconds(facts.get('mean_turn_seconds'))}")
    if facts.get("turn_count") and "max_turn_seconds" in facts:
        durations = " / ".join(
            _milliseconds(facts[f"{name}_turn_seconds"])
            for name in ("median", "p95", "max")
        )
        rows.append(f"Median / p95 / slowest turn: {durations}")
    rows.append(f"Cold readiness time: {readiness}")
    if include_state:
        rows.append(f"Persistent state memory: {_bytes(facts.get('state_bytes_per_game'))}")
    # Keep each executable's temporary allocation separate from other memory.
    buffers = facts.get("buffers", {})
    temporary = "; ".join(
        f"{stage} {_bytes(buffers[stage].get('temporary'))}"
        for stage in ("initialize", "selected", "catalogue") if stage in buffers
    )
    rows.append(f"Temporary buffers memory: {temporary or 'N/A'}")
    rows.extend(_graph_work_rows(facts))
    return "\n".join((*rows, ""))
