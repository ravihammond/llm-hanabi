"""Measure profiler operations once and report their recorded performance."""

from collections.abc import Callable
import copy
import time
from typing import Any

from . import cache_diagnostics

_COMMAND_STARTED_AT: float | None = None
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
        self.num_players, self.num_games, self.enabled = num_players, num_games, enabled
        self.compilations: dict[str, dict] = {}
        self.buffers: dict[str, dict] = {}
        self.ready_seconds: float | None = None
        self.readiness_scope = "first boundary"
        self.reset_turns()

    def compile(self, stage: str, build: Callable[[], Any]) -> Any:
        """Measure existing compiler work and inspect its completed executables.

        Args:
            stage: Selected, catalogue, or combined preparation scope.
            build: Existing production compilation call, invoked exactly once.

        Returns:
            The unchanged result of the existing compilation call.
        """
        # One scope encloses overlapping backends; individual cache attribution is unsafe.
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
            stage: Executable's selected or catalogue role.
            executable: Existing compiled operation with optional backend statistics.
        """
        # Some backends do not expose memory analysis; absence is never zero usage.
        analyze = getattr(executable, "memory_analysis", None)
        if analyze is None:
            return
        try:
            memory = analyze()
        except NotImplementedError:
            return
        if memory is not None:
            self.buffers[stage] = {
                label: int(getattr(memory, field))
                for label, field in _MEMORY_FIELDS.items()
            }

    def run_turn(self, operation: Callable, *arguments: Any) -> Any:
        """Time one synchronized selected HSM call, excluding input preparation.

        Args:
            operation: Already compiled selected HSM operation.
            *arguments: Existing selected-step arguments, including authority results.

        Returns:
            The operation's completed result without changing its structure.
        """
        import jax

        # Authority execution must finish before the HSM clock begins.
        jax.block_until_ready(arguments)
        started = time.perf_counter()
        result = jax.block_until_ready(operation(*arguments))
        self.record_turn(time.perf_counter() - started)
        return result

    def record_turn(self, seconds: float) -> None:
        """Add an already synchronized HSM duration to the observed turn mean.

        Args:
            seconds: Duration measured around one actual selected HSM call.
        """
        # Rollouts can reuse their existing samples without timing a second call.
        self.turn_count += 1
        self.turn_seconds += seconds

    def reset_turns(self) -> None:
        """Begin a fresh attempt while preserving original startup measurements.
        """
        # Reusing an executable does not create another cold or cached compilation.
        self.turn_count = 0
        self.turn_seconds = 0.0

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
                readiness_scope=self.readiness_scope,
                turn_count=self.turn_count,
                mean_turn_seconds=(
                    self.turn_seconds / self.turn_count if self.turn_count else None
                ),
                state_bytes_per_game=state_bytes,
                cache_mode=mode,
            )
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
        # Combined wall time already contains overlapping selected/catalogue work.
        seconds = (
            compilations["combined"]["seconds"]
            if "combined" in compilations
            else sum(record["seconds"] for record in compilations.values())
        )
        compilation = _milliseconds(seconds if compilations else None)
        readiness = _milliseconds(facts.get("ready_seconds"))
    rows = [f"Cold compilation time: {compilation}"]
    if include_mean:
        rows.append(f"Mean turn time: {_milliseconds(facts.get('mean_turn_seconds'))}")
    rows.append(f"Cold readiness time: {readiness}")
    if include_state:
        state = facts.get("state_bytes_per_game")
        memory = "N/A" if state is None else f"{state:,} bytes"
        rows.append(f"Persistent state memory: {memory}")
    # Keep each executable's temporary allocation separate from other memory.
    buffers = facts.get("buffers", {})
    temporary = "; ".join(
        f"{stage} {buffers[stage]['temporary']:,} bytes"
        for stage in ("selected", "catalogue") if stage in buffers
    )
    rows.append(f"Temporary buffers memory: {temporary or 'N/A'}")
    return "\n".join((*rows, ""))
