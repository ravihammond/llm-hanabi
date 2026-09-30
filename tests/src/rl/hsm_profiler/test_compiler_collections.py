"""Keep compiler collection cleanup bounded, observable, and inside preparation."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from rl.hsm_profiler import compilation
from rl.hsm_profiler import performance


class Collector:
    """Model collection policy without changing the test process's real collector."""

    def __init__(self, events):
        """Initialize enabled collection and a deterministic elapsed clock.

        Args:
            events: Shared observations from compilation, cleanup, and timing.
        """
        # A full collection costs seven clock units, making omitted cleanup visible.
        self.events = events
        self.enabled = True
        self.elapsed = 0.0
        self.failure = None

    def isenabled(self):
        """Return the caller's current cyclic-collection policy.

        Returns:
            Whether automatic cyclic collection is currently enabled.
        """
        # Nested compiler entry points observe the outer owner's current policy.
        return self.enabled

    def disable(self):
        """Suspend automatic collections and record policy ownership."""
        # Record policy changes separately from actual compiler operations.
        self.events.append(("disable",))
        self.enabled = False

    def enable(self):
        """Restore automatic collection after owned cleanup."""
        # Restoration remains observable even when collection raises an exception.
        self.events.append(("enable",))
        self.enabled = True

    def collect(self):
        """Perform observable cleanup, optionally raising a configured failure.

        Returns:
            Zero reclaimed objects, as in a completed empty heap sweep.

        Raises:
            RuntimeError: The configured cleanup failure.
        """
        # Charge cleanup before the compiler entry point returns to its timer.
        self.events.append(("collect",))
        self.elapsed += 7.0
        if self.failure is not None:
            raise self.failure
        return 0


class LoweredOperation:
    """Expose the public preparation boundary without executing JAX compilation."""

    def __init__(self, name, collector, events):
        """Retain compiler identity and shared observable policy.

        Args:
            name: Selected or catalogue compiler identity.
            collector: Test-local collection policy and elapsed clock.
            events: Shared operation and cleanup observations.
        """
        # Distinct results detect accidentally returning the other executable.
        self.name = name
        self.collector = collector
        self.events = events
        self.result = object()
        self.failure = None
        self.compiler_options = None

    def compile(self, compiler_options=None):
        """Complete one fake backend while exposing its collection policy.

        Args:
            compiler_options: Optional per-executable backend configuration.

        Returns:
            This operation's unique executable result.

        Raises:
            RuntimeError: The configured backend failure.
        """
        # Completion events must precede the combined owner's final collection.
        self.compiler_options = compiler_options
        self.events.append(("compile", self.name, self.collector.enabled))
        self.collector.elapsed += 1.0
        if self.failure is not None:
            raise self.failure
        self.events.append(("completed", self.name))
        return self.result


@contextmanager
def no_cache_events():
    """Substitute cache observation without loading or running a backend.

    Yields:
        The counters needed by the unchanged real preparation timer.
    """
    # Cache instrumentation is independent of the cleanup ownership under test.
    yield SimpleNamespace(enabled=False, hits=0, eligible=0)


@pytest.fixture
def compiler_context(monkeypatch):
    """Prepare public compiler entry points with observable external dependencies.

    Args:
        monkeypatch: Isolated replacement of collector, lowerings, and clock.

    Returns:
        Fake external compilers and the real performance-metric owner.
    """
    # Replace the external boundaries, retaining every production compile wrapper.
    events = []
    collector = Collector(events)
    selected = LoweredOperation("selected", collector, events)
    catalogue = LoweredOperation("catalogue", collector, events)
    monkeypatch.setattr(compilation, "gc", collector, raising=False)
    monkeypatch.setattr(compilation, "lower_selected_step", lambda *a, **k: selected)
    monkeypatch.setattr(compilation, "lower_catalogue", lambda *a, **k: catalogue)
    monkeypatch.setattr(performance.cache_diagnostics, "measure_cache", no_cache_events)

    def clock():
        """Expose the elapsed preparation time at every real timing boundary.

        Returns:
            Deterministic time including completed compiler and cleanup work.
        """
        # The last clock sample must occur after cleanup and policy restoration.
        events.append(("clock", collector.elapsed))
        return collector.elapsed

    monkeypatch.setattr(performance, "time", SimpleNamespace(perf_counter=clock))
    return SimpleNamespace(
        collector=collector, selected=selected, catalogue=catalogue,
        events=events, clock=clock,
        metrics=performance.PerformanceMetrics(5, started_at=0.0),
    )


def compile_entry(context, entry):
    """Invoke one real public compiler under its existing measurement owner.

    Args:
        context: Observable external dependencies and real metric recorder.
        entry: Selected, catalogue, or combined preparation entry point.

    Returns:
        The unchanged executable or combined preparation result.
    """
    # Shape lowering is stubbed; public compiler orchestration still executes.
    machine = SimpleNamespace(topology=object())
    operations = {
        "selected": lambda: compilation.compile_selected_step(machine, None, None),
        "catalogue": lambda: compilation.compile_catalogue(
            machine.topology, None, None, None,
        ),
        "combined": lambda: compilation.compile_boundary(
            machine, None, None, None, clock=context.clock,
        ),
    }
    return context.metrics.compile(entry, operations[entry])


@pytest.mark.parametrize("entry", ("selected", "catalogue", "combined"))
def test_compiler_cleanup_finishes_inside_measured_preparation(compiler_context, entry):
    """Account for cleanup once after all requested executable work has completed.

    Args:
        compiler_context: Observable compiler dependencies and real metrics.
        entry: Public compiler entry point under measurement.
    """
    # Combined preparation must return both results before its one owned cleanup.
    context = compiler_context
    result = compile_entry(context, entry)
    if entry == "combined":
        assert result.selected is context.selected.result
        assert result.catalogue is context.catalogue.result
    else:
        assert result is getattr(context, entry).result
    labels = [event[0] for event in context.events]
    assert (
        labels.count("collect") == labels.count("disable")
        == labels.count("enable") == 1
    )
    assert all(not event[2] for event in context.events if event[0] == "compile")
    completed = [index for index, label in enumerate(labels) if label == "completed"]
    assert len(completed) == (2 if entry == "combined" else 1)
    assert max(completed) < labels.index("collect") < labels.index("enable")
    assert labels[-1] == "clock"
    assert context.metrics.compilations[entry]["seconds"] == len(completed) + 7.0
    assert context.collector.enabled


@pytest.mark.parametrize("entry", ("selected", "catalogue", "combined"))
@pytest.mark.parametrize(
    "flags, expected",
    (
        ("", {"xla_cpu_use_thunk_runtime": False}),
        ('--xla_dump_to="/tmp/--xla_cpu_use_thunk_runtime=trace output"',
         {"xla_cpu_use_thunk_runtime": False}),
        ("--xla_enable_hlo_passes_only=algsimp", {"xla_cpu_use_thunk_runtime": False}),
        ("--xla_cpu_use_thunk_runtime=true", None),
        ("--xla_cpu_use_thunk_runtime false", None),
        ("--xla_cpu_use_thunk_runtime=", None),
    ),
)
def test_hsm_backends_preserve_explicit_runtime_choice(
    compiler_context, monkeypatch, entry, flags, expected,
):
    """Use direct execution for both operations without a user runtime override.

    Args:
        compiler_context: Real compiler wrappers with observable backend endpoints.
        monkeypatch: Isolated inherited compiler flags for this request.
        entry: Selected, catalogue, or combined public preparation entry point.
        flags: User-owned environment flags, including quoted unrelated values.
        expected: HSM compiler options, or None to inherit the user's choice.
    """
    # Pass selection controls transformations; the runtime has its own override.
    monkeypatch.setenv("XLA_FLAGS", flags)
    compile_entry(compiler_context, entry)

    # Standalone and combined callers use the same policy for each executable.
    assert compiler_context.selected.compiler_options == (
        None if entry == "catalogue" else expected
    )
    assert compiler_context.catalogue.compiler_options == (
        None if entry == "selected" else expected
    )


@pytest.mark.parametrize("entry", ("selected", "catalogue", "combined"))
def test_compilation_preserves_previously_disabled_collection(compiler_context, entry):
    """Respect caller-owned disabled collection without forcing a cleanup sweep.

    Args:
        compiler_context: Observable compiler dependencies and real metrics.
        entry: Public compiler entry point under measurement.
    """
    # An enclosing application retains complete ownership of disabled collection.
    context = compiler_context
    context.collector.enabled = False
    compile_entry(context, entry)
    assert not context.collector.enabled
    assert not {"disable", "enable", "collect"}.intersection(
        event[0] for event in context.events
    )


@pytest.mark.parametrize(
    ("entry", "backend"),
    (("selected", "selected"), ("catalogue", "catalogue"),
     ("combined", "selected"), ("combined", "catalogue")),
)
def test_compiler_failure_still_collects_and_restores_policy(
    compiler_context, entry, backend,
):
    """Clean up after backend failure while preserving its original exception.

    Args:
        compiler_context: Observable compiler dependencies and real metrics.
        entry: Public compiler entry point whose backend fails.
        backend: Selected or catalogue operation raising the original failure.
    """
    # A failed worker must finish before the combined scope restores policy.
    context = compiler_context
    failure = RuntimeError("backend failed")
    getattr(context, backend).failure = failure
    with pytest.raises(RuntimeError) as caught:
        compile_entry(context, entry)
    assert caught.value is failure
    labels = [event[0] for event in context.events]
    assert labels.count("collect") == 1
    assert labels[-2:] == ["collect", "enable"]
    assert context.collector.enabled


@pytest.mark.parametrize("entry", ("selected", "catalogue", "combined"))
def test_collection_failure_still_restores_policy(compiler_context, entry):
    """Restore automatic collection even when the final cleanup itself fails.

    Args:
        compiler_context: Observable compiler dependencies and real metrics.
        entry: Public compiler entry point with failing cleanup.
    """
    # Cleanup failure cannot leave automatic collection disabled in later gameplay.
    context = compiler_context
    failure = RuntimeError("cleanup failed")
    context.collector.failure = failure
    with pytest.raises(RuntimeError) as caught:
        compile_entry(context, entry)
    assert caught.value is failure
    assert context.events[-2:] == [("collect",), ("enable",)]
    assert context.collector.enabled
