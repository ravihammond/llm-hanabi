"""Check that profiler startup finishes both overlapping compiler operations."""

from types import SimpleNamespace
import threading
import time

import numpy as np

from rl.hsm_profiler import compilation


class PreparedOperation:
    """Model the external compiler while exposing its completion barriers."""

    def __init__(self, name, selected_started, catalogue_started):
        """Retain the operation and synchronization supplied by the test.

        Args:
            name: Selected or catalogue operation name.
            selected_started: Event announcing selected backend compilation.
            catalogue_started: Event announcing catalogue backend compilation.
        """
        # A distinct result lets the caller verify both returned executables.
        self.name = name
        self.selected_started = selected_started
        self.catalogue_started = catalogue_started
        self.result = object()
        self.owner_thread = threading.get_ident()

    def lower(self, *args, **kwargs):
        """Represent the external compiler's ordinary lowering boundary.

        Args:
            *args: Shape examples supplied by the real profiler entry point.
            **kwargs: Optional lowering settings.

        Returns:
            This prepared operation, ready for backend compilation.
        """
        # Lowering stays on the owner; only native compilation may use the worker.
        assert threading.get_ident() == self.owner_thread
        return self

    def compile(self, compiler_options=None):
        """Require the two backend operations to overlap before completing.

        Args:
            compiler_options: Optional external backend settings, irrelevant to timing.

        Returns:
            This operation's unique executable placeholder.
        """
        # Execution policy does not change the compiler's overlap contract.
        del compiler_options
        # Sequential compilation would wait forever without this bounded failure.
        if self.name == "selected":
            self.selected_started.set()
            assert self.catalogue_started.wait(5), "catalogue never overlapped"
        else:
            assert self.selected_started.wait(5), "selected never started"
            self.catalogue_started.set()
        return self.result


def test_boundary_compilation_overlaps_and_returns_both(monkeypatch):
    """Finish both operations before returning, with caller-thread progress.

    Args:
        monkeypatch: Fixture replacing the external JAX compiler boundary.
    """
    # Exercise the real profiler entry point with a deterministic external compiler.
    selected_started, catalogue_started = threading.Event(), threading.Event()
    selected = PreparedOperation("selected", selected_started, catalogue_started)
    catalogue = PreparedOperation("catalogue", selected_started, catalogue_started)
    topology = SimpleNamespace(noop_action_id=30, action_count=31)
    machine = SimpleNamespace(topology=topology, step_selected=object())

    def prepare(operation):
        """Identify each real operation independently of its preparation order.

        Args:
            operation: Selected callable or topology-bound catalogue callable.

        Returns:
            Matching external compiler double.
        """
        # Keep operation identity observable without prescribing a schedule.
        if operation is machine.step_selected:
            return selected
        assert operation.func is compilation._profile_catalogue
        return catalogue

    monkeypatch.setattr(compilation.jax, "jit", prepare)
    state = SimpleNamespace(hand_card_ids=np.zeros((1, 2, 5), dtype=np.int16))
    events = []
    caller = threading.get_ident()

    def report(stage, status):
        """Record progress while enforcing the public callback thread contract.

        Args:
            stage: Operation being prepared.
            status: Running or completed state.
        """
        # Reporting stays on the runtime owner even when backend work overlaps.
        assert threading.get_ident() == caller
        events.append((stage, status))

    result = compilation.compile_boundary(
        machine, state, object(), np.ones((1, 31), dtype=bool),
        clock=time.perf_counter, progress=report,
    )
    assert result.selected is selected.result
    assert result.catalogue is catalogue.result
    assert result.selected_seconds > 0 and result.catalogue_seconds > 0
    for stage in ("selected", "catalogue"):
        assert [status for name, status in events if name == stage] == ["running", "done"]
