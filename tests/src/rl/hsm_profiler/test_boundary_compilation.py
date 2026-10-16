"""Keep compiler workspace local to one completed startup operation at a time."""

import gc
from types import SimpleNamespace
import threading
import time

import numpy as np

from rl.hsm_profiler import compilation
from rl.conventions.h_group import profiler_evidence


def test_initializer_compiles_the_canonical_operation_for_its_authority(monkeypatch):
    """Expose initialization as a separately measured, reusable HSM executable.

    Args:
        monkeypatch: Replace only the external JAX compilation boundary.
    """
    # The initializer must be the real machine operation with its original ABI.
    compile_initialize = compilation.compile_initialize
    machine = SimpleNamespace(initialize=object())
    authority, executable = object(), object()

    def prepare(operation):
        """Accept the machine initializer at the external compiler boundary.

        Args:
            operation: Canonical operation chosen by the production compiler.

        Returns:
            An external lowering operation that checks its authority argument.
        """
        assert operation is machine.initialize
        assert gc.isenabled(), "compilation disabled automatic memory cleanup"

        def lower(example):
            """Preserve the original authority as the initializer's shape example.

            Args:
                example: Authority supplied to the compilation interface.

            Returns:
                External backend compilation producing the reusable executable.
            """
            # No eager initialization may replace this explicit compilation.
            assert example is authority
            return SimpleNamespace(compile=lambda options: executable)

        return SimpleNamespace(lower=lower)

    monkeypatch.setattr(compilation.jax, "jit", prepare)
    assert compile_initialize(machine, authority) is executable


class PreparedOperation:
    """Model the external compiler while exposing its completion barriers."""

    def __init__(self, name, finished):
        """Retain the operation and synchronization supplied by the test.

        Args:
            name: Selected or catalogue operation name.
            finished: Original operation names whose native builds have finished.
        """
        # A distinct result lets the caller verify both returned executables.
        self.name = name
        self.finished = finished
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
        # No next compiler graph may grow beside an unfinished native build.
        assert threading.get_ident() == self.owner_thread
        assert self.finished == ([] if self.name == "selected" else ["selected"])
        assert gc.isenabled(), "compilation disabled automatic memory cleanup"
        return self

    def compile(self, compiler_options=None):
        """Finish this operation before another can begin allocating workspace.

        Args:
            compiler_options: Optional external backend settings, irrelevant to timing.

        Returns:
            This operation's unique executable placeholder.
        """
        # External compiler calls keep ordinary cleanup and one owner thread.
        del compiler_options
        assert threading.get_ident() == self.owner_thread
        assert gc.isenabled(), "compilation disabled automatic memory cleanup"
        self.finished.append(self.name)
        return self.result


def test_boundary_compilation_finishes_each_build_before_preparing_the_next(monkeypatch):
    """Finish both operations before returning, with caller-thread progress.

    Args:
        monkeypatch: Fixture replacing the external JAX compiler boundary.
    """
    # Exercise the real profiler entry point with a deterministic external compiler.
    finished = []
    selected = PreparedOperation("selected", finished)
    catalogue = PreparedOperation("catalogue", finished)
    topology = SimpleNamespace(noop_action_id=30, action_count=31)
    machine = SimpleNamespace(topology=topology, step_selected=object())

    def prepare(operation):
        """Identify each real operation independently of its preparation order.

        Args:
            operation: Selected callable or topology-bound catalogue callable.

        Returns:
            Matching external compiler double.
        """
        # Identify the two public operations at the external compiler boundary.
        if operation is machine.step_selected:
            return selected
        assert operation.func is profiler_evidence.evaluate_catalogue_profiled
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
        # Reporting and compilation stay on the same runtime owner.
        assert threading.get_ident() == caller
        events.append((stage, status))

    result = compilation.compile_boundary(
        machine, state, object(), np.ones((1, 31), dtype=bool),
        clock=time.perf_counter, progress=report,
    )
    assert result.selected is selected.result
    assert result.catalogue is catalogue.result
    assert finished == ["selected", "catalogue"]
    assert result.selected_seconds > 0 and result.catalogue_seconds > 0
    for stage in ("selected", "catalogue"):
        assert [status for name, status in events if name == stage] == ["running", "done"]
