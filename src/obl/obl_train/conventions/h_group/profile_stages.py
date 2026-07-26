"""Profiling-only composition of the canonical full-diagnostic stages."""

from __future__ import annotations

from typing import Any

import jax

from .profile_instrumentation import (
    DeviceMeasurementRecorder,
    HSMProfileStageName,
    ProfiledFullDiagnosticDeviceResult,
)


class CanonicalFullDiagnosticProfileStages:
    """Deep adapter joining six profiling-specialized canonical operations.

    The functions imported inside :meth:`evaluate` are deliberately distinct
    from the ordinary full and selected executables. They share semantic
    kernels with those executables, but thread a device recorder through the
    actual compiler and solver operation sites. Keeping this composition in a
    profiling-only module prevents ordinary callers from constructing recorder
    state or executing collection branches.
    """

    def evaluate(
        self,
        archive: Any,
        request: Any,
        recorder: DeviceMeasurementRecorder,
        *,
        detail: bool,
    ) -> ProfiledFullDiagnosticDeviceResult:
        """Run all canonical stages inside one dispatch and trace hierarchy."""

        # These profiling-specialized entry points are supplied by the repaired
        # canonical compiler/solver. Local imports avoid making recorder types a
        # dependency of ordinary archive module import paths.
        from .archive import profile_project_observer_replay
        from .compiler import (
            profile_compile_full_diagnostic_semantics,
            profile_project_full_diagnostic_result,
        )
        from .solver import (
            profile_propagate_and_canonicalize_full_diagnostic,
            profile_slice_full_diagnostic_program,
            profile_solve_full_diagnostic_exact,
        )

        with jax.named_scope("hsm_evaluation"):
            with jax.named_scope(HSMProfileStageName.REQUEST_ARCHIVE_PROJECTION.value):
                projection, recorder = profile_project_observer_replay(
                    archive,
                    request,
                    recorder,
                    detail=detail,
                )
            with jax.named_scope(HSMProfileStageName.SEMANTIC_COMPILATION.value):
                compiled, recorder = profile_compile_full_diagnostic_semantics(
                    projection,
                    request,
                    recorder,
                    detail=detail,
                )
            with jax.named_scope(HSMProfileStageName.BACKWARDS_SLICING.value):
                sliced, recorder = profile_slice_full_diagnostic_program(
                    compiled.exact_program,
                    recorder,
                    detail=detail,
                )
            with jax.named_scope(
                HSMProfileStageName.PROPAGATION_CANONICALIZATION.value
            ):
                root, recorder = profile_propagate_and_canonicalize_full_diagnostic(
                    sliced,
                    recorder,
                    detail=detail,
                )
            with jax.named_scope(HSMProfileStageName.EXACT_SOLVING.value):
                exact, recorder = profile_solve_full_diagnostic_exact(
                    root,
                    recorder,
                    detail=detail,
                )
            with jax.named_scope(HSMProfileStageName.RESULT_PROJECTION.value):
                outcome, recorder = profile_project_full_diagnostic_result(
                    compiled,
                    exact,
                    request,
                    recorder,
                    detail=detail,
                )
        return ProfiledFullDiagnosticDeviceResult(
            outcome=outcome,
            recorder=recorder,
        )
