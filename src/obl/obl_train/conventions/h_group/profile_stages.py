"""Profiling-only composition of the canonical full-diagnostic stages."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .profile_instrumentation import (
    DeviceMeasurementRecorder,
    HSMProfileCounter,
    HSMProfileStageName,
    ProfiledFullDiagnosticDeviceResult,
)

_PROGRAM_TABLE_NAMES = (
    "decisions",
    "guards",
    "knowledge_frames",
    "identity_restrictions",
    "knowledge_queries",
    "cardinalities",
    "focused_interpretations",
    "play_connections",
    "play_prerequisites",
    "witnesses",
    "obligations",
    "progress",
    "action_licenses",
    "sources",
    "evidence_availability",
    "provenance",
    "output_contributions",
)


def _profile_exact_solver(program: Any, *, frame_id: Any) -> Any:
    """Run the final correlated solve through real profile-only stage scopes."""

    from .solver import (
        CompiledFullDiagnosticProgram,
        propagate_and_canonicalize_full_diagnostic,
        slice_full_diagnostic_program,
        solve_full_diagnostic_exact,
    )

    compiled = CompiledFullDiagnosticProgram(program=program, frame_id=frame_id)
    with jax.named_scope(HSMProfileStageName.BACKWARDS_SLICING.value):
        sliced = slice_full_diagnostic_program(compiled)
    with jax.named_scope(HSMProfileStageName.PROPAGATION_CANONICALIZATION.value):
        root = propagate_and_canonicalize_full_diagnostic(sliced)
    with jax.named_scope(HSMProfileStageName.EXACT_SOLVING.value):
        return solve_full_diagnostic_exact(root)


def _profile_multi_root_solver(*args: Any, **kwargs: Any) -> Any:
    """Run every real Mistaken Action fixed-point solve in the exact scope."""

    from .solver import solve_exact_multi_root

    with jax.named_scope(HSMProfileStageName.EXACT_SOLVING.value):
        return solve_exact_multi_root(*args, **kwargs)


def _record_compiler_rows(
    recorder: DeviceMeasurementRecorder,
    program: Any,
) -> DeviceMeasurementRecorder:
    """Record compiler-owned row counts from the actual emitted tables."""

    emitted = jnp.asarray(0, dtype=jnp.uint32)
    retained = jnp.asarray(0, dtype=jnp.uint32)
    for name in _PROGRAM_TABLE_NAMES:
        table = getattr(program, name)
        emitted += table.count.astype(jnp.uint32)
        retained += jnp.sum(table.valid, dtype=jnp.uint32)
    recorder = recorder.add(HSMProfileCounter.COMPILER_ROWS_EMITTED, emitted)
    return recorder.add(HSMProfileCounter.COMPILER_ROWS_RETAINED, retained)


def _record_projected_work(
    recorder: DeviceMeasurementRecorder,
    computation: Any,
) -> DeviceMeasurementRecorder:
    """Record only work and capacities published by the canonical result."""

    result = computation.result
    capacities = result.capacity_diagnostics
    diagnoses = computation.diagnoses
    diagnosis_count = diagnoses.count.astype(jnp.uint32)
    recorder = recorder.add(HSMProfileCounter.RETAINED_DIAGNOSES, diagnosis_count)
    recorder = recorder.add(
        HSMProfileCounter.MISTAKEN_ACTIONS,
        result.mistaken_actions.count.astype(jnp.uint32),
    )
    recorder = recorder.add(
        HSMProfileCounter.CORRECTNESS_CAPACITY_PRESSURE,
        (~capacities.within_proven_capacity | computation.capacity_exceeded).astype(
            jnp.uint32
        ),
    )
    recorder = recorder.add(
        HSMProfileCounter.TRANSITION_CAPACITY,
        capacities.transition_capacity.astype(jnp.uint32),
    )
    recorder = recorder.add(
        HSMProfileCounter.CARD_CAPACITY,
        capacities.card_capacity.astype(jnp.uint32),
    )
    recorder = recorder.add(
        HSMProfileCounter.CONNECTION_CAPACITY,
        capacities.connection_capacity.astype(jnp.uint32),
    )
    recorder = recorder.add(
        HSMProfileCounter.OBLIGATION_CAPACITY,
        capacities.obligation_capacity.astype(jnp.uint32),
    )
    # The canonical executable intentionally compiles with no optional merge
    # cache. Reporting zero would imply an enabled cache with no activity.
    recorder = recorder.disable(HSMProfileCounter.CACHE_HITS)
    recorder = recorder.disable(HSMProfileCounter.CACHE_MISSES)
    recorder = recorder.disable(HSMProfileCounter.CACHE_FALLBACKS)
    return recorder


class CanonicalFullDiagnosticProfileStages:
    """Profile-only composition over corrected #162's canonical operations.

    The ordinary FULL and SELECTED entry points are not parameterized with a
    recorder. This adapter is compiled independently and observes only values
    emitted by the real compiler and canonical full-diagnostic result. Work
    unavailable from that contract remains unavailable instead of being
    inferred from capacities or wall-clock time.
    """

    def evaluate(
        self,
        archive: Any,
        request: Any,
        recorder: DeviceMeasurementRecorder,
        *,
        detail: bool,
    ) -> ProfiledFullDiagnosticDeviceResult:
        """Run the real canonical full-diagnostic path once."""

        del detail
        from .archive import project_observer_replay
        from .compiler import (
            compile_chronological_knowledge,
            compile_multi_root_semantics,
            compiled_program_invariant_defect,
            project_compiled_full_diagnostic,
        )
        from .contract import FullDiagnosticMode, HSMInvariantDefect
        from .outcomes import (
            full_diagnostic_outcome,
            structural_preflight_failure_outcome,
        )
        from .program import CompiledProgramInvariantDefect

        with jax.named_scope("hsm_evaluation"):
            with jax.named_scope(HSMProfileStageName.REQUEST_ARCHIVE_PROJECTION.value):
                projection = project_observer_replay(archive, request)
            with jax.named_scope(HSMProfileStageName.SEMANTIC_COMPILATION.value):
                compilation = compile_chronological_knowledge(projection, request)
                multi_root = compile_multi_root_semantics(
                    projection,
                    compilation,
                    request,
                )
                recorder = _record_compiler_rows(recorder, multi_root.program)
            program_defect = compiled_program_invariant_defect(multi_root)
            program_valid = program_defect == int(CompiledProgramInvariantDefect.VALID)
            published_defect = jnp.where(
                program_defect
                == int(CompiledProgramInvariantDefect.QUERY_DEPENDENCY_CYCLE),
                int(HSMInvariantDefect.QUERY_DEPENDENCY_CYCLE),
                int(HSMInvariantDefect.MALFORMED_COMPILED_STRUCTURE),
            ).astype(jnp.uint8)

            def project_valid(_: None) -> ProfiledFullDiagnosticDeviceResult:
                computation = project_compiled_full_diagnostic(
                    projection,
                    request,
                    compilation,
                    multi_root,
                    exact_solver=_profile_exact_solver,
                    multi_root_solver=_profile_multi_root_solver,
                )
                measured = _record_projected_work(recorder, computation)
                outcome = full_diagnostic_outcome(computation, request)
                return ProfiledFullDiagnosticDeviceResult(
                    outcome=outcome,
                    recorder=measured,
                )

            def reject_compilation(_: None) -> ProfiledFullDiagnosticDeviceResult:
                outcome = structural_preflight_failure_outcome(
                    generation_id=archive.generation_id,
                    request=request,
                    output_mode=FullDiagnosticMode(),
                    selected_action_id=None,
                    defect=published_defect,
                    topology_id=archive.num_players,
                )
                return ProfiledFullDiagnosticDeviceResult(
                    outcome=outcome,
                    recorder=recorder,
                )

            return jax.lax.cond(
                program_valid,
                project_valid,
                reject_compilation,
                operand=None,
            )
