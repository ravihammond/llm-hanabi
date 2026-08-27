"""Compare the dense and private streaming final fold at one late turn."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp

from late_breakdown import _prepare_target, diagnose, integrated


_HERE = Path(__file__).resolve().parent
_STREAMING = diagnose._load(
    diagnose._ROOT / "candidates" / "final-streaming-classifier" / "streaming_classifier.py",
    "private_final_streaming_probe",
)


def _stream(plan, context, frame_id, selected_action_id, capacity_fit):
    """Use reviewed streaming algebra behind one trusted internal seam."""

    classifier = integrated.historical.adapter.selected_classifier
    enabled, semantic_valid = classifier._license_semantic_gate(
        plan, frame_id, selected_action_id
    )
    gates = _STREAMING._LicenseGates(enabled, semantic_valid)
    program = _STREAMING._compile_fast_program(plan, context, gates)
    valid = (
        context.valid_input
        & classifier._context_is_canonical(context)
        & (context.frame_id == frame_id)
        & capacity_fit
        & program.valid_input
    )

    def classify(_):
        def physical(__):
            return jax.lax.cond(
                program.scan_cost <= _STREAMING._AXIS_SCAN_COST_LIMIT,
                lambda ___: _STREAMING._axis_stream_fold(
                    program, context, valid
                ),
                lambda ___: _STREAMING._pair_fold(program, context, valid),
                None,
            )

        return jax.lax.cond(
            program.rectangle_count == 0,
            lambda __: _STREAMING._scalar_fold(program, context, valid),
            physical,
            None,
        )

    return jax.lax.cond(
        valid, classify, lambda _: _STREAMING._invalid_fold(), None
    )


def _same(dense, stream):
    """Compare every semantic field shared by the two fold schemas."""

    return jnp.asarray(
        (
            jnp.array_equal(dense.valid_input, stream.valid_input),
            jnp.array_equal(dense.satisfiable, stream.satisfiable),
            jnp.array_equal(
                dense.universal_rule_violation,
                stream.universal_rule_violation,
            ),
            jnp.array_equal(dense.final_follow, stream.final_follow),
            jnp.array_equal(dense.final_violation, stream.final_violation),
            jnp.array_equal(
                dense.universal_final_violation,
                stream.universal_final_violation,
            ),
        ),
        dtype=jnp.bool_,
    )


def main() -> None:
    """Build the late selected plan, compare outputs, and time both folds."""

    request, boundary, state, action = _prepare_target()
    chronology = diagnose._sync(
        jax.jit(diagnose._chronology)(boundary, request, state)
    )
    atomic = diagnose._sync(
        jax.jit(diagnose._atomic)(boundary, request, chronology)
    )
    mistaken = diagnose._sync(
        jax.jit(diagnose._mistaken)(request, atomic)
    )
    compact, current_fit = diagnose._sync(
        jax.jit(diagnose._current)(
            boundary,
            request,
            chronology,
            atomic,
            mistaken,
            action,
        )
    )
    frame_id = atomic.context.frame_id
    dense, dense_stats = diagnose._measure(
        "dense_final",
        diagnose._final,
        request,
        atomic,
        compact,
        action,
        current_fit,
    )
    stream, stream_stats = diagnose._measure(
        "private_streaming_final",
        _stream,
        compact,
        atomic.context,
        frame_id,
        action,
        current_fit,
    )
    same = _same(dense, stream)
    payload = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "seed": 2,
        "boundary": 53,
        "semantic_fields_equal": [bool(value) for value in same],
        "stream_rectangle_count": int(stream.rectangle_count),
        "stream_scan_cost": int(stream.scan_cost),
        "stream_backend_id": int(stream.backend_id),
        "stages": [dense_stats, stream_stats],
    }
    path = _HERE / "final-streaming-raw-results.json"
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
