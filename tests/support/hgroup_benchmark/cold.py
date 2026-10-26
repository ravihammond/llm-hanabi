"""Measure each public operation's trace, lowering and backend compilation."""

import json

import jax
import jax.numpy as jnp

from rl.hsm_profiler import compiler_configuration
from . import metrics


def compile_operation(operation, inputs, options):
    """Compile one untouched public signature with three separately timed phases.

    Args:
        operation: Uncalled jitted public operation.
        inputs: Fully staged positional arguments.
        options: Canonical HSM backend compiler options.

    Returns:
        Compiled executable and timing, compiler RSS and execution-buffer report.
    """
    # Trace builds JAXPR, lower builds backend IR, and compile produces machine code.
    jax.block_until_ready(inputs)
    traced, trace = metrics.measure(lambda: operation.trace(*inputs))
    lowered, lower = metrics.measure(traced.lower)
    compiled, backend = metrics.measure(lambda: lowered.compile(options))
    seconds = sum(phase["seconds"] for phase in (trace, lower, backend))
    report = dict(trace=trace, lower=lower, backend_compile=backend,
                  trace_lower_compile_seconds=seconds,
                  executable_memory=metrics.executable_memory(compiled))
    return compiled, report


def record_operation(name, operation, inputs, options, destination, report):
    """Persist one compilation before executing its output dependency.

    Args:
        name: Human-readable public operation name.
        operation: Uncalled jitted operation.
        inputs: Staged actual inputs.
        options: Canonical backend overrides.
        destination: JSON evidence path.
        report: Mutable driver-only report collected so far.

    Returns:
        Compiled operation and its synchronized first output.
    """
    # Partial evidence remains available if a later compilation exhausts resources.
    compiled, measured = compile_operation(operation, inputs, options)
    report["operations"][name] = measured
    metrics.write_report(destination, report)
    output, execution = metrics.measure(lambda: jax.block_until_ready(compiled(*inputs)))
    measured["first_execution"] = execution
    metrics.write_report(destination, report)
    print(json.dumps(dict(operation=name, compile_seconds=measured["trace_lower_compile_seconds"],
                          first_execution_seconds=execution["seconds"])), flush=True)
    return compiled, output


def prepare_inputs():
    """Prepare an actual reset and legal clue transition without HSM execution.

    Returns:
        Public jitted operations, genuine before/after authorities and legal mask.
    """
    from .runtime import AuthorityDriver, batch_authority, operations

    # A real opening clue exercises the selected executable's full branch graph.
    driver = AuthorityDriver(seed=0)
    before = batch_authority(driver.authority)
    legal = driver.legal_mask()[None]
    after = batch_authority(driver.advance(28))
    return operations(), before, after, legal


def run(destination):
    """Measure cold single-game compilation and publish actual memory evidence.

    Args:
        destination: JSON report path, updated after every completed phase.

    Returns:
        Complete cold measurements and the under-forty-second gate result.
    """
    # Backend startup precedes environment setup and all HSM import-side work.
    _, backend = metrics.measure(jax.devices)
    options = compiler_configuration.hsm_compiler_options()
    report = dict(mode="cold", summary={}, backend_initialization=backend,
                  machine=metrics.machine_description(), compiler_options=options,
                  implementation="h_group", operations={})
    metrics.write_report(destination, report)
    prepared, setup = metrics.measure(prepare_inputs)
    operations, before, after, legal = prepared
    report["environment_and_input_setup"] = setup
    report["source_fingerprints"] = metrics.source_fingerprints(operations.directory)
    _, state = record_operation("initialize", operations.initialize, (before,),
                                 options, destination, report)
    report["persistent_tracker_arrays"] = metrics.array_storage(state)
    selected = (state, before, after, jnp.asarray([28], jnp.int32),
                jnp.asarray([True]), jnp.asarray([False]))
    _, updated = record_operation("selected_update", operations.selected, selected,
                                   options, destination, report)
    _, inspected = record_operation("inspection", operations.inspection,
                                     (state, before, legal), options, destination, report)
    report["inspection_output_arrays"] = metrics.array_storage(inspected)
    report["updated_tracker_arrays"] = metrics.array_storage(updated.next_state)
    total = sum(row["trace_lower_compile_seconds"] for row in report["operations"].values())
    report["summary"] = dict(hsm_compile_seconds=total, cold_gate_under_40_seconds=total < 40,
                            process_peak_rss_bytes=metrics.process_peak_rss())
    report["notes"] = ["Fresh process required; persistent compilation caching is disabled.",
        "The gate sums tracing, lowering and compilation for the three HSM operations.",
        "Backend initialization and actual environment/input setup are reported separately.",
        "RSS includes resident libraries, prior executables and sampler overhead.",
        "Sampled compiler RSS differences are not exact native compiler allocations."]
    metrics.write_report(destination, report)
    return report
