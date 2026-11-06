"""Measure canonical complete games and compare independent before/after runs."""

import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import shlex
import statistics
import time
import uuid

from . import TERMINAL_EXTENSIONS


TURN_KEYS = ("seed", "turn", "action", "protected", "follows", "violations",
             "unresolved", "capacity_overflow")
COUNTER_KEYS = ("seed", "terminal", "score", "turn", "life_tokens", "clue_tokens")


def summarize(rows):
    """Summarize complete-turn samples without dropping outliers.

    Args:
        rows: Per-turn elapsed seconds and replay identifiers.

    Returns:
        Count, total, mean, median, minimum and raw maximum seconds.
    """
    # Every selected turn contributes, including terminal extensions and pauses.
    values = [row["seconds"] for row in rows]
    return dict(turns=len(values), total_seconds=sum(values), mean_seconds=statistics.mean(values),
                median_seconds=statistics.median(values), min_seconds=min(values),
                max_seconds=max(values))


def compile_operations():
    """Compile canonical public operations before warmed timing.

    Returns:
        Compiled Operations and separate compilation and array measurements.
    """
    import jax
    import jax.numpy as jnp
    from rl.hsm_profiler import compiler_configuration
    from .cold import compile_operation, prepare_inputs
    from . import metrics

    # All three public compilations stay outside complete-turn timing windows.
    functions, before, after, legal = prepare_inputs()
    options = compiler_configuration.hsm_compiler_options()
    initialize, initial_report = compile_operation(functions.initialize, (before,), options)
    state = jax.block_until_ready(initialize(before))
    args = (state, before, after, jnp.asarray([28], jnp.int32),
            jnp.asarray([True]), jnp.asarray([False]))
    selected, selected_report = compile_operation(functions.selected, args, options)
    inspection, inspection_report = compile_operation(functions.inspection,
                                                       (state, before, legal), options)
    jax.block_until_ready(inspection(state, before, legal))
    report = dict(initialize=initial_report, selected_update=selected_report,
                  inspection=inspection_report, compiler_options=options,
                  initial_tracker_arrays=metrics.array_storage(state))
    return functions._replace(initialize=initialize, selected=selected,
                               inspection=inspection), report


def terminal_summary(authority, seed, rows):
    """Require the public trajectory to finish the genuine game.

    Args:
        authority: Actual final JAXMARL state.
        seed: Public replay seed.
        rows: Complete measured or warmup rows for this game.

    Returns:
        Terminal public counters and the complete-turn timing summary.
    """
    # A truncated prefix cannot supply complete-game timing evidence.
    if not bool(authority.terminal):
        raise AssertionError(f"Fixed terminal extension did not finish seed {seed}")
    return dict(seed=seed, terminal=True, score=int(authority.score),
                turn=int(authority.turn), life_tokens=int(authority.life_tokens.sum()),
                clue_tokens=int(authority.info_tokens.sum()), **summarize(rows))


def run_jax(runtime, histories):
    """Time canonical selected updates from ready boundary to ready boundary.

    Args:
        runtime: Real environment driver with compiled public HSM operations.
        histories: Public seeds and complete action trajectories.

    Returns:
        Raw complete-turn timings, verdicts and terminal public counters.
    """
    # Reset, status conversion and reporting remain outside the timed operation.
    rows, games = [], []
    for history in histories:
        runtime.reset(history["seed"])
        current = []
        for turn, action in enumerate(history["actions"]):
            started = time.perf_counter()
            result = runtime.advance(action)
            elapsed = time.perf_counter() - started
            if bool(result.unresolved[0]) or bool(result.capacity_overflow[0]):
                raise AssertionError((history["seed"], turn, "incomplete public HSM update"))
            current.append(dict(seed=history["seed"], turn=turn, action=action,
                protected=turn < history["protected"], seconds=elapsed,
                follows=bool(result.follows[0]), violations=bool(result.violations[0]),
                unresolved=False, capacity_overflow=False))
        games.append(terminal_summary(runtime.driver.authority, history["seed"], current))
        rows.extend(current)
        print(json.dumps(dict(runtime="h_group", game=games[-1])), flush=True)
    return dict(rows=rows, games=games, summary=summarize(rows))


def _complete_report(executable, compilation, backend, histories):
    """Record provenance before warming or measuring the canonical runtime.

    Args:
        executable: Compiled public operations and their source directory.
        compilation: Separate compiler, execution-buffer and retained-array evidence.
        backend: Separate backend initialization timing and memory evidence.
        histories: Complete public selected actions shared by warmup and measurement.

    Returns:
        An explicitly incomplete report identifying this fresh process.
    """
    import psutil
    from . import metrics

    # PID plus process creation time distinguishes independently started processes.
    turns = sum(len(history["actions"]) for history in histories)
    return dict(mode="complete", implementation="h_group", completed_phase="prepared",
        run_id=str(uuid.uuid4()), process_created_at=psutil.Process().create_time(),
        machine=dict(host=platform.node(), **metrics.machine_description()),
        backend_initialization=backend, preparation=compilation, summary={},
        source_fingerprints=metrics.source_fingerprints(executable.directory),
        benchmark_source_fingerprints=metrics.source_fingerprints(Path(__file__).parent),
        histories=histories, settings=dict(num_players=5, complete_turns=turns, warmup_turns=turns,
            timing_scope="ready_boundary_to_ready_boundary",
            compiler_options=compilation["compiler_options"]),
        notes=[f"All {turns} actions are public inputs; no recorded semantic answers enter the tracker.",
            "One fresh process warms all three complete games, then measures them once.",
            "Each turn includes the verdict, all observers, authority advancement and next facts.",
            "Initialization, inspection, reporting and memory traversal are outside turn timing.",
            "Raw maxima include every observation; no outlier is trimmed."])


def run_complete(destination):
    """Warm every declared turn, then measure one canonical complete-game run.

    Args:
        destination: Incrementally written JSON evidence artifact.

    Returns:
        Raw warmup and measured results with compiler, memory and process evidence.
    """
    import jax
    from . import metrics
    from .runtime import JaxRuntime, public_histories

    # The command starts a fresh process and disables persistent caching first.
    histories = public_histories()
    _, backend = metrics.measure(jax.devices)
    executable, compilation = compile_operations()
    runtime = JaxRuntime(executable)
    report = _complete_report(executable, compilation, backend, histories)
    metrics.write_report(destination, report)
    report["warmup"] = run_jax(runtime, histories)
    report["environment_specializations_after_warmup"] = runtime.driver.step._cache_size()
    report["completed_phase"] = "warmup"
    metrics.write_report(destination, report)
    gc.collect()
    report["measured"] = run_jax(runtime, histories)
    report["summary"] = report["measured"]["summary"]
    report["environment_specializations_after_measurement"] = runtime.driver.step._cache_size()
    report["final_tracker_arrays"] = metrics.array_storage(runtime.state)
    report["process_peak_rss_bytes"] = metrics.process_peak_rss()
    report["completed_phase"] = "complete"
    _validate_report(report)
    metrics.write_report(destination, report)
    return report


def _positive_number(value, label):
    """Reject missing, nonfinite and nonpositive numerical evidence.

    Args:
        value: Reported scalar timing or process creation timestamp.
        label: Diagnostic field name.
    """
    # Booleans must not become apparently valid one-second timing samples.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a positive finite number")


def _check_summary(actual, rows):
    """Require published aggregates to describe every raw observation.

    Args:
        actual: Published timing summary, possibly alongside terminal counters.
        rows: Untrimmed raw complete-turn observations.
    """
    # Ratios are derived again from raw rows rather than trusting reported means.
    expected = summarize(rows)
    for name, value in expected.items():
        observed = actual[name]
        _positive_number(observed, name)
        if not math.isclose(observed, value, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Reported {name} does not match raw timings")


def _check_fingerprints(fingerprints):
    """Require explicit source hashes for implementation and benchmark evidence.

    Args:
        fingerprints: Relative source filenames and SHA-256 hashes.
    """
    if not isinstance(fingerprints, dict) or not fingerprints:
        raise ValueError("Source fingerprints must identify the measured source")
    for name, digest in fingerprints.items():
        if not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("Source fingerprints must contain SHA-256 hashes")
        if any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("Source fingerprints must contain SHA-256 hashes")


def _check_header(report):
    """Require a completed canonical run and fresh-process provenance.

    Args:
        report: Loaded complete-game report.
    """
    if (report["mode"], report["implementation"], report["completed_phase"]) != (
            "complete", "h_group", "complete"):
        raise ValueError("Comparison requires completed canonical complete-game reports")
    machine = report["machine"]
    if not isinstance(machine["host"], str) or not machine["host"]:
        raise ValueError("Reports must identify their host")
    if machine["persistent_compilation_cache_enabled"] is not False:
        raise ValueError("Persistent compilation caching must be disabled")
    if type(machine["pid"]) is not int or machine["pid"] <= 0:
        raise ValueError("Reports must identify their process")
    if not isinstance(report["run_id"], str) or not report["run_id"]:
        raise ValueError("Reports must identify independent runs")
    _positive_number(report["process_created_at"], "process_created_at")
    _check_fingerprints(report["source_fingerprints"])
    _check_fingerprints(report["benchmark_source_fingerprints"])


def _check_compiler_options(report):
    """Require executable options or a supported explicit environment runtime.

    Args:
        report: Complete benchmark report with recorded compiler settings.

    Returns:
        None. Valid settings leave the report unchanged.

    Raises:
        ValueError: Options are malformed, inconsistent, or lack a runtime choice.
    """
    # The compiler policy returns None when XLA_FLAGS owns the runtime choice.
    options = report["settings"]["compiler_options"]
    preparation = report["preparation"]
    if "compiler_options" in preparation and preparation["compiler_options"] != options:
        raise ValueError("Recorded compiler options differ from preparation")
    if isinstance(options, dict):
        return
    if options is not None:
        raise ValueError("Reports must record compiler options")
    flags = report["machine"].get("xla_flags")
    if not isinstance(flags, str):
        raise ValueError("Inherited compiler options require explicit runtime flags")

    # Parse whole shell tokens so a quoted path cannot impersonate a flag.
    try:
        tokens = shlex.split(flags)
    except ValueError as error:
        raise ValueError("Inherited compiler options have malformed runtime flags") from error
    runtime = [token for token in tokens
               if token.partition("=")[0] == "--xla_cpu_use_thunk_runtime"]
    supported = {"--xla_cpu_use_thunk_runtime=false", "--xla_cpu_use_thunk_runtime=true"}
    if not runtime or any(token not in supported for token in runtime):
        raise ValueError("Inherited compiler options require a supported explicit runtime")


def _check_workload(report):
    """Require complete declared public histories and the original timing scope.

    Args:
        report: Completed canonical report with public history and settings.

    Returns:
        None. Valid workload evidence leaves the report unchanged.

    Raises:
        ValueError: Settings or histories do not describe the required workload.
    """
    # The saved histories own the count. Both phases must include every move,
    # and comparison separately requires identical histories between revisions.
    settings = report["settings"]
    histories = report["histories"]
    turns = sum(len(history["actions"]) for history in histories)
    required = dict(num_players=5, complete_turns=turns, warmup_turns=turns,
                    timing_scope="ready_boundary_to_ready_boundary")
    if any(settings[name] != value for name, value in required.items()):
        raise ValueError("Reports require five players and every declared warmed complete turn")
    _check_compiler_options(report)
    if len(histories) != 3 or [row["seed"] for row in histories] != [0, 1, 2]:
        raise ValueError("Reports require complete public histories for seeds 0, 1 and 2")
    for history, extension in zip(histories, TERMINAL_EXTENSIONS, strict=True):
        actions = history["actions"]
        protected = len(actions) - len(extension)
        if (protected < 1 or history["protected"] != protected
                or tuple(actions[protected:]) != extension):
            raise ValueError("Public histories must include their fixed terminal extensions")
        if any(type(action) is not int or action < 0 for action in actions):
            raise ValueError("Public histories require nonnegative integer action IDs")


def _check_rows(rows, history):
    """Validate raw per-turn histories, statuses and unfiltered durations.

    Args:
        rows: Ordered observations for one completed game.
        history: Declared seed and public selected action sequence.
    """
    for turn, (row, action) in enumerate(zip(rows, history["actions"], strict=True)):
        expected = (history["seed"], turn, action, turn < history["protected"])
        if tuple(row[name] for name in TURN_KEYS[:4]) != expected:
            raise ValueError("Raw rows do not match the declared public history")
        flags = [row[name] for name in TURN_KEYS[3:]]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("Public statuses and protected flags must be Boolean")
        if row["unresolved"] or row["capacity_overflow"]:
            raise ValueError("Incomplete HSM updates cannot supply acceptance evidence")
        if row["follows"] and row["violations"]:
            raise ValueError("A public update cannot both follow and violate conventions")
        _positive_number(row["seconds"], "complete-turn seconds")


def _check_result(result, histories):
    """Require raw complete-game rows and real terminal public counters.

    Args:
        result: Full warmup or measured run result.
        histories: The three public workloads declared by the report.
    """
    # Every declared action needs a raw sample, and every game must really end.
    rows, games = result["rows"], result["games"]
    turns = sum(len(history["actions"]) for history in histories)
    if len(rows) != turns or len(games) != 3:
        raise ValueError("Every warmup and measured run must complete all three declared games")
    offset = 0
    for game, history in zip(games, histories, strict=True):
        turns = len(history["actions"])
        current = rows[offset:offset + turns]
        _check_rows(current, history)
        if game["terminal"] is not True or game["seed"] != history["seed"] or game["turn"] != turns:
            raise ValueError("Terminal counters must describe the complete public game")
        for name in ("score", "turn", "life_tokens", "clue_tokens"):
            if type(game[name]) is not int or game[name] < 0:
                raise ValueError("Terminal public counters must be nonnegative integers")
        _check_summary(game, current)
        offset += turns
    _check_summary(result["summary"], rows)


def _compare_results(before, after):
    """Require identical public statuses and terminal counters outside timing.

    Args:
        before: Independently executed earlier canonical result.
        after: Independently executed later canonical result.
    """
    for left, right in zip(before["rows"], after["rows"], strict=True):
        if any(left[name] != right[name] for name in TURN_KEYS):
            raise ValueError("Public history or HSM statuses differ between runs")
    for left, right in zip(before["games"], after["games"], strict=True):
        if any(left[name] != right[name] for name in COUNTER_KEYS):
            raise ValueError("Real environment terminal counters differ between runs")


def _validate_report(report):
    """Reject partial or internally inconsistent benchmark evidence.

    Args:
        report: Loaded complete-game evidence from one process.
    """
    # Missing or malformed fields fail as report errors, before any ratio exists.
    try:
        _check_header(report)
        _check_workload(report)
        for name in ("warmup", "measured"):
            _check_result(report[name], report["histories"])
        _check_summary(report["summary"], report["measured"]["rows"])
        _compare_results(report["warmup"], report["measured"])
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(f"Malformed complete-game report: {error}") from error


def _load_reports(before, after):
    """Read exactly five independent reports for each canonical revision.

    Args:
        before: Five earlier report paths in corresponding pair order.
        after: Five later report paths in corresponding pair order.

    Returns:
        Loaded report records with artifact paths and content fingerprints.
    """
    if len(before) != 5 or len(after) != 5:
        raise ValueError("Acceptance requires exactly five corresponding before/after pairs")
    paths = [Path(path).resolve() for path in (*before, *after)]
    if len(set(paths)) != 10:
        raise ValueError("Acceptance requires distinct report paths from independent processes")
    records, runs, processes = [], set(), set()
    for path in paths:
        content = path.read_bytes()
        report = json.loads(content)
        _validate_report(report)
        machine = report["machine"]
        process = (machine["host"], machine["pid"], report["process_created_at"])
        if report["run_id"] in runs or process in processes:
            raise ValueError("Reused run or process identity cannot count as independent evidence")
        runs.add(report["run_id"])
        processes.add(process)
        records.append(dict(path=str(path), sha256=hashlib.sha256(content).hexdigest(), report=report))
    return records[:5], records[5:]


def _check_comparability(before, after):
    """Require identical hosts, measurement settings and public workloads.

    Args:
        before: Five independent earlier report records.
        after: Five independent later report records.
    """
    first = before[0]["report"]
    host = {name: value for name, value in first["machine"].items() if name != "pid"}
    for record in (*before, *after):
        report = record["report"]
        actual = {name: value for name, value in report["machine"].items() if name != "pid"}
        if actual != host:
            raise ValueError("Before/after reports must use the same host and runtime libraries")
        for name in ("settings", "histories", "benchmark_source_fingerprints"):
            if report[name] != first[name]:
                raise ValueError(f"Before/after reports have different {name}")
    for group in (before, after):
        source = group[0]["report"]["source_fingerprints"]
        if any(record["report"]["source_fingerprints"] != source for record in group):
            raise ValueError("Each five-run revision must use the same implementation source")


def compare_pair(before, after):
    """Compare corresponding canonical runs and recompute their slowdown ratios.

    Args:
        before: Validated earlier complete-game report.
        after: Validated later complete-game report.

    Returns:
        Mean and raw maximum after/before latency ratios.
    """
    _compare_results(before["measured"], after["measured"])
    left = summarize(before["measured"]["rows"])
    right = summarize(after["measured"]["rows"])
    return dict(mean_ratio=right["mean_seconds"] / left["mean_seconds"],
                maximum_ratio=right["max_seconds"] / left["max_seconds"])


def pair_summary(pairs):
    """Apply the declared paired gates while retaining every raw maximum.

    Args:
        pairs: Five validated corresponding before/after report records.

    Returns:
        Median paired ratios, raw maxima and explicit acceptance status.
    """
    # Pairwise ratios reduce run-order noise while retaining every raw outlier.
    mean_ratio = statistics.median(pair["ratios"]["mean_ratio"] for pair in pairs)
    max_ratio = statistics.median(pair["ratios"]["maximum_ratio"] for pair in pairs)
    turns = len(pairs[0]["before"]["report"]["measured"]["rows"])
    return dict(pairs=len(pairs), turns_per_run=turns, median_paired_mean_ratio=mean_ratio,
        median_paired_maximum_ratio=max_ratio,
        before_raw_observed_maximum_seconds=max(
            row["seconds"] for pair in pairs for row in pair["before"]["report"]["measured"]["rows"]),
        after_raw_observed_maximum_seconds=max(
            row["seconds"] for pair in pairs for row in pair["after"]["report"]["measured"]["rows"]),
        performance_gate_passed=len(pairs) == 5 and mean_ratio <= 1.05 and max_ratio <= 1.10)


def run(before, after, destination):
    """Compare five fresh-process canonical report pairs without importing JAX.

    Args:
        before: Five earlier JSON report paths in corresponding pair order.
        after: Five later JSON report paths in corresponding pair order.
        destination: Complete comparison artifact, including all input evidence.

    Returns:
        Validated pair ratios, untrimmed raw evidence and acceptance summary.

    Raises:
        ValueError: Evidence is incomplete, reused, inconsistent or incomparable.
    """
    destination = Path(destination)
    pending = destination.with_suffix(destination.suffix + ".pending")
    inputs = {Path(path).resolve() for path in (*before, *after)}
    if {destination.resolve(), pending.resolve()} & inputs:
        raise ValueError("Comparison output must preserve all independent input reports")
    before, after = _load_reports(before, after)
    _check_comparability(before, after)
    pairs = [dict(index=index, before=left, after=right,
                  ratios=compare_pair(left["report"], right["report"]))
             for index, (left, right) in enumerate(zip(before, after, strict=True))]
    report = dict(mode="paired", implementation="h_group", pairs=pairs,
                  summary=pair_summary(pairs))
    # Host comparison never initializes a numerical backend or modifies its inputs.
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(destination)
    return report
