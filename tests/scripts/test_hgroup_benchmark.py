"""Check canonical benchmark report comparisons without numerical execution."""

import json
import statistics
import subprocess
import sys

import pytest

from tests.support.hgroup_benchmark import paired


def _summary(rows):
    """Describe fixture timings independently of the report consumer.

    Args:
        rows: Literal complete-turn fixture measurements.

    Returns:
        Timing fields emitted by a complete benchmark run.
    """
    seconds = [row["seconds"] for row in rows]
    return dict(turns=len(rows), total_seconds=sum(seconds),
                mean_seconds=statistics.mean(seconds), median_seconds=statistics.median(seconds),
                min_seconds=min(seconds), max_seconds=max(seconds))


def _result(seconds, turn_counts=(52, 51, 51)):
    """Build three explicitly terminated fixture histories of specified lengths.

    Args:
        seconds: One positive measured duration per public action.
        turn_counts: Independent complete-game action counts for seeds zero to two.

    Returns:
        Complete timing rows, public game counters and their fixture summaries.
    """
    # Each declared game keeps its final extension and every earlier timing row.
    rows, games, offset = [], [], 0
    for seed, (turns, extension) in enumerate(zip(
            turn_counts, ((4,), (4, 4, 4), (0,)), strict=True)):
        protected = turns - len(extension)
        current = [dict(seed=seed, turn=turn,
                        action=28 if turn < protected else extension[turn - protected],
                        protected=turn < protected, seconds=seconds[offset + turn],
                        follows=True, violations=False, unresolved=False, capacity_overflow=False)
                   for turn in range(turns)]
        rows.extend(current)
        games.append(dict(seed=seed, terminal=True, score=20 + seed, turn=turns,
                          life_tokens=0, clue_tokens=3, **_summary(current)))
        offset += turns
    return dict(rows=rows, games=games, summary=_summary(rows))


def _report(index, seconds, *, after=False, turn_counts=(52, 51, 51)):
    """Create an independent process report with fixed host and workload facts.

    Args:
        index: Corresponding pair index.
        seconds: Raw measured complete-turn timings.
        after: Whether this report belongs to the changed canonical source.
        turn_counts: Complete public action counts for the three fixture games.

    Returns:
        A completed report with independent process and source provenance.
    """
    # Warmup and measurement replay the same complete declared histories.
    result = _result(seconds, turn_counts)
    total_turns = sum(turn_counts)
    process = index + (10 if after else 0)
    histories = [dict(seed=game["seed"], protected=game["turn"] - (3 if game["seed"] == 1 else 1),
                      actions=[row["action"] for row in result["rows"] if row["seed"] == game["seed"]])
                 for game in result["games"]]
    return dict(mode="complete", implementation="h_group", completed_phase="complete",
                run_id=f"fixture-process-{process}", process_created_at=1000.0 + process,
                machine=dict(host="fixture-host", pid=100 + process, backend="cpu",
                             persistent_compilation_cache_enabled=False, xla_flags="--fixture"),
                settings=dict(num_players=5, complete_turns=total_turns, warmup_turns=total_turns,
                              timing_scope="ready_boundary_to_ready_boundary", compiler_options={}),
                source_fingerprints={"semantic_model.py": ("b" if after else "a") * 64},
                benchmark_source_fingerprints={"paired.py": "c" * 64},
                histories=histories, warmup=_result([0.1] * total_turns, turn_counts), measured=result,
                summary=result["summary"], preparation={}, final_tracker_arrays={},
                process_peak_rss_bytes=1000)


def _files(tmp_path, *, factors=(1.0, 1.02, 1.04, 1.06, 1.08),
           turn_counts=(52, 51, 51)):
    """Write five corresponding independent before and after process reports.

    Args:
        tmp_path: Test-owned artifact directory.
        factors: Changed-run latency multiplier in corresponding pair order.
        turn_counts: Complete action counts shared by both sides of every pair.

    Returns:
        Separate ordered input path lists accepted by the command interface.
    """
    # Changing a fixture's length changes both revisions, never just one side.
    before, after = [], []
    for index, factor in enumerate(factors):
        duration = 0.2 + index * 0.05
        for changed, paths in ((False, before), (True, after)):
            path = tmp_path / f"{'after' if changed else 'before'}-{index}.json"
            seconds = [duration * (factor if changed else 1)] * sum(turn_counts)
            path.write_text(json.dumps(_report(
                index, seconds, after=changed, turn_counts=turn_counts)))
            paths.append(path)
    return before, after


def test_complete_history_lengths_come_from_the_identical_public_workload(tmp_path):
    """Compare complete games after an approved public prefix changes length.

    Args:
        tmp_path: Test-owned reports from five independent process pairs.
    """
    # This independent fixture varies the middle game's length. Every one of
    # its 153 moves and its complete terminal extension stays on both revisions.
    before, after = _files(tmp_path, turn_counts=(52, 50, 51))
    result = paired.run(before, after, tmp_path / "comparison.json")

    assert result["summary"]["turns_per_run"] == 153
    assert result["summary"]["performance_gate_passed"] is True
    assert result["summary"]["median_paired_mean_ratio"] == pytest.approx(1.04)


def test_complete_comparison_keeps_every_fixed_terminal_extension_move(tmp_path):
    """Retain three terminal plays after seed one's shorter protected prefix.

    Args:
        tmp_path: Test-owned complete reports for the current public workload.
    """
    # The genuine authority needs three final plays for seed one. These fixed
    # public inputs extend its 49 protected moves to a 52-turn completed game.
    before, after = _files(tmp_path, turn_counts=(52, 52, 51))
    result = paired.run(before, after, tmp_path / "comparison.json")
    history = result["pairs"][0]["before"]["report"]["histories"][1]

    assert history["protected"] == 49
    assert history["actions"][49:] == [4, 4, 4]
    assert result["summary"]["turns_per_run"] == 155
    assert result["summary"]["performance_gate_passed"] is True


def _change(path, operation):
    """Replace one fixture artifact after a deliberate evidence mutation.

    Args:
        path: Existing report artifact.
        operation: Callable applying the intended invalid report mutation.
    """
    report = json.loads(path.read_text())
    operation(report)
    path.write_text(json.dumps(report))


@pytest.mark.parametrize("runtime", ("false", "true"))
def test_explicit_runtime_inherits_options_without_changing_comparison(tmp_path, runtime):
    """Accept the compiler policy's explicit environment runtime selection.

    Args:
        tmp_path: Test-owned complete benchmark reports.
        runtime: Supported Boolean value for the explicit runtime flag.

    Returns:
        None. Assertions verify the public comparison result.
    """
    # Each process records the same explicit choice and no executable override.
    before, after = _files(tmp_path)
    for path in before + after:
        report = json.loads(path.read_text())
        report["machine"]["xla_flags"] = f"--xla_cpu_use_thunk_runtime={runtime}"
        report["settings"]["compiler_options"] = None
        report["preparation"]["compiler_options"] = None
        path.write_text(json.dumps(report))

    # Inherited options leave the timing ratios and acceptance thresholds intact.
    result = paired.run(before, after, tmp_path / "comparison.json")
    assert result["summary"]["performance_gate_passed"] is True
    assert result["summary"]["median_paired_mean_ratio"] == pytest.approx(1.04)
    assert result["summary"]["median_paired_maximum_ratio"] == pytest.approx(1.04)


@pytest.mark.parametrize("flags", (
    "", "--fixture", "--xla_cpu_use_thunk_runtime=invalid",
    '--xla_dump_to="--xla_cpu_use_thunk_runtime=false"',
    '--xla_cpu_use_thunk_runtime="false', None,
))
def test_inherited_options_require_supported_explicit_runtime(tmp_path, flags):
    """Reject unexplained or malformed environment inheritance in every report.

    Args:
        tmp_path: Test-owned complete benchmark reports.
        flags: Missing, unrelated, malformed, or unsupported runtime selection.

    Returns:
        None. Assertions verify rejection through the public comparison.
    """
    # Make every process agree so comparability cannot hide a validation defect.
    before, after = _files(tmp_path)
    for path in before + after:
        report = json.loads(path.read_text())
        report["machine"]["xla_flags"] = flags
        report["settings"]["compiler_options"] = None
        report["preparation"]["compiler_options"] = None
        path.write_text(json.dumps(report))

    # Null options need an actual supported runtime flag, not a substring.
    with pytest.raises(ValueError, match="compiler options"):
        paired.run(before, after, tmp_path / "comparison.json")


@pytest.mark.parametrize("defect", ("missing", "list", "string", "number", "preparation"))
def test_compiler_options_must_be_recorded_and_match_preparation(tmp_path, defect):
    """Reject malformed settings even when all process reports agree.

    Args:
        tmp_path: Test-owned complete benchmark reports.
        defect: Deliberate settings omission, type error, or compilation mismatch.

    Returns:
        None. Assertions verify the public comparison rejects invalid evidence.
    """
    # Apply the same defect everywhere, independently of cross-run comparisons.
    before, after = _files(tmp_path)
    for path in before + after:
        report = json.loads(path.read_text())
        report["machine"]["xla_flags"] = "--xla_cpu_use_thunk_runtime=false"
        if defect == "missing":
            del report["settings"]["compiler_options"]
        elif defect == "preparation":
            report["settings"]["compiler_options"] = None
            report["preparation"]["compiler_options"] = {"xla_cpu_use_thunk_runtime": True}
        else:
            report["settings"]["compiler_options"] = {
                "list": [], "string": "default", "number": 1,
            }[defect]
        path.write_text(json.dumps(report))

    # A valid explicit flag does not excuse absent or contradictory evidence.
    with pytest.raises(ValueError, match="compiler"):
        paired.run(before, after, tmp_path / "comparison.json")


def test_five_independent_pairs_keep_raw_outlier_and_apply_median_gates(tmp_path):
    """Accept the declared medians while exposing an untrimmed slow turn.

    Args:
        tmp_path: Test-owned input and comparison artifacts.
    """
    before, after = _files(tmp_path)
    report = _report(4, [0.432] * 153 + [20.0], after=True)
    after[4].write_text(json.dumps(report))
    destination = tmp_path / "comparison.json"
    result = paired.run(before, after, destination)
    assert result["summary"]["performance_gate_passed"] is True
    assert result["summary"]["median_paired_mean_ratio"] == pytest.approx(1.04)
    assert result["summary"]["median_paired_maximum_ratio"] == pytest.approx(1.04)
    assert result["summary"]["before_raw_observed_maximum_seconds"] == pytest.approx(0.4)
    assert result["summary"]["after_raw_observed_maximum_seconds"] == 20.0
    assert json.loads(destination.read_text()) == result


@pytest.mark.parametrize("gate", ("mean", "maximum"))
def test_slowdown_in_either_declared_gate_fails_acceptance(tmp_path, gate):
    """Retain independent mean and raw-maximum slowdown gates.

    Args:
        tmp_path: Test-owned report artifacts.
        gate: Declared threshold intentionally exceeded by measured rows.
    """
    before, after = _files(tmp_path, factors=(1.06,) * 5)
    if gate == "maximum":
        for index, path in enumerate(after):
            duration = 0.2 + index * 0.05
            path.write_text(json.dumps(_report(index, [duration] * 153 + [duration * 1.11], after=True)))
    result = paired.run(before, after, tmp_path / "comparison.json")
    assert result["summary"]["performance_gate_passed"] is False


@pytest.mark.parametrize("count", (1, 4, 6))
def test_acceptance_requires_exactly_five_corresponding_pairs(tmp_path, count):
    """Reject fewer pairs and an oversized or unequal input set.

    Args:
        tmp_path: Test-owned report artifacts.
        count: Invalid requested report count.
    """
    before, after = _files(tmp_path)
    before = before[:count] if count < 5 else before + before[:1]
    with pytest.raises(ValueError, match="five|5"):
        paired.run(before, after, tmp_path / "comparison.json")


@pytest.mark.parametrize("field", ("host", "settings", "history", "status", "terminal", "summary",
                                    "warmup", "partial", "nonfinite", "source", "benchmark"))
def test_mismatched_or_incomplete_evidence_cannot_pass(tmp_path, field):
    """Reject changed workloads, settings, semantic results and invalid timings.

    Args:
        tmp_path: Test-owned input reports.
        field: Evidence contract intentionally invalidated in one pair.
    """
    before, after = _files(tmp_path)
    changes = {
        "host": lambda row: row["machine"].update(host="another-host"),
        "settings": lambda row: row["settings"].update(compiler_options={"changed": True}),
        "history": lambda row: row["histories"][0]["actions"].__setitem__(0, 29),
        "status": lambda row: row["measured"]["rows"][0].update(follows=False, violations=True),
        "terminal": lambda row: row["measured"]["games"][0].update(score=0),
        "summary": lambda row: row["summary"].update(mean_seconds=0.001),
        "warmup": lambda row: row["warmup"]["rows"].pop(),
        "partial": lambda row: row.update(completed_phase="warmup"),
        "nonfinite": lambda row: row["measured"]["rows"][0].update(seconds=float("nan")),
        "source": lambda row: row["source_fingerprints"].update({"semantic_model.py": "d" * 64}),
        "benchmark": lambda row: row["benchmark_source_fingerprints"].update({"paired.py": "d" * 64}),
    }
    _change(after[0], changes[field])
    with pytest.raises(ValueError):
        paired.run(before, after, tmp_path / "comparison.json")


@pytest.mark.parametrize("duplicate", ("path", "run", "process"))
def test_repeated_reports_do_not_count_as_independent_processes(tmp_path, duplicate):
    """Prevent a reused artifact from supplying artificial five-pair evidence.

    Args:
        tmp_path: Test-owned report artifacts.
        duplicate: Reused path or fresh-process identity.
    """
    before, after = _files(tmp_path)
    original = json.loads(before[0].read_text())
    if duplicate == "path":
        before[1] = before[0]
    elif duplicate == "run":
        _change(after[0], lambda row: row.update(run_id=original["run_id"]))
    else:
        def reuse_process(row):
            row["machine"]["pid"] = original["machine"]["pid"]
            row["process_created_at"] = original["process_created_at"]
        _change(after[0], reuse_process)
    with pytest.raises(ValueError, match="independent|duplicate|reused|distinct"):
        paired.run(before, after, tmp_path / "comparison.json")


def test_report_comparison_cli_runs_without_importing_jax(tmp_path):
    """Use the real command dispatcher while forbidding numerical imports.

    Args:
        tmp_path: Test-owned process reports and output artifact.
    """
    before, after = _files(tmp_path)
    program = (
        "import runpy, sys; "
        "runpy.run_module('tests.support.hgroup_benchmark', run_name='__main__'); "
        "assert not any(name == 'jax' or name.startswith('jax.') for name in sys.modules)"
    )
    command = [sys.executable, "-c", program, "paired", "--before", *map(str, before),
               "--after", *map(str, after), "--output", str(tmp_path / "comparison.json")]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("alias", ("destination", "pending_input", "pending_symlink"))
def test_comparison_output_cannot_replace_an_input_report(tmp_path, alias):
    """Preserve independent evidence when the requested output aliases an input.

    Args:
        tmp_path: Test-owned independent input report artifacts.
        alias: Output path or pending path referring to independent input evidence.
    """
    before, after = _files(tmp_path)
    destination = tmp_path / "comparison.json"
    pending = destination.with_suffix(".json.pending")
    if alias == "destination":
        destination = before[0]
    elif alias == "pending_input":
        before[0] = before[0].rename(pending)
    else:
        pending.symlink_to(before[0])
    original = before[0].read_bytes()
    with pytest.raises(ValueError, match="preserve.*input reports"):
        paired.run(before, after, destination)
    assert before[0].read_bytes() == original
