"""Import-light supervision, failure-prefix, and raw-archive tests."""

from __future__ import annotations

import copy
import hashlib
import io
import math
from pathlib import Path
import tarfile
from types import SimpleNamespace
from typing import Any

import parallel_v2_evidence as evidence
import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema as schema
import parallel_v2_evidence_schema_archive as archive_schema
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_schema_failure as failure_schema
import parallel_v2_evidence_schema_progress as progress_schema
import parallel_v2_evidence_test_fakes as fakes
import parallel_v2_evidence_statistics as statistics


def _failure_payload(identity: dict) -> dict[str, Any]:
    """Return one exact supervisor-owned failure payload."""

    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.WORKER_FAILED,
        "worker_role": identity["worker_role"],
        "identity": identity,
        "result": {
            "status": contract.WORKER_FAILED,
            "worker_role": identity["worker_role"],
            "failures": ["SyntheticFailure: mutation fixture"],
        },
        "source_provenance_before": None,
        "source_provenance_after": None,
        "source_provenance_unchanged": False,
        "runtime_environment": None,
        "worker_lifetime_ru_maxrss_native_units": None,
        "supervisor_generated_failure": True,
    }


def _operational(rows: list[dict], failed: bool) -> dict[str, Any]:
    """Wrap one validated operational prefix in supervisor metadata."""

    rendered = common.rendered_jsonl(rows)
    digest, length = common.digest_and_length(rendered)
    return {
        "status": "VALIDATED_OPERATIONAL_PROGRESS_ONLY",
        "validated_rows": rows,
        "validation_errors": [],
        "validated_checkpoint_count": len(rows),
        "successful_checkpoint_count": len(rows) - int(failed),
        "terminal_failure_checkpoint": failed,
        "expected_complete_checkpoint_count": 1,
        "complete_prefix": not failed,
        "artifact_state": "CANONICAL_VALIDATED_PROGRESS_JSONL",
        "artifact_sha256": digest,
        "artifact_byte_length": length,
        "cannot_satisfy_worker_success_schema": True,
    }


def _failure_progress() -> tuple[dict, dict, dict, str]:
    """Return a completed fixture followed by one terminal timing failure."""

    fixture_wrapper = fakes.complete_wrapper("fixture")
    source_sha = fixture_wrapper["identity"]["source_manifest_sha256"]
    timing_row, timing_identity = fakes.operational_row("timing", failed=True)
    timing_identity["source_manifest_sha256"] = source_sha

    def failure_wrapper() -> dict:
        return {
            "identity": timing_identity,
            "payload": _failure_payload(timing_identity),
            "worker_artifact_state": "ABSENT_WORKER_OUTPUT",
            "worker_artifact_sha256": None,
            "worker_artifact_byte_length": None,
            "operational_progress": _operational([timing_row], True),
            "durable_artifacts": None,
            "supervisor": {
                "returncode": 1,
                "timed_out": False,
                "wall_seconds": 1.0,
                "whole_process_group_timeout_enforced": True,
                "persistent_compilation_cache_disabled": True,
                "rss": {
                    "enabled": False,
                    "sample_interval_seconds": None,
                    "samples_bytes": [],
                    "maximum_process_group_rss_bytes": None,
                    "poll_failures": [],
                    "explicitly_disabled_for_latency_workers": True,
                    "resource_terminated_after_two_over_budget_samples": False,
                },
                "stdout_tail": "",
                "stderr_tail": "",
            },
        }

    progress = {
        "fixture": [fixture_wrapper],
        "timing": [failure_wrapper()],
        "audit": [],
        "memory": [],
    }
    return progress, fakes.mini_plan(), fakes.aggregate_identity_context(), source_sha


def _write_archive(path: Path, members: dict[str, bytes]) -> None:
    """Write one deterministic regular-file-only tar for verifier tests."""

    with tarfile.open(path, mode="w:") as stream:
        for name in sorted(members):
            info = tarfile.TarInfo(name=name)
            info.size = len(members[name])
            info.mode = 0o600
            info.mtime = 0
            stream.addfile(info, io.BytesIO(members[name]))


def _archive_fixture(tmp_path: Path) -> tuple[dict, dict]:
    """Create one digest-bound JSON/raw-tar evidence pair."""

    members = {
        "fixture-worker.json": b"worker\n",
        "fixture-progress.jsonl": b"progress\n",
        "fixture.npz": b"fixture\n",
    }
    files = {
        name: {
            "sha256": hashlib.sha256(data).hexdigest(),
            "byte_length": len(data),
        }
        for name, data in members.items()
    }
    manifest = {"files": files, "file_count": len(files)}
    manifest["manifest_sha256"] = contract.canonical_sha256(manifest)
    archive_path = (tmp_path / "evidence.raw.tar").resolve()
    _write_archive(archive_path, members)
    archive_bytes = archive_path.read_bytes()
    wrapper = {
        "worker_artifact_sha256": files["fixture-worker.json"]["sha256"],
        "worker_artifact_byte_length": files["fixture-worker.json"]["byte_length"],
        "operational_progress": {
            "artifact_sha256": files["fixture-progress.jsonl"]["sha256"],
            "artifact_byte_length": files["fixture-progress.jsonl"]["byte_length"],
        },
        "payload": {"result": {
            "fixture_sha256": files["fixture.npz"]["sha256"],
            "fixture_byte_length": files["fixture.npz"]["byte_length"],
        }},
        "identity": {},
        "durable_artifacts": {
            "worker_output": "fixture-worker.json",
            "worker_progress": "fixture-progress.jsonl",
            "fixture": "fixture.npz",
        },
    }
    progress = {"fixture": [wrapper], "timing": [], "audit": [], "memory": []}
    payload = {
        "raw_artifact_archive": str(archive_path),
        "raw_artifact_archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "raw_artifact_archive_byte_length": len(archive_bytes),
        "raw_artifact_manifest": manifest,
        "raw_artifact_manifest_sha256": manifest["manifest_sha256"],
    }
    return payload, progress


def _raw_fault_args(tmp_path: Path) -> tuple[SimpleNamespace, dict]:
    """Build one exact real-plan failure prefix with a copyable raw source."""

    attempt_id = "fault-static"
    root = (tmp_path / f"hsm-parallel-v2-{attempt_id}-attempt").resolve()
    root.mkdir()
    plan = contract.campaign_plan("screen")
    launcher = fakes.source_provenance()
    args = SimpleNamespace(
        attempt_id=attempt_id,
        campaign="screen",
        plan=plan,
        controls=plan["controls"],
        launcher_provenance=launcher,
        artifact_directory=root,
        output=(tmp_path / "evidence.json").resolve(),
        progress_output=(tmp_path / "evidence.progress.json").resolve(),
        raw_output=(tmp_path / "evidence.raw.tar").resolve(),
        progress={role: [] for role in evidence.security.WORKER_ROLES},
    )
    worker_plan = plan["workers"][0]
    coordinate = worker_plan["coordinate"]
    coordinate_id = (
        f"{coordinate['profile']}-g{coordinate['logical_games']}"
        f"-n{coordinate['outer_width']}"
    )
    stem = f"0000-fixture-{coordinate_id}"
    base = evidence._identity_base(args, worker_plan, "fixture", 0, None)
    identity = {
        **base,
        "authorization_version": 1,
        "attempt_root": str(root),
        "worker_output_path": str(root / f"{stem}.json"),
        "worker_progress_path": str(root / f"{stem}.progress.jsonl"),
        "compilation_cache_path": str(root / f"xla-cache-{stem}"),
        "fixture_path": str(root / "fixture-00.npz"),
        "capability_sha256": fakes.SHA,
    }
    wrapper = evidence._launch_failure(identity, OSError("synthetic launch failure"))
    Path(identity["worker_output_path"]).write_bytes(b"partial worker output\n")
    args.progress["fixture"].append(wrapper)
    return args, wrapper


def test_operational_progress_accepts_only_exact_success_or_failure_prefix() -> None:
    """Reject a forged coordinate inside a terminal semantic-failure prefix."""

    row, identity = fakes.operational_row("timing", failed=True)
    assert progress_schema.validate_rows([row], identity, require_complete=False) == []
    changed = copy.deepcopy(row)
    changed["case_id"] = "same-length-wrong-case"
    assert progress_schema.validate_rows(
        [changed], identity, require_complete=False
    ) == ["operational_progress.row.1"]
    boolean_count = copy.deepcopy(row)
    boolean_count["completed_checkpoint_count"] = True
    assert progress_schema.validate_rows(
        [boolean_count], identity, require_complete=False
    ) == ["operational_progress.row.1"]


def test_failure_progress_deeply_validates_nested_payload_and_prefix() -> None:
    """Mutation-test a worker failure retained after a completed fixture worker."""

    progress, plan, aggregate, source_sha = _failure_progress()
    errors: list[str] = []
    schema._validate_failure_progress(
        progress, plan, aggregate, source_sha, errors
    )
    assert errors == []

    changed_payload = copy.deepcopy(progress)
    changed_payload["timing"][0]["payload"]["result"]["failures"] = []
    errors = []
    schema._validate_failure_progress(
        changed_payload, plan, aggregate, source_sha, errors
    )
    assert any("worker.failure.contract" in error for error in errors)

    changed_prefix = copy.deepcopy(progress)
    changed_prefix["timing"][0]["operational_progress"]["validated_rows"][0][
        "rollout_position"
    ] = 1
    errors = []
    schema._validate_failure_progress(
        changed_prefix, plan, aggregate, source_sha, errors
    )
    assert any("operational_progress.row.1" in error for error in errors)

    changed_supervisor = copy.deepcopy(progress)
    changed_supervisor["timing"][0]["supervisor"]["returncode"] = True
    errors = []
    schema._validate_failure_progress(
        changed_supervisor, plan, aggregate, source_sha, errors
    )
    assert any("supervisor.contract" in error for error in errors)


def test_failure_progress_rejects_a_later_role_after_a_phase_gap() -> None:
    """Require worker wrappers to remain one global serialized role prefix."""

    progress, plan, aggregate, source_sha = _failure_progress()
    progress["fixture"] = []
    errors: list[str] = []
    schema._validate_failure_progress(
        progress, plan, aggregate, source_sha, errors
    )
    assert "aggregate.failure.timing.phase_gap" in errors


def test_raw_projection_fault_rolls_back_before_final_failure_publication(
    tmp_path: Path, monkeypatch: Any,
) -> None:
    """Retain a schema-valid FAILED envelope after one staged projection."""

    args, wrapper = _raw_fault_args(tmp_path)
    original = evidence._append_raw_projection
    calls = 0

    def fail_after_first_projection(
        projections: list, wrapper: dict, staging: Path, files: dict
    ) -> None:
        """Inject a raw-publication fault after one complete staged projection."""

        nonlocal calls
        original(projections, wrapper, staging, files)
        calls += 1
        if calls == 1:
            raise OSError("fault after first staged durable projection")

    monkeypatch.setattr(evidence, "_append_raw_projection", fail_after_first_projection)
    try:
        evidence._publish_raw(args)
    except OSError as error:
        publication_error = error
    else:
        raise AssertionError("raw publication fault was not injected")
    assert calls == 1
    assert wrapper["durable_artifacts"] is None
    assert not args.raw_output.exists()
    assert not hasattr(args, "raw_manifest")

    payload = evidence._failure_aggregate(args, publication_error)
    assert payload["status"] == contract.FAILED
    assert schema.validate_aggregate_payload(
        payload, verify_files=True, artifact_path=args.output
    ) == []
    evidence.provenance.atomic_write_new(args.output, payload)
    assert args.output.is_file()


def test_memory_supervisor_recomputes_process_group_rss_maximum() -> None:
    """Derive maxima and adjacent-over-budget termination from raw samples."""

    identity = fakes.identity("memory")
    supervisor = {
        "returncode": 0,
        "timed_out": False,
        "wall_seconds": 1.0,
        "whole_process_group_timeout_enforced": True,
        "persistent_compilation_cache_disabled": True,
        "rss": {
            "enabled": True,
            "sample_interval_seconds": 0.1,
            "samples_bytes": [100, 200],
            "maximum_process_group_rss_bytes": 200,
            "poll_failures": [],
            "explicitly_disabled_for_latency_workers": False,
            "resource_terminated_after_two_over_budget_samples": False,
        },
        "stdout_tail": "",
        "stderr_tail": "",
    }
    errors: list[str] = []
    schema._validate_supervisor(supervisor, "memory", identity, errors)
    assert errors == []
    boolean_returncode = copy.deepcopy(supervisor)
    boolean_returncode["returncode"] = False
    errors = []
    schema._validate_supervisor(boolean_returncode, "memory", identity, errors)
    assert "aggregate.memory.supervisor.contract" in errors
    supervisor["rss"]["maximum_process_group_rss_bytes"] = 201
    schema._validate_supervisor(supervisor, "memory", identity, errors)
    assert "aggregate.memory.supervisor.contract" in errors

    budget = contract.MEMORY_BUDGET_BYTES
    false_negative = copy.deepcopy(supervisor)
    false_negative["rss"]["samples_bytes"] = [budget + 1, budget + 1]
    false_negative["rss"]["maximum_process_group_rss_bytes"] = budget + 1
    false_negative["rss"]["resource_terminated_after_two_over_budget_samples"] = False
    errors = []
    schema._validate_supervisor(false_negative, "memory", identity, errors)
    assert "aggregate.memory.supervisor.contract" in errors

    reset_between_highs = copy.deepcopy(false_negative)
    reset_between_highs["rss"]["samples_bytes"] = [budget + 1, 100, budget + 1]
    errors = []
    schema._validate_supervisor(reset_between_highs, "memory", identity, errors)
    assert errors == []

    false_positive = copy.deepcopy(reset_between_highs)
    false_positive["rss"]["resource_terminated_after_two_over_budget_samples"] = True
    errors = []
    schema._validate_supervisor(false_positive, "memory", identity, errors)
    assert "aggregate.memory.supervisor.contract" in errors

    for samples, maximum, poll_failures in (
        ([], None, []),
        ([0], 0, []),
        ([], None, ["ps_exit_1"]),
    ):
        no_valid_sample = copy.deepcopy(supervisor)
        no_valid_sample["rss"]["samples_bytes"] = samples
        no_valid_sample["rss"]["maximum_process_group_rss_bytes"] = maximum
        no_valid_sample["rss"]["poll_failures"] = poll_failures
        errors = []
        schema._validate_supervisor(
            no_valid_sample, "memory", identity, errors
        )
        assert "aggregate.memory.supervisor.contract" in errors


def test_zero_rss_sum_is_a_poll_or_process_exit_observation(monkeypatch: Any) -> None:
    """Never record a zero process-group sum as one successful RSS sample."""

    result = SimpleNamespace(returncode=0, stdout="987 0\n", stderr="")
    monkeypatch.setattr(evidence.subprocess, "run", lambda *args, **kwargs: result)
    assert evidence._group_rss_bytes(987) == (
        None,
        "process_group_not_observed_or_exited",
    )


def test_failure_memory_rss_allows_no_successful_sample_forms() -> None:
    """Represent early exit and all-poll-failure memory workers as invalid evidence."""

    identity = fakes.identity("memory")
    payload = _failure_payload(identity)
    supervisor = {
        "returncode": 1, "timed_out": False, "wall_seconds": 1.0,
        "whole_process_group_timeout_enforced": True,
        "persistent_compilation_cache_disabled": True,
        "rss": {
            "enabled": True, "sample_interval_seconds": 0.1,
            "samples_bytes": [], "maximum_process_group_rss_bytes": None,
            "poll_failures": [],
            "explicitly_disabled_for_latency_workers": False,
            "resource_terminated_after_two_over_budget_samples": False,
        },
        "stdout_tail": "", "stderr_tail": "",
    }
    errors: list[str] = []
    failure_schema._validate_supervisor(
        supervisor, "memory", identity, payload, errors
    )
    assert errors == []

    all_poll_failure = copy.deepcopy(supervisor)
    all_poll_failure["rss"]["poll_failures"] = [
        "ps_exit_1", "process_group_not_observed_or_exited",
    ]
    errors = []
    failure_schema._validate_supervisor(
        all_poll_failure, "memory", identity, payload, errors
    )
    assert errors == []

    empty_poll_label = copy.deepcopy(supervisor)
    empty_poll_label["rss"]["poll_failures"] = [""]
    errors = []
    failure_schema._validate_supervisor(
        empty_poll_label, "memory", identity, payload, errors
    )
    assert "aggregate.failure.memory.supervisor.contract" in errors

    zero_sample = copy.deepcopy(supervisor)
    zero_sample["rss"]["samples_bytes"] = [0]
    zero_sample["rss"]["maximum_process_group_rss_bytes"] = 0
    errors = []
    failure_schema._validate_supervisor(
        zero_sample, "memory", identity, payload, errors
    )
    assert "aggregate.failure.memory.supervisor.contract" in errors


def test_resource_termination_failure_requires_exact_terminal_rss_pair() -> None:
    """Bind a memory kill to its terminal samples, signal, and failure kind."""

    identity = fakes.identity("memory")
    payload = _failure_payload(identity)
    payload["result"]["failures"] = ["MemoryBudgetTermination: two samples"]
    budget = contract.MEMORY_BUDGET_BYTES
    supervisor = {
        "returncode": -9, "timed_out": False, "wall_seconds": 1.0,
        "whole_process_group_timeout_enforced": True,
        "persistent_compilation_cache_disabled": True,
        "rss": {
            "enabled": True, "sample_interval_seconds": 0.1,
            "samples_bytes": [100, budget + 1, budget + 2],
            "maximum_process_group_rss_bytes": budget + 2,
            "poll_failures": [],
            "explicitly_disabled_for_latency_workers": False,
            "resource_terminated_after_two_over_budget_samples": True,
        },
        "stdout_tail": "", "stderr_tail": "",
    }
    errors: list[str] = []
    failure_schema._validate_supervisor(
        supervisor, "memory", identity, payload, errors
    )
    assert errors == []

    for changed in (
        {"resource_terminated_after_two_over_budget_samples": False},
        {"samples_bytes": [budget + 1, 100, budget + 1]},
    ):
        mutated = copy.deepcopy(supervisor)
        mutated["rss"].update(changed)
        errors = []
        failure_schema._validate_supervisor(
            mutated, "memory", identity, payload, errors
        )
        assert errors


def test_success_wrapper_binds_parsed_payload_and_progress_to_raw_bytes() -> None:
    """Reject same-length parsed substitutions with retained raw hashes unchanged."""

    wrapper = fakes.complete_wrapper("timing")
    errors: list[str] = []
    schema._validate_wrapper(wrapper, "timing", 0, errors)
    assert errors == []

    changed_payload = copy.deepcopy(wrapper)
    argv = changed_payload["payload"]["source_provenance_before"]["argv"][0]
    replacement = "x" * len(argv)
    changed_payload["payload"]["source_provenance_before"]["argv"][0] = replacement
    changed_payload["payload"]["source_provenance_after"]["argv"][0] = replacement
    errors = []
    schema._validate_wrapper(changed_payload, "timing", 0, errors)
    assert "aggregate.timing.0.artifact_sha" in errors

    changed_progress = copy.deepcopy(wrapper)
    changed_progress["operational_progress"]["validated_rows"][0][
        "case_id"
    ] = "preset-x0"
    errors = []
    schema._validate_wrapper(changed_progress, "timing", 0, errors)
    assert "aggregate.timing.operational.contract" in errors


def test_failure_wrapper_binds_canonical_rejected_payload_bytes() -> None:
    """Reject a same-length rejected-worker substitution under an old digest."""

    progress, plan, aggregate, source_sha = _failure_progress()
    wrapper = progress["timing"][0]
    rejected, _ = fakes.worker_payload("timing")
    rejected["identity"] = wrapper["identity"]
    wrapper["payload"]["rejected_worker_payload"] = rejected
    wrapper["worker_artifact_state"] = "CANONICAL_REJECTED_WORKER_PAYLOAD"
    raw = common.rendered_json(rejected)
    wrapper["worker_artifact_sha256"], wrapper[
        "worker_artifact_byte_length"
    ] = common.digest_and_length(raw)
    errors: list[str] = []
    schema._validate_failure_progress(
        progress, plan, aggregate, source_sha, errors
    )
    assert errors == []

    changed = copy.deepcopy(progress)
    changed["timing"][0]["payload"]["rejected_worker_payload"][
        "worker_role"
    ] = "auditt"
    errors = []
    schema._validate_failure_progress(
        changed, plan, aggregate, source_sha, errors
    )
    assert any("worker_artifact" in item for item in errors)

def test_success_verification_requires_the_inseparable_json_and_raw_tar_pair(
    tmp_path: Path,
) -> None:
    """Reject both a missing and a byte-tampered durable raw companion."""

    payload, progress = _archive_fixture(tmp_path)
    artifact_path = (tmp_path / "evidence.json").resolve()
    assert archive_schema.validate_archive(
        payload, progress, verify_files=True, artifact_path=artifact_path
    ) == []
    wrong_name = copy.deepcopy(payload)
    wrong_name["raw_artifact_archive"] = str((tmp_path / "other.raw.tar").resolve())
    assert "raw.archive.header" in archive_schema.validate_archive(
        wrong_name, progress, verify_files=False, artifact_path=artifact_path
    )
    nonsibling = copy.deepcopy(payload)
    nonsibling["raw_artifact_archive"] = str(
        (tmp_path.parent / "evidence.raw.tar").resolve()
    )
    assert "raw.archive.header" in archive_schema.validate_archive(
        nonsibling, progress, verify_files=False, artifact_path=artifact_path
    )
    archive_path = Path(payload["raw_artifact_archive"])
    original = archive_path.read_bytes()
    archive_path.unlink()
    assert "raw.archive.absent_or_symlink" in archive_schema.validate_archive(
        payload, progress, verify_files=True, artifact_path=artifact_path
    )
    archive_path.write_bytes(original + b"tamper")
    assert "raw.archive.top_digest" in archive_schema.validate_archive(
        payload, progress, verify_files=True, artifact_path=artifact_path
    )


def test_failure_archive_recomputes_partial_member_bindings(tmp_path: Path) -> None:
    """Reject a mutation in raw bytes retained for an invalid campaign."""

    payload, progress = _archive_fixture(tmp_path)
    assert archive_schema.validate_optional_failure_archive(
        payload, progress, verify_files=True
    ) == []
    changed = copy.deepcopy(payload)
    changed["raw_artifact_manifest"]["files"]["fixture-worker.json"][
        "sha256"
    ] = fakes.OTHER_SHA
    changed["raw_artifact_manifest"]["manifest_sha256"] = contract.canonical_sha256(
        {
            "files": changed["raw_artifact_manifest"]["files"],
            "file_count": changed["raw_artifact_manifest"]["file_count"],
        }
    )
    changed["raw_artifact_manifest_sha256"] = changed["raw_artifact_manifest"][
        "manifest_sha256"
    ]
    errors = archive_schema.validate_optional_failure_archive(
        changed, progress, verify_files=False
    )
    assert any("raw.failure.fixture.0.worker_output.binding" in item for item in errors)


def test_failure_top_schema_recomputes_variant_labels_paths_and_provenance() -> None:
    """Reject shallow failure-label changes despite a valid worker prefix."""

    progress, plan, aggregate, _ = _failure_progress()
    artifact_path = Path("/tmp/evidence.json")
    payload = {
        **aggregate,
        "worker_progress": progress,
        "failure_variant": "INCOMPLETE_CAMPAIGN_WITH_WORKER_PREFIX",
        "complete_valid_evidence": False,
        "independent_review_pending": False,
        "negative_gate_results_are_complete_evidence": False,
        "launcher_source_provenance_unchanged": False,
        "observations": None, "gates": None,
        "progress_artifact": "/tmp/evidence.progress.json",
        "launcher_provenance_before": fakes.source_provenance(),
        "launcher_provenance_after": None,
        "failures": ["SyntheticFailure: retained invalid evidence"],
    }
    _, errors = failure_schema.validate_failure_top(
        payload, plan, artifact_path, schema._validate_provenance
    )
    assert errors == []

    for name, value in (
        ("failure_variant", "LAUNCHER_FAILURE_BEFORE_WORKER_RETURN"),
        ("independent_review_pending", True),
        ("negative_gate_results_are_complete_evidence", True),
        ("progress_artifact", "/tmp/wrong.progress.json"),
    ):
        changed = copy.deepcopy(payload)
        changed[name] = value
        _, errors = failure_schema.validate_failure_top(
            changed, plan, artifact_path, schema._validate_provenance
        )
        assert errors


def test_useful_concurrency_geometric_mean_equal_weights_eight_cells() -> None:
    """Pin cell weighting where raw-pair weighting would flip the 1.10 gate."""

    audit = []
    pair_weighted_values = []
    for profile in contract.PROFILES:
        for games in (2, 4, 8, 10):
            values = [1.8] * 20 if (profile, games) == ("off", 2) else [1.01]
            pair_weighted_values.extend(values)
            audit.append({
                "identity": {"worker_plan": {"coordinate": {
                    "profile": profile, "logical_games": games,
                }}},
                "payload": {"result": {"paired_useful_concurrency_probes": [{
                    "active_lane_count": games,
                    "distinct_authority_game_count": games,
                    "synthetic_peer_count": 0,
                    "rows": [{"speedup": value} for value in values],
                }]}},
            })
    cells, observed = statistics._concurrency_observations({"audit": audit})
    cell_values = [row["geometric_mean_speedup"] for row in cells.values()]
    expected = math.exp(sum(math.log(value) for value in cell_values) / 8)
    pair_weighted = math.exp(
        sum(math.log(value) for value in pair_weighted_values)
        / len(pair_weighted_values)
    )
    assert observed == expected
    assert observed < contract.USEFUL_SPEEDUP_MINIMUM
    assert pair_weighted > contract.USEFUL_SPEEDUP_MINIMUM
