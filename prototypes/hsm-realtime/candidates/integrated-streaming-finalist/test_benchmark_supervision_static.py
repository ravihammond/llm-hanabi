"""Pure path, failure-boundary, and durable-journal benchmark tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load one sibling helper without importing JAX."""

    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract = _load(HERE / "benchmark_contract.py", "finalist_benchmark_contract")
schema = _load(HERE / "benchmark_schema.py", "finalist_benchmark_schema")
security = _load(HERE / "benchmark_security.py", "finalist_benchmark_security")
common = _load(HERE / "benchmark_common.py", "finalist_benchmark_common")
fakes = _load(HERE / "benchmark_test_fakes.py", "finalist_benchmark_test_fakes")
benchmark = _load(HERE / "benchmark.py", "finalist_benchmark_launcher")


def _root(tmp_path: Path, attempt: str = "attempt") -> Path:
    """Create one path shaped exactly like a launcher attempt root."""

    value = tmp_path / f"hsm-finalist-{attempt}-nonce"
    value.mkdir()
    return value.resolve()


def _identity(role: str, attempt: str = "attempt") -> dict:
    """Return the supervisor-owned core of one worker identity."""

    selection = contract.fixture_contract("smoke")
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "worker_role": role,
        "sequence_index": 0,
        "attempt_id": attempt,
        "profile": "off",
        "campaign": "smoke",
        "fixture_contract": selection,
        "fixture_contract_sha256": schema.canonical_digest(selection),
        "fixture_sha256": None,
        "fixture_byte_length": None,
        "expected_output_sha256": None,
        "requested_warmups": 0,
        "requested_repetitions": 2,
        "requested_deadline_seconds": 1.0,
        "whole_worker_timeout_seconds": 10.0,
    }


def _authorized_fixture(tmp_path, monkeypatch):
    """Return one authenticated fixture-worker namespace."""

    root, capability = _root(tmp_path), "capability"
    marker = security.create_capability_marker(
        root, benchmark._REPO, "attempt", capability
    )
    output = root / "0000-fixture-off.json"
    cache = root / "xla-cache-0000-fixture-off"
    fixture = root / "fixture-off.pkl"
    identity = security.bind_identity(
        _identity("fixture"), repo=benchmark._REPO, attempt_root=root,
        output=output, cache=cache, fixture=fixture, fixture_is_output=True,
        fixture_byte_length=None, capability=capability,
    )
    security.authorize_identity(marker, capability, identity)
    cache.mkdir()
    monkeypatch.setenv(security.CAPABILITY_ENV, capability)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(cache))
    args = SimpleNamespace(
        identity=identity, output=output, fixture_output=fixture,
        fixture_input=None, fixture_sha256=None,
    )
    return args, root, output, fixture


def _authorized_coordinate(tmp_path, monkeypatch):
    """Return one authenticated timing-worker namespace and fixture."""

    root, capability = _root(tmp_path), "capability"
    marker = security.create_capability_marker(
        root, benchmark._REPO, "attempt", capability
    )
    fixture = root / "fixture-off.pkl"
    fixture.write_bytes(b"trusted private fixture")
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    output = root / "0001-timing-off.json"
    cache = root / "xla-cache-0001-timing-off"
    identity = _identity("timing")
    identity["fixture_sha256"] = digest
    identity["fixture_byte_length"] = fixture.stat().st_size
    identity = security.bind_identity(
        identity, repo=benchmark._REPO, attempt_root=root,
        output=output, cache=cache, fixture=fixture, fixture_is_output=False,
        fixture_byte_length=fixture.stat().st_size, capability=capability,
    )
    security.authorize_identity(marker, capability, identity)
    cache.mkdir()
    monkeypatch.setenv(security.CAPABILITY_ENV, capability)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(cache))
    args = SimpleNamespace(
        identity=identity, output=output, fixture_input=fixture,
        fixture_output=None, fixture_sha256=digest,
    )
    return args, root, output, fixture


def test_direct_worker_rejects_output_outside_bound_attempt_directory(
    tmp_path, monkeypatch
):
    args, _, _, _ = _authorized_fixture(tmp_path, monkeypatch)
    outside = tmp_path / "arbitrary.json"
    args.output = outside.resolve()
    with pytest.raises(ValueError, match="direct .json child|authorized identity"):
        security.validate_worker_invocation(args, "fixture", benchmark._REPO)
    assert not outside.exists()


def test_direct_worker_rejects_existing_repo_git_and_symlink_escape_targets(
    tmp_path, monkeypatch
):
    args, root, output, _ = _authorized_fixture(tmp_path, monkeypatch)
    output.write_text("sentinel", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        security.validate_worker_invocation(args, "fixture", benchmark._REPO)
    assert output.read_text(encoding="utf-8") == "sentinel"
    repo = tmp_path / "repo"
    inside = repo / "hsm-finalist-attempt-nonce"
    inside.mkdir(parents=True)
    with pytest.raises(ValueError, match="repository"):
        security.validate_attempt_root(inside.resolve(), repo.resolve(), "attempt")
    git_inside = repo / ".git/hsm-finalist-attempt-nonce"
    git_inside.mkdir(parents=True)
    with pytest.raises(ValueError, match="repository"):
        security.validate_attempt_root(
            git_inside.resolve(), repo.resolve(), "attempt"
        )
    escape = tmp_path / "escape.json"
    link = root / "linked.json"
    link.symlink_to(escape)
    with pytest.raises(ValueError, match="symlink|already exists"):
        security._direct_child(root, link, ".json", existing=False)


def test_direct_worker_rejects_unbound_pickle_before_pickle_load(
    tmp_path, monkeypatch
):
    args, _, _, _ = _authorized_coordinate(tmp_path, monkeypatch)
    outsider = tmp_path / "caller-selected.pkl"
    outsider.write_bytes(pickle.dumps({"untrusted": True}))
    calls = []
    monkeypatch.setattr(pickle, "load", lambda *values: calls.append(values))
    args.fixture_input = outsider.resolve()
    with pytest.raises(ValueError, match="direct .pkl child|authorized identity"):
        security.validate_worker_invocation(args, "timing", benchmark._REPO)
    assert calls == []


def test_direct_worker_without_launcher_capability_is_rejected(tmp_path, monkeypatch):
    args, _, _, _ = _authorized_fixture(tmp_path, monkeypatch)
    monkeypatch.delenv(security.CAPABILITY_ENV)
    with pytest.raises(ValueError, match="launcher capability"):
        security.validate_worker_invocation(args, "fixture", benchmark._REPO)


def test_new_json_and_pickle_publication_never_overwrites(tmp_path):
    json_path = tmp_path / "row.json"
    json_path.write_text("json-sentinel", encoding="utf-8")
    with pytest.raises(FileExistsError):
        common.atomic_write_new(json_path, {"changed": True})
    assert json_path.read_text(encoding="utf-8") == "json-sentinel"
    fixture_path = tmp_path / "fixture.pkl"
    fixture_path.write_bytes(b"pickle-sentinel")
    fixture_tools = _load(
        HERE / "benchmark_fixtures.py", "finalist_benchmark_fixtures"
    )
    with pytest.raises(FileExistsError):
        fixture_tools._atomic_pickle(fixture_path, {"changed": True})
    assert fixture_path.read_bytes() == b"pickle-sentinel"


class _Process:
    """Small subprocess fake for import-light supervisor failure tests."""

    pid = 987654

    def __init__(self, output, rendered, returncode=0, timeout=False):
        self.returncode = returncode
        self._timeout = timeout
        self._communicated = False
        if rendered is not None:
            output.write_text(rendered, encoding="utf-8")

    def communicate(self, timeout=None):
        if self._timeout and not self._communicated:
            self._communicated = True
            raise subprocess.TimeoutExpired("worker", timeout)
        return "", ""


def _supervise_fake(tmp_path, monkeypatch, rendered, *, returncode=0, timeout=False):
    """Run the real supervisor around one fake child output."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    output = tmp_path / "worker.json"
    cache = tmp_path / "cache"
    identity = _identity("timing")
    coordinate = contract.coordinates("smoke")[0]
    identity.update(
        {
            "coordinate_sha256": schema.canonical_digest(coordinate),
            "coordinate_id": contract.coordinate_id("off", coordinate),
            "interface": coordinate["interface"],
            "scenario": coordinate["scenario"],
            "semantic_width": 1,
            "parallel_width": None,
        }
    )
    monkeypatch.setattr(
        common.subprocess,
        "Popen",
        lambda *args, **kwargs: _Process(
            output, rendered, returncode=returncode, timeout=timeout
        ),
    )
    monkeypatch.setattr(common.os, "killpg", lambda *args: None)
    launcher = {"manifest_sha256": fakes.SHA}
    return common.supervise(
        ["fake-worker"], output, 1.0, identity, launcher, tmp_path,
        contract, schema, security, cache, "capability",
    )


def test_timeout_nonzero_exit_and_malformed_output_are_typed_failures(
    tmp_path, monkeypatch
):
    malformed = _supervise_fake(tmp_path / "malformed", monkeypatch, "{")
    assert malformed["failure"]["type"] == "WorkerOutputFailure"
    timeout_root = tmp_path / "timeout"
    timeout_root.mkdir()
    timed = _supervise_fake(timeout_root, monkeypatch, None, timeout=True)
    assert timed["failure"]["type"] == "WorkerTimeout"
    assert timed["launcher"]["timed_out"] is True
    exit_root = tmp_path / "exit"
    exit_root.mkdir()
    positive = json.dumps(
        {
            "status": contract.TIMING_MEASURED,
            "source_manifest_sha256_before": fakes.SHA,
            "source_manifest_sha256_after": fakes.SHA,
        }
    )
    monkeypatch.setattr(common, "validate_worker_payload", lambda *args: [])
    exited = _supervise_fake(
        exit_root, monkeypatch, positive, returncode=7
    )
    assert exited["failure"]["type"] == "WorkerExitFailure"


def test_schema_exception_is_typed_returned_and_durably_checkpointed(
    tmp_path, monkeypatch
):
    root = tmp_path / "schema"
    root.mkdir()
    malformed_positive = json.dumps(
        {
            "schema_version": contract.SCHEMA_VERSION,
            "candidate": contract.CANDIDATE_ID,
            "worker_role": "timing",
            "status": contract.TIMING_MEASURED,
            "identity": _identity("timing"),
            "coordinate": ["wrong nested type"],
            "measurement": ["wrong nested type"],
            "post_timing_validation": ["wrong nested type"],
            "failures": [],
        }
    )
    def raising_validator(*_args):
        raise RuntimeError("nested schema validator escaped")

    monkeypatch.setattr(common, "validate_worker_payload", raising_validator)
    row = _supervise_fake(root, monkeypatch, malformed_positive)
    assert row["failure"]["type"] == "WorkerSchemaFailure"
    assert row["worker_schema_exception"]["type"] == "RuntimeError"
    assert row["rejected_worker_payload"]["coordinate"] == ["wrong nested type"]
    args = fakes.launcher_args(tmp_path / "checkpoint.json", contract)
    benchmark._record_progress(args, "timing", row)
    checkpoint = json.loads(args.output.read_text(encoding="utf-8"))
    recorded = checkpoint["worker_progress"]["timing"][0]
    assert recorded["failure"]["type"] == "WorkerSchemaFailure"
    assert recorded["rejected_worker_payload"]["measurement"] == [
        "wrong nested type"
    ]


def test_launcher_exception_preserves_all_completed_rows_atomically(tmp_path):
    args = fakes.launcher_args(tmp_path / "aggregate.json", contract)
    row = {"status": contract.FIXTURE_READY, "identity": {"profile": "off"}}
    args.progress["fixture"].append(row)
    try:
        raise RuntimeError("launcher failed after completed row")
    except RuntimeError as error:
        payload = benchmark._launcher_failure(args, {}, error, ["test"])
    common.atomic_write(args.output, payload)
    retained = json.loads(args.output.read_text(encoding="utf-8"))
    assert retained["worker_progress"]["fixture"] == [row]
    assert retained["completed_supervisor_return_count"] == 1
