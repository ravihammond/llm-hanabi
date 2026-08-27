"""Import-light single-use authorization for parallel-v2 evidence workers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common


CAPABILITY_ENV = "HSM_PARALLEL_V2_EVIDENCE_CAPABILITY"
MARKER_NAME = ".parallel-v2-worker-capability.json"
AUTHORIZATION_VERSION = 1
WORKER_ROLES = ("fixture", "timing", "audit", "memory")


def _digest(value: Any) -> str:
    """Hash one identity with the contract's canonical encoding."""

    return contract.canonical_sha256(value)


def _safe_absolute(path: Path) -> Path:
    """Require an absolute normalized path with no symlink component."""

    if path != path.absolute() or path.resolve(strict=False) != path:
        raise ValueError(f"unsafe non-normalized path: {path}")
    cursor = path
    while cursor != cursor.parent:
        if cursor.exists() and cursor.is_symlink():
            raise ValueError(f"symlink component rejected: {cursor}")
        cursor = cursor.parent
    return path


def validate_attempt_root(root: Path, repo: Path, attempt_id: str) -> Path:
    """Require one narrow launcher-created directory outside the repository."""

    value = _safe_absolute(root)
    if (
        not value.is_dir()
        or value.is_symlink()
        or len(value.parts) < 4
        or not value.name.startswith(f"hsm-parallel-v2-{attempt_id}-")
    ):
        raise ValueError("attempt root identity is invalid")
    try:
        value.relative_to(repo.resolve())
    except ValueError:
        return value
    raise ValueError("attempt root must remain outside the repository")


def _direct_file(root: Path, path: Path, suffix: str, *, exists: bool) -> Path:
    """Require an exact direct-child file with a fixed existence state."""

    value = _safe_absolute(path)
    if value.parent != root or not value.name.endswith(suffix):
        raise ValueError(f"worker file must be a direct {suffix} child")
    if exists and (not value.is_file() or value.is_symlink()):
        raise ValueError(f"required worker file is absent: {value}")
    if not exists and value.exists():
        raise ValueError(f"worker output already exists: {value}")
    return value


def _cache(root: Path, path: Path, *, exists: bool) -> Path:
    """Require one worker-owned direct compilation-cache directory."""

    value = _safe_absolute(path)
    if value.parent != root or not value.name.startswith("xla-cache-"):
        raise ValueError("cache path is outside the worker identity")
    if exists and (not value.is_dir() or value.is_symlink()):
        raise ValueError("worker cache directory is absent")
    if not exists and value.exists():
        raise ValueError("worker cache target already exists")
    return value


def bind_identity(
    base: dict[str, Any],
    *,
    repo: Path,
    root: Path,
    output: Path,
    progress: Path,
    cache: Path,
    fixture: Path,
    capability: str,
) -> dict[str, Any]:
    """Bind a planned role to exact attempt paths and one secret capability."""

    role = base.get("worker_role")
    if role not in WORKER_ROLES:
        raise ValueError("unknown worker role")
    attempt = validate_attempt_root(root, repo, base["attempt_id"])
    _direct_file(attempt, output, ".json", exists=False)
    _direct_file(attempt, progress, ".progress.jsonl", exists=False)
    _cache(attempt, cache, exists=False)
    fixture_exists = role != "fixture"
    _direct_file(attempt, fixture, ".npz", exists=fixture_exists)
    fixture_sha256 = None
    fixture_byte_length = None
    if fixture_exists:
        fixture_bytes = fixture.read_bytes()
        fixture_sha256 = hashlib.sha256(fixture_bytes).hexdigest()
        fixture_byte_length = len(fixture_bytes)
        if (
            not common.exact_integer(base.get("fixture_byte_length"), positive=True)
            or base.get("fixture_sha256") != fixture_sha256
            or base.get("fixture_byte_length") != fixture_byte_length
        ):
            raise ValueError("fixture file differs from fixture-worker publication")
    value = dict(base)
    value.update(
        {
            "authorization_version": AUTHORIZATION_VERSION,
            "attempt_root": str(attempt),
            "worker_output_path": str(output),
            "worker_progress_path": str(progress),
            "compilation_cache_path": str(cache),
            "fixture_path": str(fixture),
            "fixture_sha256": fixture_sha256,
            "fixture_byte_length": fixture_byte_length,
            "capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
        }
    )
    return value


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    """Write one mode-0600 marker without replacing a target."""

    data = contract.canonical_bytes(payload) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if path.exists():
            path.unlink()
        raise


def create_marker(root: Path, repo: Path, attempt_id: str, capability: str) -> Path:
    """Create the attempt marker before authorizing its first worker."""

    attempt = validate_attempt_root(root, repo, attempt_id)
    marker = attempt / MARKER_NAME
    _write_new(
        marker,
        {
            "authorization_version": AUTHORIZATION_VERSION,
            "attempt_id": attempt_id,
            "attempt_root": str(attempt),
            "capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
            "identity_sha256": None,
        },
    )
    return marker


def authorize(marker: Path, capability: str, identity: dict[str, Any]) -> None:
    """Atomically authorize exactly one next worker identity."""

    root = Path(identity["attempt_root"])
    if marker != root / MARKER_NAME or not marker.is_file() or marker.is_symlink():
        raise ValueError("capability marker was substituted")
    previous = json.loads(marker.read_text(encoding="utf-8"))
    capability_sha = hashlib.sha256(capability.encode()).hexdigest()
    if (
        not common.exact_integer(previous.get("authorization_version"))
        or previous.get("authorization_version") != AUTHORIZATION_VERSION
        or previous.get("attempt_id") != identity.get("attempt_id")
        or previous.get("capability_sha256") != capability_sha
        or identity.get("capability_sha256") != capability_sha
    ):
        raise ValueError("capability no longer owns this attempt")
    payload = {
        **previous,
        "identity_sha256": _digest(identity),
        "sequence_index": identity.get("sequence_index"),
        "worker_role": identity.get("worker_role"),
        "worker_output_path": identity.get("worker_output_path"),
        "worker_progress_path": identity.get("worker_progress_path"),
        "fixture_path": identity.get("fixture_path"),
        "compilation_cache_path": identity.get("compilation_cache_path"),
    }
    temporary = marker.with_name(f".{marker.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(contract.canonical_bytes(payload).decode() + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, 0o600)
    os.replace(temporary, marker)


def validate_invocation(identity: dict[str, Any], role: str, repo: Path) -> None:
    """Authenticate paths and source identity before runtime import or NPZ load."""

    if role not in WORKER_ROLES or identity.get("worker_role") != role:
        raise ValueError("worker role differs from authorized identity")
    capability = os.environ.get(CAPABILITY_ENV)
    if not capability:
        raise ValueError("hidden worker requires a launcher capability")
    root = validate_attempt_root(
        Path(identity.get("attempt_root", "")), repo, identity.get("attempt_id", "")
    )
    marker = root / MARKER_NAME
    if not marker.is_file() or marker.is_symlink():
        raise ValueError("worker marker is absent")
    if stat.S_IMODE(marker.stat().st_mode) != 0o600:
        raise ValueError("worker marker permissions changed")
    value = json.loads(marker.read_text(encoding="utf-8"))
    expected = {
        "authorization_version": AUTHORIZATION_VERSION,
        "attempt_id": identity.get("attempt_id"),
        "attempt_root": str(root),
        "capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
        "identity_sha256": _digest(identity),
        "sequence_index": identity.get("sequence_index"),
        "worker_role": role,
        "worker_output_path": identity.get("worker_output_path"),
        "worker_progress_path": identity.get("worker_progress_path"),
        "fixture_path": identity.get("fixture_path"),
        "compilation_cache_path": identity.get("compilation_cache_path"),
    }
    if set(value) != set(expected) or not common.json_exact(value, expected):
        raise ValueError("marker does not authorize this complete identity")
    _direct_file(root, Path(identity["worker_output_path"]), ".json", exists=False)
    _direct_file(
        root,
        Path(identity["worker_progress_path"]),
        ".progress.jsonl",
        exists=False,
    )
    _cache(root, Path(identity["compilation_cache_path"]), exists=True)
    fixture_exists = role != "fixture"
    fixture = _direct_file(
        root, Path(identity["fixture_path"]), ".npz", exists=fixture_exists
    )
    if fixture_exists:
        data = fixture.read_bytes()
        if len(data) != identity.get("fixture_byte_length"):
            raise ValueError("fixture byte length changed")
        if hashlib.sha256(data).hexdigest() != identity.get("fixture_sha256"):
            raise ValueError("fixture digest changed")
    if os.environ.get("JAX_COMPILATION_CACHE_DIR") != identity["compilation_cache_path"]:
        raise ValueError("worker cache environment differs from identity")
