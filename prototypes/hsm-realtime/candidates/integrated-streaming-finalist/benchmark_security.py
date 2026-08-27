"""Import-light, single-use authorization for hidden benchmark workers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any


CAPABILITY_ENV = "HSM_FINALIST_BENCH_WORKER_CAPABILITY"
MARKER_NAME = ".worker-capability.json"
AUTHORIZATION_VERSION = 1


def canonical_digest(value: Any) -> str:
    """Hash one JSON value with the worker identity encoding."""

    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _canonical_path(path: Path) -> Path:
    """Require an absolute normalized path with no symlink component."""

    absolute = path.absolute()
    resolved = path.resolve(strict=False)
    if path != absolute or resolved != absolute:
        raise ValueError(f"path is not absolute, normalized, and symlink-free: {path}")
    cursor = resolved
    while cursor != cursor.parent:
        if cursor.exists() and cursor.is_symlink():
            raise ValueError(f"symlink path component rejected: {cursor}")
        cursor = cursor.parent
    return resolved


def validate_attempt_root(root: Path, repo: Path, attempt_id: str) -> Path:
    """Require one narrow launcher-created root outside the repository."""

    value = _canonical_path(root)
    repository = repo.resolve()
    if not value.is_dir() or value.is_symlink() or len(value.parts) < 4:
        raise ValueError("attempt root must be an existing narrow real directory")
    if not value.name.startswith(f"hsm-finalist-{attempt_id}-"):
        raise ValueError("attempt root name is not bound to the attempt ID")
    try:
        value.relative_to(repository)
    except ValueError:
        pass
    else:
        raise ValueError("attempt root may not be inside the repository or .git")
    return value


def _direct_child(root: Path, path: Path, suffix: str, *, existing: bool) -> Path:
    """Require one exact direct child with the requested existence state."""

    value = _canonical_path(path)
    if value.parent != root or value.suffix != suffix:
        raise ValueError(f"worker path must be a direct {suffix} child of attempt root")
    if existing:
        if not value.is_file() or value.is_symlink():
            raise ValueError(f"required worker input is not a regular file: {value}")
    elif value.exists():
        raise ValueError(f"worker target already exists: {value}")
    return value


def _cache_child(root: Path, path: Path, *, existing: bool) -> Path:
    """Require one exact direct cache directory with no preexisting contents."""

    value = _canonical_path(path)
    if value.parent != root or not value.name.startswith("xla-cache-"):
        raise ValueError("compilation cache is not an attempt-root direct child")
    if existing:
        if not value.is_dir() or value.is_symlink() or any(value.iterdir()):
            raise ValueError("worker cache must be a new empty real directory")
    elif value.exists():
        raise ValueError("worker cache target already exists")
    return value


def bind_identity(
    identity: dict[str, Any],
    *,
    repo: Path,
    attempt_root: Path,
    output: Path,
    cache: Path,
    fixture: Path,
    fixture_is_output: bool,
    fixture_byte_length: int | None,
    capability: str,
) -> dict[str, Any]:
    """Return a supervisor-owned identity with exact paths and capability hash."""

    root = validate_attempt_root(attempt_root, repo, identity["attempt_id"])
    output_path = _direct_child(root, output, ".json", existing=False)
    cache_path = _cache_child(root, cache, existing=False)
    fixture_path = _direct_child(
        root, fixture, ".pkl", existing=not fixture_is_output
    )
    if fixture_is_output and fixture_byte_length is not None:
        raise ValueError("fixture output cannot have a prior byte length")
    if not fixture_is_output and (
        type(fixture_byte_length) is not int or fixture_byte_length <= 0
    ):
        raise ValueError("fixture input byte length must be supervisor-owned")
    value = dict(identity)
    value.update(
        {
            "worker_authorization_version": AUTHORIZATION_VERSION,
            "attempt_root": str(root),
            "worker_output_path": str(output_path),
            "compilation_cache_path": str(cache_path),
            "fixture_output_path": str(fixture_path) if fixture_is_output else None,
            "fixture_input_path": None if fixture_is_output else str(fixture_path),
            "fixture_byte_length": fixture_byte_length,
            "worker_capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
        }
    )
    return value


def _write_marker_new(path: Path, payload: dict[str, Any]) -> None:
    """Create the initial capability marker without replacing a target."""

    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if path.exists():
            path.unlink()
        raise


def create_capability_marker(
    attempt_root: Path, repo: Path, attempt_id: str, capability: str
) -> Path:
    """Create one launcher-owned marker before any hidden worker can run."""

    root = validate_attempt_root(attempt_root, repo, attempt_id)
    marker = root / MARKER_NAME
    payload = {
        "authorization_version": AUTHORIZATION_VERSION,
        "attempt_id": attempt_id,
        "attempt_root": str(root),
        "capability_sha256": hashlib.sha256(capability.encode()).hexdigest(),
        "authorized_identity_sha256": None,
    }
    _write_marker_new(marker, payload)
    return marker


def authorize_identity(marker: Path, capability: str, identity: dict[str, Any]) -> None:
    """Atomically replace the marker with one exact next-worker authorization."""

    root = Path(identity["attempt_root"])
    if marker != root / MARKER_NAME or not marker.is_file() or marker.is_symlink():
        raise ValueError("capability marker identity changed")
    previous = json.loads(marker.read_text(encoding="utf-8"))
    capability_sha = hashlib.sha256(capability.encode()).hexdigest()
    if (
        previous.get("attempt_id") != identity.get("attempt_id")
        or previous.get("attempt_root") != str(root)
        or previous.get("capability_sha256") != capability_sha
        or identity.get("worker_capability_sha256") != capability_sha
    ):
        raise ValueError("capability marker does not own this attempt")
    payload = {
        **previous,
        "authorized_identity_sha256": canonical_digest(identity),
        "authorized_sequence_index": identity.get("sequence_index"),
        "authorized_worker_role": identity.get("worker_role"),
        "worker_output_path": identity.get("worker_output_path"),
        "fixture_input_path": identity.get("fixture_input_path"),
        "fixture_output_path": identity.get("fixture_output_path"),
        "compilation_cache_path": identity.get("compilation_cache_path"),
    }
    temporary = marker.with_name(f".{marker.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, 0o600)
    os.replace(temporary, marker)


def _validate_marker(identity: dict[str, Any], capability: str) -> Path:
    """Authenticate one single-use marker against the complete identity."""

    root = Path(identity["attempt_root"])
    marker = root / MARKER_NAME
    if not marker.is_file() or marker.is_symlink():
        raise ValueError("launcher capability marker is absent or unsafe")
    if stat.S_IMODE(marker.stat().st_mode) != 0o600:
        raise ValueError("launcher capability marker permissions changed")
    value = json.loads(marker.read_text(encoding="utf-8"))
    expected_sha = hashlib.sha256(capability.encode()).hexdigest()
    expected = {
        "authorization_version": AUTHORIZATION_VERSION,
        "attempt_id": identity.get("attempt_id"),
        "attempt_root": str(root),
        "capability_sha256": expected_sha,
        "authorized_identity_sha256": canonical_digest(identity),
        "authorized_sequence_index": identity.get("sequence_index"),
        "authorized_worker_role": identity.get("worker_role"),
        "worker_output_path": identity.get("worker_output_path"),
        "fixture_input_path": identity.get("fixture_input_path"),
        "fixture_output_path": identity.get("fixture_output_path"),
        "compilation_cache_path": identity.get("compilation_cache_path"),
    }
    if any(value.get(name) != expected_value for name, expected_value in expected.items()):
        raise ValueError("worker authorization marker does not match identity")
    if identity.get("worker_capability_sha256") != expected_sha:
        raise ValueError("worker capability does not match identity")
    return marker


def validate_worker_invocation(args: Any, role: str, repo: Path) -> None:
    """Reject unsafe direct worker paths before candidate import or pickle load."""

    identity = args.identity
    capability = os.environ.get(CAPABILITY_ENV)
    if not capability:
        raise ValueError("hidden worker mode requires launcher capability")
    root = validate_attempt_root(
        Path(identity.get("attempt_root", "")), repo, identity.get("attempt_id", "")
    )
    _validate_marker(identity, capability)
    output = _direct_child(root, args.output, ".json", existing=False)
    cache = _cache_child(
        root, Path(identity.get("compilation_cache_path", "")), existing=True
    )
    if str(output) != identity.get("worker_output_path"):
        raise ValueError("worker output differs from authorized identity")
    if os.environ.get("JAX_COMPILATION_CACHE_DIR") != str(cache):
        raise ValueError("worker cache environment differs from identity")
    if role == "fixture":
        fixture = _direct_child(root, args.fixture_output, ".pkl", existing=False)
        if str(fixture) != identity.get("fixture_output_path"):
            raise ValueError("fixture output differs from authorized identity")
        return
    fixture = _direct_child(root, args.fixture_input, ".pkl", existing=True)
    if str(fixture) != identity.get("fixture_input_path"):
        raise ValueError("fixture input differs from authorized identity")
    if fixture.stat().st_size != identity.get("fixture_byte_length"):
        raise ValueError("fixture input byte length changed before unpickle")
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != args.fixture_sha256:
        raise ValueError("fixture input digest changed before unpickle")


def fixture_observation(identity: dict[str, Any]) -> dict[str, Any]:
    """Independently hash the exact authorized fixture worker output."""

    path = Path(identity.get("fixture_output_path", ""))
    if not path.is_file() or path.is_symlink():
        return {"path": str(path), "sha256": None, "byte_length": None}
    data = path.read_bytes()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "byte_length": len(data),
    }
