"""Import-light validation for atomically published durable raw evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tarfile
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common


def _integer(value: Any, *, positive: bool = False) -> bool:
    """Recognize exact JSON integers while rejecting Booleans."""

    return common.exact_integer(value, positive=positive)


def _sha(value: Any) -> bool:
    """Recognize one lowercase SHA-256 digest."""

    return common.sha256_digest(value)


def _manifest(value: Any, errors: list[str]) -> dict[str, Any]:
    """Validate the exact raw-member manifest and its canonical digest."""

    if not isinstance(value, dict) or set(value) != {
        "files", "file_count", "manifest_sha256"
    }:
        errors.append("raw.manifest.exact_keys")
        return {}
    files = value.get("files")
    if (
        not isinstance(files, dict)
        or not _integer(value.get("file_count"))
        or value.get("file_count") != len(files)
    ):
        errors.append("raw.manifest.file_count")
        files = {}
    for name, row in files.items():
        valid = (
            isinstance(name, str)
            and bool(name)
            and Path(name).name == name
            and isinstance(row, dict)
            and set(row) == {"sha256", "byte_length"}
            and _sha(row.get("sha256"))
            and _integer(row.get("byte_length"))
            and row.get("byte_length") >= 0
        )
        if not valid:
            errors.append(f"raw.manifest.file.{name}")
    digest_value = dict(value)
    observed = digest_value.pop("manifest_sha256", None)
    if observed != contract.canonical_sha256(digest_value):
        errors.append("raw.manifest.digest")
    return files


def _expected_members(progress: dict, files: dict, errors: list[str]) -> set[str]:
    """Bind every wrapper's durable members to worker and progress digests."""

    expected = set()
    for role, wrappers in progress.items():
        for index, wrapper in enumerate(wrappers):
            durable = wrapper.get("durable_artifacts")
            if not isinstance(durable, dict) or set(durable) != {
                "worker_output", "worker_progress", "fixture"
            }:
                errors.append(f"raw.{role}.{index}.durable_keys")
                continue
            names = [
                durable.get("worker_output"),
                durable.get("worker_progress"),
                durable.get("fixture"),
            ]
            if not all(isinstance(name, str) and Path(name).name == name for name in names):
                errors.append(f"raw.{role}.{index}.durable_names")
                continue
            output_name, progress_name, fixture_name = names
            expected.update(names)
            output_expected = {
                "sha256": wrapper.get("worker_artifact_sha256"),
                "byte_length": wrapper.get("worker_artifact_byte_length"),
            }
            operational = wrapper.get("operational_progress", {})
            progress_expected = {
                "sha256": operational.get("artifact_sha256"),
                "byte_length": operational.get("artifact_byte_length"),
            }
            if role == "fixture":
                result = wrapper.get("payload", {}).get("result", {})
                fixture_expected = {
                    "sha256": result.get("fixture_sha256"),
                    "byte_length": result.get("fixture_byte_length"),
                }
            else:
                identity = wrapper.get("identity", {})
                fixture_expected = {
                    "sha256": identity.get("fixture_sha256"),
                    "byte_length": identity.get("fixture_byte_length"),
                }
            bindings = (
                (output_name, output_expected),
                (progress_name, progress_expected),
                (fixture_name, fixture_expected),
            )
            for name, expected_row in bindings:
                if not common.json_exact(files.get(name), expected_row):
                    errors.append(f"raw.{role}.{index}.digest_binding.{name}")
    return expected


def _expected_partial_members(progress: dict, files: dict, errors: list[str]) -> set[str]:
    """Bind only safely published members retained by an incomplete campaign."""

    expected = set()
    for role, wrappers in progress.items():
        for index, wrapper in enumerate(wrappers):
            durable = wrapper.get("durable_artifacts")
            if not isinstance(durable, dict) or set(durable) != {
                "worker_output", "worker_progress", "fixture"
            }:
                errors.append(f"raw.failure.{role}.{index}.durable_keys")
                continue
            operational = wrapper.get("operational_progress", {})
            result = wrapper.get("payload", {}).get("result", {})
            identity = wrapper.get("identity", {})
            bindings = {
                "worker_output": {
                    "sha256": wrapper.get("worker_artifact_sha256"),
                    "byte_length": wrapper.get("worker_artifact_byte_length"),
                },
                "worker_progress": {
                    "sha256": operational.get("artifact_sha256"),
                    "byte_length": operational.get("artifact_byte_length"),
                },
                "fixture": {
                    "sha256": (
                        result.get("fixture_sha256") if role == "fixture"
                        else identity.get("fixture_sha256")
                    ),
                    "byte_length": (
                        result.get("fixture_byte_length") if role == "fixture"
                        else identity.get("fixture_byte_length")
                    ),
                },
            }
            for kind, name in durable.items():
                if name is None:
                    continue
                if not isinstance(name, str) or Path(name).name != name:
                    errors.append(f"raw.failure.{role}.{index}.{kind}.name")
                    continue
                expected.add(name)
                if not common.json_exact(files.get(name), bindings[kind]):
                    errors.append(f"raw.failure.{role}.{index}.{kind}.binding")
    return expected


def _verify_tar(path: Path, files: dict, errors: list[str]) -> None:
    """Read every regular tar member and rehash its uncompressed bytes."""

    try:
        if not path.is_file() or path.is_symlink():
            errors.append("raw.archive.absent_or_symlink")
            return
        with tarfile.open(path, mode="r:") as archive:
            members = archive.getmembers()
            if (
                any(not member.isfile() or Path(member.name).name != member.name for member in members)
                or {member.name for member in members} != set(files)
                or len(members) != len(files)
            ):
                errors.append("raw.archive.member_set")
                return
            for member in members:
                stream = archive.extractfile(member)
                data = stream.read() if stream is not None else b""
                observed = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "byte_length": len(data),
                }
                if not common.json_exact(observed, files[member.name]):
                    errors.append(f"raw.archive.member_digest.{member.name}")
    except Exception as error:
        errors.append(f"raw.archive.exception.{type(error).__name__}")


def validate_archive(
    payload: dict,
    progress: dict,
    verify_files: bool,
    *,
    artifact_path: Path | None = None,
) -> list[str]:
    """Validate complete raw-archive fields, bindings, and optional bytes."""

    errors: list[str] = []
    files = _manifest(payload.get("raw_artifact_manifest"), errors)
    if payload.get("raw_artifact_manifest_sha256") != payload.get(
        "raw_artifact_manifest", {}
    ).get("manifest_sha256"):
        errors.append("raw.manifest.top_binding")
    expected = _expected_members(progress, files, errors)
    if expected != set(files):
        errors.append("raw.manifest.unreferenced_or_missing_member")
    archive_path = payload.get("raw_artifact_archive")
    expected_path = (
        artifact_path.with_name(f"{artifact_path.stem}.raw.tar")
        if artifact_path is not None else None
    )
    valid_header = (
        isinstance(archive_path, str)
        and Path(archive_path).is_absolute()
        and (expected_path is None or Path(archive_path) == expected_path)
        and _sha(payload.get("raw_artifact_archive_sha256"))
        and _integer(payload.get("raw_artifact_archive_byte_length"), positive=True)
    )
    if not valid_header:
        errors.append("raw.archive.header")
        return errors
    if verify_files:
        path = Path(archive_path)
        _verify_tar(path, files, errors)
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            if (
                len(data) != payload.get("raw_artifact_archive_byte_length")
                or hashlib.sha256(data).hexdigest()
                != payload.get("raw_artifact_archive_sha256")
            ):
                errors.append("raw.archive.top_digest")
    return errors


def validate_optional_failure_archive(
    payload: dict,
    progress: dict,
    verify_files: bool,
    *,
    artifact_path: Path | None = None,
) -> list[str]:
    """Validate a failure archive when publication reached that safe boundary."""

    fields = (
        payload.get("raw_artifact_archive_sha256"),
        payload.get("raw_artifact_archive_byte_length"),
        payload.get("raw_artifact_manifest"),
        payload.get("raw_artifact_manifest_sha256"),
    )
    errors: list[str] = []
    archive_path = payload.get("raw_artifact_archive")
    expected_path = (
        artifact_path.with_name(f"{artifact_path.stem}.raw.tar")
        if artifact_path is not None else None
    )
    if not (
        isinstance(archive_path, str)
        and Path(archive_path).is_absolute()
        and (expected_path is None or Path(archive_path) == expected_path)
    ):
        errors.append("raw.failure.archive_path")
    if all(value is None for value in fields):
        if any(
            wrapper.get("durable_artifacts") is not None
            for wrappers in progress.values()
            for wrapper in wrappers
            if isinstance(wrapper, dict)
        ):
            errors.append("raw.failure.absent_archive_has_durable_claims")
        return errors
    files = _manifest(payload.get("raw_artifact_manifest"), errors)
    expected = _expected_partial_members(progress, files, errors)
    if expected != set(files):
        errors.append("raw.failure.unreferenced_or_missing_member")
    manifest = payload.get("raw_artifact_manifest", {})
    if payload.get("raw_artifact_manifest_sha256") != manifest.get("manifest_sha256"):
        errors.append("raw.failure.manifest_top_binding")
    if not (
        isinstance(archive_path, str)
        and Path(archive_path).is_absolute()
        and (expected_path is None or Path(archive_path) == expected_path)
        and _sha(payload.get("raw_artifact_archive_sha256"))
        and _integer(payload.get("raw_artifact_archive_byte_length"), positive=True)
    ):
        errors.append("raw.failure.archive_header")
        return errors
    if verify_files:
        path = Path(archive_path)
        _verify_tar(path, files, errors)
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            if (
                len(data) != payload.get("raw_artifact_archive_byte_length")
                or hashlib.sha256(data).hexdigest()
                != payload.get("raw_artifact_archive_sha256")
            ):
                errors.append("raw.failure.archive_top_digest")
    return errors
