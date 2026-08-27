"""Pure worker authentication and imported-module ownership guards."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Mapping


OWNED_PREFIXES = (
    "jaxmarl",
    "llm_hanabi",
    "obl.obl_train.conventions.h_group",
)


def _canonical_digest(value: object) -> str:
    """Digest one JSON-native ownership record deterministically."""

    rendered = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode()).hexdigest()


def _module_record(contract, name: str, module, manifest: Mapping) -> dict:
    """Bind one imported module object to an exact manifested source file."""

    owner = getattr(module, "__file__", None)
    if not owner:
        raise ImportError(f"imported module {name} has no inspectable file owner")
    resolved = Path(owner).resolve(strict=True)
    label = contract.path_label(resolved)
    declared = manifest["executable_files"].get(label)
    if declared is None:
        raise ImportError(f"imported module {name} owner is not manifested: {resolved}")
    observed = contract.sha256_file(resolved)
    if observed != declared["sha256"]:
        raise ImportError(f"imported module {name} owner hash differs from manifest")
    return {"path": str(resolved), "label": label, "sha256": observed}


def imported_module_owners(contract, manifest: Mapping) -> dict[str, object]:
    """Authenticate decisive and transitively loaded authority modules."""

    expected = manifest["expected_module_owners"]
    records = {}
    for name, module in sorted(sys.modules.items()):
        owned = name == "legal_envelope_integrated_streaming_finalist" or any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in OWNED_PREFIXES
        )
        if owned and module is not None and getattr(module, "__file__", None):
            records[name] = _module_record(contract, name, module, manifest)
    missing = set(expected) - set(records)
    if missing:
        raise ImportError(f"required imported modules are absent: {sorted(missing)}")
    for name, label in expected.items():
        if records[name]["label"] != label:
            raise ImportError(f"module {name} resolved to {records[name]['label']}, not {label}")
    return {"modules": records, "sha256": _canonical_digest(records)}


def verify_environment_class_owner(contract, manifest: Mapping, environment) -> dict:
    """Authenticate the concrete Hanabi environment class implementation."""

    name = environment.__class__.__module__
    expected = "jaxmarl.environments.hanabi.hanabi"
    if name != expected or name not in sys.modules:
        raise ImportError(f"Hanabi environment class is owned by {name}, not {expected}")
    record = _module_record(contract, name, sys.modules[name], manifest)
    if record["label"] != manifest["expected_module_owners"][expected]:
        raise ImportError("Hanabi environment class source differs from manifest")
    return {"module": name, "class": environment.__class__.__qualname__, **record}


def read_supervisor_capability(
    descriptor: int, expected_sha256: str, expected_parent_pid: int
) -> None:
    """Consume the inherited one-shot capability before permitting writes."""

    if os.getppid() != expected_parent_pid:
        raise PermissionError("private worker parent PID is not the signed supervisor")
    try:
        try:
            payload = os.read(descriptor, 1_025)
        except OSError as error:
            raise PermissionError("private worker capability descriptor is invalid") from error
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass
    if not payload or len(payload) > 1_024:
        raise PermissionError("private worker capability is absent or malformed")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise PermissionError("private worker capability digest mismatch")


def validate_worker_paths(
    contract,
    spec_path: Path,
    child_path: Path,
    progress_path: Path,
    spec: Mapping,
    corpora: list[Path],
) -> tuple[Path, Path]:
    """Authenticate signed private paths before any worker evidence write."""

    protocol = spec.get("worker_protocol")
    if not isinstance(protocol, dict):
        raise ValueError("signed worker protocol is absent")
    expected = {
        "spec_path": spec_path,
        "child_result": child_path,
        "progress": progress_path,
    }
    for key, supplied in expected.items():
        declared = Path(protocol.get(key, "")).resolve(strict=False)
        if supplied.resolve(strict=False) != declared:
            raise ValueError(f"private worker {key} differs from signed request")
    temporary = Path(protocol.get("temporary_root", "")).resolve(strict=True)
    if (
        not temporary.is_dir()
        or not temporary.name.startswith("hsm-legal-envelope-")
        or contract.path_within(temporary, contract.REPO)
    ):
        raise ValueError("worker temporary root is not a safe supervisor directory")
    spec_resolved = spec_path.resolve(strict=True)
    child = contract.validate_output_path(child_path, corpora)
    progress = contract.validate_output_path(progress_path, corpora)
    if spec_resolved.parent != temporary:
        raise ValueError("signed worker specification is outside its temporary root")
    if child.parent != temporary or progress.parent != temporary:
        raise ValueError("worker evidence paths are outside their temporary root")
    if child.exists() or progress.exists():
        raise FileExistsError("worker evidence targets must be fresh")
    distinct = {spec_resolved, child, progress, *(path.resolve() for path in corpora)}
    if len(distinct) != 3 + len(corpora):
        raise ValueError("worker output, progress, spec, and corpora must be distinct")
    return child, progress
