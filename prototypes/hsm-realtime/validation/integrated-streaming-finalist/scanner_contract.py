"""Pure controller, provenance, and aggregation contract for the scanner.

This module intentionally imports only the Python standard library.  The
supervisor can therefore hash the complete declared executable closure before
starting a worker that imports JAX, JAXMARL, protected HSM code, or candidates.
"""

from __future__ import annotations

import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import site
import subprocess
import sys
import time
from typing import Mapping, Sequence


SCHEMA = "hsm-integrated-streaming-legal-envelope-v1"
PROGRESS_SCHEMA = "hsm-integrated-streaming-legal-envelope-progress-v1"
FAILURE_SCHEMA = "hsm-integrated-streaming-legal-envelope-failure-v1"
FAILURE_STATUS = "FAILED_DIAGNOSTIC_NO_POSITIVE_EVIDENCE"
SUCCESS_STATUS = (
    "FINITE_CORPUS_CANDIDATE_WORK_SAMPLE_NOT_LATENCY_OR_PROTECTED_PARITY"
)
BACKEND_UNSUPPORTED = -1
BACKEND_SCALAR = 0
BACKEND_AXIS_STREAM = 1
BACKEND_PAIR = 2
SUPPORTED_BACKENDS = (
    BACKEND_SCALAR,
    BACKEND_AXIS_STREAM,
    BACKEND_PAIR,
)
BACKEND_NAMES = {
    BACKEND_UNSUPPORTED: "unsupported",
    BACKEND_SCALAR: "scalar",
    BACKEND_AXIS_STREAM: "axis_stream",
    BACKEND_PAIR: "pair",
}
ACCEPTANCE_FIELDS = (
    "accepted", "physical_actor_valid", "physical_actor", "archive_actor",
    "roster_mapping_valid", "acting_roster_player", "action_in_range",
    "authority_action_legal", "chronology_valid", "pre_authority_turn",
    "post_authority_turn", "pre_transition_count", "post_transition_count",
    "post_physical_actor", "post_archive_actor", "post_actor_valid",
    "authority_advanced_once", "archive_advanced_once", "same_action_archived",
    "archived_action_id", "returned_episode", "terminal_state_matches",
    "archive_consistent",
)

HERE = Path(__file__).resolve().parent
_MANIFEST_STABILITY_PATH = HERE / "scanner_manifest.py"
_MANIFEST_STABILITY_NAME = "streaming_scanner_manifest_stability"
manifest_stability = sys.modules.get(_MANIFEST_STABILITY_NAME)
if manifest_stability is not None:
    _loaded_manifest_stability = Path(
        getattr(manifest_stability, "__file__", "")
    ).resolve()
    if _loaded_manifest_stability != _MANIFEST_STABILITY_PATH.resolve():
        raise ImportError(
            f"module {_MANIFEST_STABILITY_NAME} is owned by "
            f"{_loaded_manifest_stability}, not {_MANIFEST_STABILITY_PATH}"
        )
else:
    _manifest_stability_spec = importlib.util.spec_from_file_location(
        _MANIFEST_STABILITY_NAME, _MANIFEST_STABILITY_PATH
    )
    if _manifest_stability_spec is None or _manifest_stability_spec.loader is None:
        raise ImportError(_MANIFEST_STABILITY_PATH)
    manifest_stability = importlib.util.module_from_spec(_manifest_stability_spec)
    sys.modules[_MANIFEST_STABILITY_NAME] = manifest_stability
    _manifest_stability_spec.loader.exec_module(manifest_stability)
HSM_REALTIME = HERE.parents[1]
REPO = HERE.parents[3]
CANDIDATES = HSM_REALTIME / "candidates"
FINALIST = CANDIDATES / "integrated-streaming-finalist"
FINALIST_INTEGRATED_SHA256 = (
    "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088"
)
MAX_CORPUS = HSM_REALTIME / "validation" / "max-history-corpus" / "corpus.json"
PRESET_CORPUS = (
    REPO
    / "src/obl/obl_train/conventions/h_group/profiler/data"
    / "preset_game_corpus_v1.json"
)

COMPONENT_DIRECTORIES = (
    "chronology-retained",
    "chronology-direct",
    "frontier-subset-dp",
    "historical-factorized",
    "historical-derived-streaming",
    "integrated-dense-engine",
    "integrated-retained-factorized",
    "dense-physical-mask",
    "sparse-rectangle-backend",
    "final-streaming-classifier",
)
WORK_FIELDS = (
    "license_count",
    "predicate_set_count",
    "rectangle_count",
    "scan_cost",
    "max_axis_scan_width",
    "disabled_source_count",
    "historical_pass_count",
)
STAGE_FLAGS = (
    "action_valid",
    "protocol_valid",
    "chronology_exact",
    "direct_context_valid",
    "accepted_complete",
    "historical_valid",
    "historical_complete",
    "current_complete",
    "compact_complete",
    "plan_complete",
    "context_canonical",
    "frame_matches",
    "all_false_plan",
    "license_semantic_gate_valid",
    "program_valid",
    "result_state_tree_structure_matches_private",
    "result_state_matches_private_adoption",
    "same_call_projection_matches",
)
ENVIRONMENT_FLAGS = (
    "JAX_ENABLE_X64",
    "JAX_PLATFORM_NAME",
    "XLA_FLAGS",
    "OMP_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "PYTHONHOME",
    "VIRTUAL_ENV",
)


def sha256_bytes(value: bytes) -> str:
    """Return a lowercase SHA-256 digest for bytes."""

    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash one required regular file without following a changing label."""

    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"manifest input is not a regular file: {resolved}")
    return sha256_bytes(resolved.read_bytes())


def path_within(path: Path, root: Path) -> bool:
    """Return whether a possibly nonexistent path resolves beneath a root."""

    candidate = path.resolve(strict=False)
    owner = root.resolve(strict=False)
    try:
        return os.path.commonpath((str(candidate), str(owner))) == str(owner)
    except ValueError:
        return False


def path_label(path: Path) -> str:
    """Label repository paths relatively and external paths unambiguously."""

    resolved = path.resolve(strict=False)
    try:
        return str(resolved.relative_to(REPO))
    except ValueError:
        return f"external:{resolved}"


def jaxmarl_inventory() -> tuple[Path, tuple[Path, ...], str]:
    """Locate JAXMARL authority sources without importing ``jaxmarl``."""

    distribution = importlib.metadata.distribution("jaxmarl")
    located = []
    for item in distribution.files or ():
        parts = item.parts
        include = (
            parts[0] == "jaxmarl" and item.suffix == ".py"
            or parts[0].endswith(".dist-info")
            and parts[-1] in {"METADATA", "RECORD", "direct_url.json"}
        )
        if include:
            resolved = Path(distribution.locate_file(item)).resolve(strict=True)
            if resolved.is_file():
                located.append(resolved)
    required = {"jaxmarl/__init__.py", "jaxmarl/registration.py"}
    labels = {
        "/".join(path.parts[-2:])
        for path in located
        if path.name in {"__init__.py", "registration.py"}
    }
    if not required.issubset(labels):
        raise ValueError("JAXMARL registration dispatch is absent from manifest")
    package_root = next(
        path.parent for path in located if path.name == "registration.py"
    )
    return package_root, tuple(sorted(set(located))), distribution.version


def _site_roots() -> tuple[Path, ...]:
    """Return every configured package-resolution root without imports."""

    roots = []
    try:
        roots.extend(site.getsitepackages())
    except AttributeError:
        pass
    user = site.getusersitepackages()
    roots.extend(user if isinstance(user, list) else [user])
    return tuple(
        dict.fromkeys(Path(value).resolve(strict=False) for value in roots if value)
    )


def resolution_files() -> tuple[Path, ...]:
    """Inventory loaded customization files and every active ``.pth`` file."""

    files = []
    for root in _site_roots():
        if root.is_dir():
            for path in root.glob("*.pth"):
                if not path.is_file():
                    continue
                files.append(path.resolve())
                paired = path.with_suffix(".py")
                if paired.is_file():
                    files.append(paired.resolve())
    for name in ("sitecustomize", "usercustomize"):
        module = sys.modules.get(name)
        owner = getattr(module, "__file__", None) if module else None
        if owner and Path(owner).is_file():
            files.append(Path(owner).resolve())
    return tuple(sorted(set(files)))


def expected_module_owners(jaxmarl_root: Path) -> dict[str, str]:
    """Map decisive imported module names to exact manifested source labels."""

    h_group = REPO / "src/obl/obl_train/conventions/h_group"
    llm = REPO / "src/llm_hanabi"
    paths = {
        "legal_envelope_integrated_streaming_finalist": FINALIST / "integrated.py",
        "jaxmarl": jaxmarl_root / "__init__.py",
        "jaxmarl.registration": jaxmarl_root / "registration.py",
        "jaxmarl.environments.hanabi.hanabi": (
            jaxmarl_root / "environments/hanabi/hanabi.py"
        ),
        "jaxmarl.environments.hanabi.hanabi_game": (
            jaxmarl_root / "environments/hanabi/hanabi_game.py"
        ),
        "llm_hanabi": llm / "__init__.py",
        "llm_hanabi.game_seed": llm / "game_seed.py",
        "llm_hanabi.game_seed_contract": llm / "game_seed_contract.py",
        "obl.obl_train.conventions.h_group.profiler.preset": (
            h_group / "profiler/preset.py"
        ),
        "obl.obl_train.conventions.h_group.profiler.transition": (
            h_group / "profiler/transition.py"
        ),
        "obl.obl_train.conventions.h_group.profiler.trusted_preset_games": (
            h_group / "profiler/trusted_preset_games.py"
        ),
        "obl.obl_train.conventions.h_group.replay": h_group / "replay/__init__.py",
        "obl.obl_train.conventions.h_group.replay.limits": (
            h_group / "replay/limits.py"
        ),
        "obl.obl_train.conventions.h_group.solver.plan_compilation": (
            h_group / "solver/plan_compilation.py"
        ),
        "obl.obl_train.conventions.h_group.solver.vocabulary": (
            h_group / "solver/vocabulary.py"
        ),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"required imported-module owner is absent: {missing}")
    return {name: path_label(path) for name, path in sorted(paths.items())}


def python_resolution_coordinate() -> dict[str, object]:
    """Bind ordered resolution inputs that can redirect Python imports."""

    customization = {}
    for name in ("sitecustomize", "usercustomize"):
        module = sys.modules.get(name)
        owner = getattr(module, "__file__", None) if module else None
        customization[name] = {
            "loaded": module is not None,
            "path": path_label(Path(owner)) if owner else None,
        }
    return {
        "sys_path": [str(Path(value or Path.cwd()).resolve()) for value in sys.path],
        "meta_path": manifest_stability.meta_path_coordinate(
            path_label, sha256_file
        ),
        "site_roots": [str(path) for path in _site_roots()],
        "site_enable_user_site": site.ENABLE_USER_SITE,
        "python_no_user_site_flag": sys.flags.no_user_site,
        "customization_modules": customization,
        "resolution_files": [
            {"path": path_label(path), "sha256": sha256_file(path)}
            for path in resolution_files()
        ],
    }


def _tree_files(root: Path, suffixes: frozenset[str]) -> list[Path]:
    """Collect regular manifest files with deterministic ordering."""

    if not root.resolve(strict=True).is_dir():
        raise ValueError(f"manifest source directory is absent: {root}")
    return sorted(
        path.resolve(strict=True)
        for path in root.rglob("*")
        if path.is_file() and path.suffix in suffixes
    )


def manifest_inventory(corpora: Sequence[Path]) -> dict[Path, set[str]]:
    """Return the complete declared scanner execution and input closure."""

    inventory: dict[Path, set[str]] = {}

    def add(path: Path, category: str) -> None:
        resolved = path.resolve(strict=True)
        inventory.setdefault(resolved, set()).add(category)

    for path in _tree_files(HERE, frozenset({".py", ".md", ".json"})):
        add(path, "scanner")
    for path in _tree_files(FINALIST, frozenset({".py", ".md", ".json"})):
        add(path, "finalist")
    for name in COMPONENT_DIRECTORIES:
        for path in _tree_files(
            CANDIDATES / name, frozenset({".py", ".md", ".json"})
        ):
            add(path, f"component:{name}")
    protected = REPO / "src/obl/obl_train/conventions/h_group"
    for path in _tree_files(protected, frozenset({".py", ".json"})):
        add(path, "protected_hsm")
    for path in (
        REPO / "src/llm_hanabi/__init__.py",
        REPO / "src/llm_hanabi/game_seed.py",
        REPO / "src/llm_hanabi/game_seed_contract.py",
        REPO / "AGENTS.md",
        REPO / "CONTEXT.md",
        REPO / "pyproject.toml",
        REPO / "uv.lock",
        REPO / "docs/reference/hsm-runtime-complexity-audit.md",
        REPO
        / "docs/adr"
        / "0024-h-group-supports-three-workflows-through-two-semantic-operations.md",
    ):
        add(path, "repository_contract")
    _, jaxmarl_paths, _ = jaxmarl_inventory()
    for path in jaxmarl_paths:
        add(path, "jaxmarl_authority")
    for path in resolution_files():
        add(path, "python_resolution")
    for path in corpora:
        add(path, "consumed_corpus")
    return inventory


def _git(*arguments: str) -> str:
    """Return one exact read-only Git result."""

    result = subprocess.run(
        ("git", *arguments),
        cwd=REPO,
        check=True,
        capture_output=True,
        text=False,
    )
    return result.stdout.decode("utf-8", errors="surrogateescape").rstrip("\n")


def _git_coordinate() -> dict[str, object]:
    """Bind commit, branch, dirty listing, and binary diff bytes."""

    diff = subprocess.run(
        ("git", "diff", "--binary", "HEAD", "--"),
        cwd=REPO,
        check=True,
        capture_output=True,
    ).stdout
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("branch", "--show-current"),
        "status_porcelain_v1": _git(
            "status", "--porcelain=v1", "--untracked-files=all"
        ).splitlines(),
        "tracked_diff_sha256": sha256_bytes(diff),
    }


def build_manifest(
    corpora: Sequence[Path], *, invocation: Sequence[str], role: str
) -> dict[str, object]:
    """Hash the source/input closure and stable process coordinate."""

    inventory = manifest_inventory(corpora)
    files = {
        path_label(path): {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "categories": sorted(categories),
        }
        for path, categories in sorted(inventory.items(), key=lambda item: str(item[0]))
    }
    finalist_label = path_label(FINALIST / "integrated.py")
    if files[finalist_label]["sha256"] != FINALIST_INTEGRATED_SHA256:
        raise ValueError("current finalist integrated.py differs from frozen hash")
    executable_files = {
        label: value
        for label, value in files.items()
        if not label.endswith(".md") or "consumed_corpus" in value["categories"]
    }
    jaxmarl_root, _, jaxmarl_version = jaxmarl_inventory()
    module_owners = expected_module_owners(jaxmarl_root)
    missing_owners = set(module_owners.values()) - set(executable_files)
    if missing_owners:
        raise ValueError(f"module owners absent from executable manifest: {missing_owners}")
    coordinate = {
        "executable_files": executable_files,
        "git": _git_coordinate(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "python_executable": str(Path(sys.executable).resolve()),
            "cwd": str(Path.cwd().resolve()),
            "environment_flags": {
                name: os.environ.get(name) for name in ENVIRONMENT_FLAGS
            },
            "distribution_versions": {
                name: importlib.metadata.version(name)
                for name in (
                    "chex",
                    "distrax",
                    "flax",
                    "gymnax",
                    "jax",
                    "jaxlib",
                    "jaxmarl",
                    "numpy",
                )
            },
        },
        "jaxmarl": {
            "version": jaxmarl_version,
            "package_root": path_label(jaxmarl_root),
            "registration_manifested": any(
                label.endswith("jaxmarl/registration.py") for label in files
            ),
        },
        "python_resolution": python_resolution_coordinate(),
        "expected_module_owners": module_owners,
        "corpus_labels": [path_label(path) for path in corpora],
    }
    rendered = json.dumps(coordinate, sort_keys=True, separators=(",", ":"))
    return {
        **coordinate,
        "files": files,
        "narrative_files": {
            label: value
            for label, value in files.items()
            if label.endswith(".md") and "consumed_corpus" not in value["categories"]
        },
        "coordinate_sha256": sha256_bytes(rendered.encode()),
        "role": role,
        "invocation": list(invocation),
        "observed_unix_ns": time.time_ns(),
    }


def prepare_worker_manifest(
    corpora: Sequence[Path],
    *,
    invocation: Sequence[str],
    expected_coordinate_sha256: str,
):
    """Capture the worker baseline and a zero-input post-runtime revalidator."""

    return manifest_stability.prepare_post_runtime_guard(
        build_manifest,
        tuple(corpora),
        tuple(invocation),
        expected_coordinate_sha256,
    )


def forbidden_output_roots(corpora: Sequence[Path]) -> tuple[Path, ...]:
    """Return roots beneath which evidence output must never be written."""

    jaxmarl_root, _, _ = jaxmarl_inventory()
    roots = [
        REPO,
        jaxmarl_root,
    ]
    return tuple(dict.fromkeys(path.resolve(strict=False) for path in roots))


def validate_output_path(path: Path, corpora: Sequence[Path]) -> Path:
    """Reject output beneath any source, candidate, authority, or corpus root."""

    resolved = path.resolve(strict=False)
    if resolved == resolved.parent:
        raise ValueError("output must name a file, not a filesystem root")
    if path.suffix != ".json":
        raise ValueError("output must use a .json suffix")
    if path.is_symlink() or path.exists() and not path.is_file():
        raise ValueError("output must be a regular file path, not a link or directory")
    for root in forbidden_output_roots(corpora):
        if path_within(resolved, root):
            raise ValueError(f"output {resolved} is forbidden beneath {root}")
    for source in manifest_inventory(corpora):
        if resolved == source:
            raise ValueError(f"output would overwrite manifest input {source}")
    return resolved


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write compact JSON through a same-directory atomic replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_create_json(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically create JSON while refusing to replace an existing target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def quarantine_existing_many(
    paths: Sequence[Path], attempt_id: str
) -> list[str]:
    """Transactionally quarantine existing outputs or restore every source."""

    resolved = [path.resolve(strict=False) for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("output and progress paths must be distinct")
    moves = []
    for path in resolved:
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"cannot quarantine non-regular output: {path}")
        target = path.with_name(f"{path.name}.stale-{attempt_id}")
        if target.exists():
            raise FileExistsError(f"quarantine path already exists: {target}")
        moves.append((path, target))
    completed = []
    try:
        for source, target in moves:
            os.replace(source, target)
            completed.append((source, target))
    except BaseException:
        for source, target in reversed(completed):
            if target.exists() and not source.exists():
                os.replace(target, source)
        raise
    return [str(target) for _, target in completed]


def _maximum(rows: Sequence[Mapping[str, object]], field: str) -> dict[str, object]:
    """Return a valid-row-only maximum and bounded coordinate witnesses."""

    value = max(row[field] for row in rows)
    matching = [row for row in rows if row[field] == value]
    coordinates = [
        {
            "kind": row["kind"],
            "seed": row["seed"],
            "boundary": row["boundary"],
            "selected_action_id": row["selected_action_id"],
        }
        for row in matching[:20]
    ]
    return {
        "value": value,
        "coordinate_count": len(matching),
        "coordinates": coordinates,
        "coordinates_truncated": len(matching) > len(coordinates),
    }


def summarize_games(games: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Aggregate supported work separately from invalid diagnostics."""

    rows = [
        {"kind": game["kind"], "seed": game["seed"], "boundary": turn["boundary"], **row}
        for game in games
        for turn in game["turns"]
        for row in turn["alternatives"]
    ]
    if not rows:
        raise ValueError("the requested boundary set inspected no legal actions")
    invalid = [row for row in rows if not row["valid_input"]]
    if any(row["backend"] != BACKEND_UNSUPPORTED for row in invalid):
        raise ValueError("every invalid action must expose unsupported backend -1")
    valid = [row for row in rows if row["valid_input"]]
    unknown = [row["backend"] for row in valid if row["backend"] not in SUPPORTED_BACKENDS]
    if unknown:
        raise ValueError(f"valid actions expose unknown backends: {unknown}")
    for row in rows:
        expected_name = BACKEND_NAMES[row["backend"]]
        if row.get("backend_name") != expected_name:
            raise ValueError("backend name does not match its exact backend ID")
    failures = {
        field: sum(not bool(row[field]) for row in rows) for field in STAGE_FLAGS
    }
    missing = sum(len(game["inspection"]["missing_boundaries"]) for game in games)
    certificates = all(
        turn["authority_certificate"]["certificate_valid"]
        for game in games
        for turn in game["turns"]
    )
    unchanged = all(
        turn["counterfactual_inputs_unchanged"]
        for game in games
        for turn in game["turns"]
    )
    state_equal = all(
        turn["alternative_states_exactly_equal"]
        for game in games
        for turn in game["turns"]
    )
    completed = all(game["completion"]["complete"] for game in games)
    positive = (
        bool(valid)
        and not invalid
        and missing == 0
        and certificates
        and unchanged
        and state_equal
        and completed
        and not any(failures.values())
    )
    backend_counts = {
        str(backend): sum(row["backend"] == backend for row in valid)
        for backend in SUPPORTED_BACKENDS
    }
    if sum(backend_counts.values()) != len(valid):
        raise ValueError("valid backend counts do not cover every valid row")
    return {
        "scope": "FINITE_CORPUS_UNTIMED_CANDIDATE_WORK_SAMPLE",
        "inspected_turn_count": sum(len(game["turns"]) for game in games),
        "legal_selected_action_count": len(rows),
        "valid_action_count": len(valid),
        "invalid_action_count": len(invalid),
        "requested_coverage_complete": missing == 0,
        "missing_boundary_count": missing,
        "all_authority_certificates_valid": certificates,
        "all_counterfactual_inputs_unchanged": unchanged,
        "all_alternative_states_exactly_equal": state_equal,
        "all_corpora_complete": completed,
        "stage_failure_counts": failures,
        "valid_backend_counts": backend_counts,
        "valid_row_maxima": (
            {field: _maximum(valid, field) for field in WORK_FIELDS}
            if valid
            else None
        ),
        "invalid_diagnostics": [
            {
                "kind": row["kind"],
                "seed": row["seed"],
                "boundary": row["boundary"],
                "selected_action_id": row["selected_action_id"],
                "backend": row["backend"],
                "rectangle_count": row["rectangle_count"],
                "scan_cost": row["scan_cost"],
                "failed_stages": [field for field in STAGE_FLAGS if not row[field]],
            }
            for row in invalid
        ],
        "positive_evidence_gate_passed": positive,
    }


def bounded_tail(value: str, limit: int = 16_384) -> str:
    """Return a bounded diagnostic tail for structured failure evidence."""

    return value[-limit:]


def parse_int_csv(value: str) -> list[int]:
    """Parse a unique, nonnegative, comma-separated integer sequence."""

    parsed = [int(item) for item in value.split(",") if item.strip()]
    if any(item < 0 for item in parsed) or len(set(parsed)) != len(parsed):
        raise ValueError("integer lists must be unique and nonnegative")
    return parsed
