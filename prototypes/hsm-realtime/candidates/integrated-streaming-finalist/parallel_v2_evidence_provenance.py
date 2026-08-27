"""Import-light source manifest and durable publication helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RAW_RESULTS = HERE.parents[1] / "evidence/raw-results"
H_GROUP = REPO / "src/obl/obl_train/conventions/h_group"
MAX_CORPUS = HERE.parents[1] / "validation/max-history-corpus/corpus.json"
PRESET_CORPUS = (
    H_GROUP / "profiler/data/preset_game_corpus_v1.json"
)
CANDIDATES = HERE.parent
CANDIDATE_DEPENDENCIES = (
    CANDIDATES / "chronology-retained/chronology_retained.py",
    CANDIDATES / "historical-factorized/factorized.py",
    CANDIDATES / "historical-factorized/adapter.py",
    CANDIDATES / "integrated-retained-factorized/direct_current_context.py",
    CANDIDATES / "historical-derived-streaming/streaming.py",
    CANDIDATES / "integrated-dense-engine/current_action.py",
    CANDIDATES / "final-streaming-classifier/streaming_classifier.py",
    CANDIDATES / "frontier-subset-dp/frontier_dp.py",
    CANDIDATES / "dense-physical-mask/dense_mask.py",
    CANDIDATES / "integrated-dense-engine/historical_dense.py",
    CANDIDATES / "chronology-direct/chronology_direct.py",
    CANDIDATES / "integrated-dense-engine/accepted_history.py",
    CANDIDATES / "integrated-dense-engine/normalizer.py",
    CANDIDATES / "integrated-dense-engine/selected_classifier.py",
    CANDIDATES / "integrated-dense-engine/frame_solver.py",
    CANDIDATES / "integrated-dense-engine/historical_classifier.py",
    CANDIDATES / "final-streaming-classifier/certificates.py",
    CANDIDATES / "sparse-rectangle-backend/backend.py",
)
ENVIRONMENT_KEYS = (
    "JAX_PLATFORM_NAME",
    "JAX_PLATFORMS",
    "JAX_ENABLE_X64",
    "XLA_FLAGS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def canonical_bytes(value: Any) -> bytes:
    """Encode one JSON value in the manifest digest domain."""

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def file_sha256(path: Path) -> str:
    """Hash one regular file without importing it."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jaxmarl_paths() -> tuple[Path, ...]:
    """Find installed JAXMARL sources without importing its package."""

    spec = importlib.util.find_spec("jaxmarl")
    if spec is None or not spec.submodule_search_locations:
        return ()
    root = Path(tuple(spec.submodule_search_locations)[0]).resolve()
    return tuple(sorted(root.rglob("*.py")))


def source_paths() -> tuple[Path, ...]:
    """Return the conservative transitive evidence-source manifest."""

    values: set[Path] = set(HERE.glob("*.py"))
    values.update(H_GROUP.rglob("*.py"))
    values.update(H_GROUP.rglob("*.json"))
    values.update(_jaxmarl_paths())
    values.update(CANDIDATE_DEPENDENCIES)
    values.update(
        {
            REPO / "AGENTS.md",
            REPO / "CONTEXT.md",
            REPO / "pyproject.toml",
            REPO / "uv.lock",
            REPO / "src/llm_hanabi/game_seed.py",
            REPO / "src/llm_hanabi/game_seed_contract.py",
            REPO
            / "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md",
            HERE / "PARALLEL_BATCH_V2.md",
            HERE / "PARALLEL_V2_EVIDENCE.md",
            PRESET_CORPUS,
            MAX_CORPUS,
        }
    )
    return tuple(sorted(path.resolve() for path in values if path.is_file()))


def _label(path: Path) -> str:
    """Produce a stable repository or external source label."""

    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return f"external:{path}"


def _git(*arguments: str) -> str | None:
    """Read one bounded Git fact without shell interpolation."""

    result = subprocess.run(
        ("git", *arguments),
        cwd=REPO,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _source_status(paths: Iterable[Path]) -> str | None:
    """Bind dirty state only for manifested repository source files."""

    local = []
    for path in paths:
        try:
            local.append(str(path.relative_to(REPO)))
        except ValueError:
            continue
    return _git("status", "--porcelain=v1", "--untracked-files=all", "--", *local)


def source_manifest() -> dict[str, Any]:
    """Build one exact per-file SHA manifest plus source-only Git state."""

    paths = source_paths()
    files = {
        _label(path): {
            "sha256": file_sha256(path),
            "byte_length": path.stat().st_size,
        }
        for path in paths
    }
    payload = {
        "files": files,
        "file_count": len(files),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "manifested_source_status": _source_status(paths),
    }
    payload["manifest_sha256"] = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    return payload


def _distribution_version(name: str) -> str | None:
    """Read installed package metadata without importing runtime code."""

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sysctl(name: str, value_type: type) -> dict[str, Any]:
    """Read one Darwin hardware fact with explicit typed failure evidence."""

    try:
        result = subprocess.run(
            ("sysctl", "-n", name),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as error:
        return {"available": False, "value": None, "error": type(error).__name__}
    if result.returncode != 0:
        return {
            "available": False,
            "value": None,
            "error": result.stderr.strip() or f"exit_{result.returncode}",
        }
    raw = result.stdout.strip()
    try:
        value = value_type(raw)
    except (TypeError, ValueError):
        return {"available": False, "value": None, "error": "typed_parse_failure"}
    return {"available": True, "value": value, "error": None}


def _portable_memory() -> int | None:
    """Read a contextual non-Darwin physical-memory value when available."""

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    return page_size * page_count


def host_facts() -> dict[str, Any]:
    """Record launcher-visible hardware facts without claiming certification."""

    brand = _sysctl("machdep.cpu.brand_string", str)
    memory = _sysctl("hw.memsize", int)
    physical = _sysctl("hw.physicalcpu", int)
    logical = _sysctl("hw.logicalcpu", int)
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "darwin_sysctl": {
            "cpu_brand_string": brand,
            "physical_memory_bytes": memory,
            "physical_cpu_count": physical,
            "logical_cpu_count": logical,
        },
        "contextual_portable_physical_memory_bytes": _portable_memory(),
        "facts_are_self_reported_not_independently_certified": True,
    }


def provenance(argv: list[str]) -> dict[str, Any]:
    """Capture the strict import-light launcher or worker provenance record."""

    manifest = source_manifest()
    return {
        "source_manifest": manifest,
        "manifest_sha256": manifest["manifest_sha256"],
        "argv": argv,
        "cwd": str(Path.cwd().resolve()),
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "dependency_versions": {
            name: _distribution_version(name)
            for name in ("jax", "jaxlib", "jaxmarl", "numpy")
        },
        "relevant_environment": {
            name: os.environ.get(name) for name in ENVIRONMENT_KEYS
        },
        "host": host_facts(),
    }


def validate_output_path(path: Path) -> Path:
    """Allow only a raw-results child or a path outside the repository."""

    value = path.expanduser().absolute()
    if value.resolve(strict=False) != value or value.suffix != ".json":
        raise ValueError("output must be an absolute normalized symlink-free JSON path")
    if value.parent.exists() and value.parent.is_symlink():
        raise ValueError("output parent may not be a symlink")
    try:
        value.relative_to(REPO)
    except ValueError:
        return value
    if value.parent != RAW_RESULTS.resolve():
        raise ValueError("repository output must be a direct raw-results child")
    return value


def _render(payload: dict[str, Any]) -> bytes:
    """Render one compact newline-terminated JSON artifact."""

    return canonical_bytes(payload) + b"\n"


def atomic_write_new(path: Path, payload: dict[str, Any]) -> None:
    """Flush and publish one new artifact without replacing any target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(_render(payload))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_replace_owned(path: Path, payload: dict[str, Any]) -> None:
    """Durably replace a launcher-owned progress file after first publication."""

    if not path.is_file() or path.is_symlink():
        raise ValueError("progress target is absent or no longer a regular file")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(_render(payload))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
