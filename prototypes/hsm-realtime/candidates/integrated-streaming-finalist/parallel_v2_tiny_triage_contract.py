"""Import-light immutable contract for the parallel-v2 tiny triage.

This throwaway protocol can answer only whether two authentic B0 component
calls deserve deeper investigation.  It can never represent qualification,
semantic parity, workflow timing, concurrency, or a latency guarantee.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SCHEMA_VERSION = 1
TRIAGE_ID = "parallel-v2-authentic-b0-tiny-triage-v1"
STATUS = "NONQUALIFYING_TRIAGE"
DEADLINE_NS = 1_000_000_000
FAILURE_MESSAGE_MAX_BYTES = 1024
FAILURE_LOG_TAIL_MAX_BYTES = 8192
CALL_SEQUENCE = ("first_postcompile", "discarded_synchronized_warmup", "measured_sample_0", "measured_sample_1")
B0_ACTIONS = (28, 28, 9, 43, 43, 28, 43, 28, 12, 43)
ROUTE_FIELDS = (
    "lane_chunks", "chronology_ready_lanes", "chronology_ordinary_lanes", "chronology_full_lanes",
    "chronology_ordinary_roots", "chronology_full_roots", "chronology_full_root_chunks", "semantic_lanes",
    "semantic_groups", "literal_plan_builds", "atomic_input_builds", "no_positive_lanes", "positive_lanes",
    "factor_ir_builds", "history_assembly_scans", "history_empty_roots", "history_axis_roots",
    "history_pair_rank2_roots", "history_pair_rank8_roots", "history_pair_rank16_roots",
    "history_pair_rank42_roots", "history_axis_chunks", "history_pair_chunks", "history_second_passes",
    "current_program_builds", "current_scalar_lanes", "current_axis_lanes",
    "current_pair_lanes", "current_axis_chunks", "current_pair_chunks",
)
PROGRESS_PHASES = (
    "worker_started", "pins_verified", "fixture_ready", "lower_complete", "compile_complete",
    "first_postcompile_complete", "discarded_warmup_complete", "sample_0_complete", "sample_1_complete",
    "worker_complete",
)
COORDINATES = (
    {
        "coordinate_id": "mcvp_off_authentic_b0_g1_n1",
        "boundary": 0, "logical_games": 1, "outer_width": 1,
        "game_seeds": [0], "mcvp_enabled": False,
        "timeout_seconds": 600,
    },
    {
        "coordinate_id": "mcvp_off_authentic_b0_g10_n16",
        "boundary": 0, "logical_games": 10, "outer_width": 16,
        "game_seeds": list(range(10)), "mcvp_enabled": False,
        "timeout_seconds": 900,
    },
)
CANDIDATE_PINS = {
    "batch.py": "5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b",
    "integrated.py": "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088",
    "parallel_batch_v2.py": "c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79",
    "parallel_batch_v2_chronology.py": "e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7",
    "parallel_batch_v2_common.py": "393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed",
    "parallel_batch_v2_current.py": "23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae",
    "parallel_batch_v2_history.py": "48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc",
    "parallel_batch_v2_semantics.py": "f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769",
}
FIXTURE_PINS = {
    "src/llm_hanabi/game_seed.py": "c109caa1fa9fc1f9c493c0e18b040028bbe6eb566fbc8a84610ca579142e3d58",
    "src/llm_hanabi/game_seed_contract.py": "60a54602f54f70516f9d822609aee3f7829f98b536a738a11c234285a5efc58e",
    "src/obl/obl_train/conventions/h_group/profiler/data/preset_game_corpus_v1.json": "126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e",
    "src/obl/obl_train/conventions/h_group/profiler/preset.py": "27be6f997d997979c6dfc78aad0873dda355d5a7f7234c7058c4bb7c39e522ae",
    "src/obl/obl_train/conventions/h_group/profiler/transition.py": "4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283",
    "src/obl/obl_train/conventions/h_group/profiler/trusted_preset_games.py": "05308364eb70f3b31f9705ecded3fc82ae6de010cd8e2c874404752c702afdcd",
    "src/obl/obl_train/conventions/h_group/replay/__init__.py": "0cd9f14c48f47f4f74a9028e6df9fb51db4cdea15ee488844f537060b38122dc",
    "src/obl/obl_train/conventions/h_group/replay/archive.py": "baa55f9a7a9b662e2113423c0e0b75316345a26398b1641e3685374ff31fc8c4",
    "src/obl/obl_train/conventions/h_group/replay/copy_evidence.py": "078ce61ce6e64a1ab6d22398a8d57a49a28a404323fe6e45fb9e3448d4f57a98",
    "src/obl/obl_train/conventions/h_group/replay/hand_geometry.py": "77162ccb19e3d74f09f36b246b586f76e0a5d30c4efb5cc600a0a8a517f71bb8",
    "src/obl/obl_train/conventions/h_group/replay/limits.py": "e7731a945fe830bed7daa773b7be8c1a9975781682c327ea795e685d767c1cec",
    "src/obl/obl_train/conventions/h_group/replay/normalization.py": "7fb3a6a49531933e813ceefa0613f1d5ac17d0858def2fe85f7e8d8dc297b339",
    "src/obl/obl_train/conventions/h_group/replay/preparation.py": "d8631b64e4098dcd760a8737990cddb1f3a540a6daacb21b7e163e33d3ff7421",
    "src/obl/obl_train/conventions/h_group/replay/projection.py": "b44d3094dc08de30ffc96fae8dc7dffa7b91a8ff68c48e47f36878cdf379cf06",
    "src/obl/obl_train/conventions/h_group/replay/state.py": "3bc07af7b61a5532875398a3788b01d3fb895ed1cdcbb55f9b8a7a8de9f1f52c",
}
CLAIMS = {
    "qualification": False, "semantic_parity": False,
    "simultaneous_game_concurrency": False, "workflow_latency": False,
    "tail_latency_distribution": False, "memory_peak": False,
    "subsecond_guarantee": False,
    "candidate_component_b0_observation_only": True,
}
RUNTIME_SOURCES = (
    HERE / "parallel_v2_tiny_triage_contract.py", HERE / "parallel_v2_tiny_triage.py",
    HERE / "parallel_v2_tiny_triage_worker.py",
)


class ContractError(ValueError):
    """Raised when a tiny-triage artifact violates the fixed contract."""


def canonical_bytes(value: Any) -> bytes:
    """Encode one JSON value in the triage digest domain."""

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    """Hash one JSON value in the triage digest domain."""

    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    """Hash one source file without importing it."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_json(left: Any, right: Any) -> bool:
    """Compare decoded JSON with exact scalar and container types."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return set(left) == set(right) and all(
            isinstance(key, str) and exact_json(left[key], right[key])
            for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            exact_json(a, b) for a, b in zip(left, right, strict=True)
        )
    if type(left) is float:
        return math.isfinite(left) and math.isfinite(right) and left == right
    return (type(left) in (str, int, bool) or left is None) and left == right


def coordinate(coordinate_id: str) -> dict[str, Any]:
    """Return one defensive copy of a fixed worker coordinate."""

    for value in COORDINATES:
        if value["coordinate_id"] == coordinate_id:
            return json.loads(canonical_bytes(value))
    raise ContractError(f"unknown fixed coordinate: {coordinate_id}")


def _candidate_paths() -> dict[str, Path]:
    """Resolve the exact candidate files pinned by this triage."""

    return {name: HERE / name for name in CANDIDATE_PINS}


def _fixture_paths() -> dict[str, Path]:
    """Resolve the exact production fixture inputs pinned by this triage."""

    return {name: REPO / name for name in FIXTURE_PINS}


def observed_pins() -> dict[str, Any]:
    """Observe candidate and fixture pins without importing runtime code."""

    candidate = {name: file_sha256(path) for name, path in _candidate_paths().items()}
    fixture = {name: file_sha256(path) for name, path in _fixture_paths().items()}
    return {
        "candidate": candidate,
        "fixture": fixture,
        "candidate_all_match": candidate == CANDIDATE_PINS,
        "fixture_all_match": fixture == FIXTURE_PINS,
    }


def require_exact_pins() -> dict[str, Any]:
    """Reject candidate or authentic-fixture drift before heavy imports."""

    observed = observed_pins()
    if not observed["candidate_all_match"] or not observed["fixture_all_match"]:
        raise ContractError("candidate or authentic B0 fixture source drift")
    return observed


def _jaxmarl_sources() -> tuple[Path, ...]:
    """Locate installed JAXMARL Python sources without importing JAXMARL."""

    spec = importlib.util.find_spec("jaxmarl")
    if spec is None or not spec.submodule_search_locations:
        return ()
    root = Path(tuple(spec.submodule_search_locations)[0]).resolve()
    return tuple(sorted(root.rglob("*.py")))


def source_paths() -> tuple[Path, ...]:
    """Return a conservative source closure for this isolated observation."""

    h_group = REPO / "src/obl/obl_train/conventions/h_group"
    candidates = HERE.parent
    candidate_dependencies = (
        candidates / "chronology-retained/chronology_retained.py", candidates / "historical-factorized/factorized.py",
        candidates / "historical-factorized/adapter.py", candidates / "integrated-retained-factorized/direct_current_context.py",
        candidates / "historical-derived-streaming/streaming.py", candidates / "integrated-dense-engine/current_action.py",
        candidates / "final-streaming-classifier/streaming_classifier.py", candidates / "frontier-subset-dp/frontier_dp.py",
        candidates / "dense-physical-mask/dense_mask.py", candidates / "integrated-dense-engine/historical_dense.py",
        candidates / "chronology-direct/chronology_direct.py", candidates / "integrated-dense-engine/accepted_history.py",
        candidates / "integrated-dense-engine/normalizer.py", candidates / "integrated-dense-engine/selected_classifier.py",
        candidates / "integrated-dense-engine/frame_solver.py", candidates / "integrated-dense-engine/historical_classifier.py",
        candidates / "final-streaming-classifier/certificates.py", candidates / "sparse-rectangle-backend/backend.py",
    )
    values = set(RUNTIME_SOURCES) | set(_candidate_paths().values())
    values |= set(_fixture_paths().values()) | set(candidate_dependencies)
    values |= set(h_group.rglob("*.py")) | set(h_group.rglob("*.json"))
    values |= set(_jaxmarl_sources())
    values |= {
        REPO / "AGENTS.md", REPO / "CONTEXT.md", REPO / "pyproject.toml", REPO / "uv.lock",
        REPO / "src/llm_hanabi/game_seed_contract.py",
        REPO / "docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md",
    }
    return tuple(sorted(path.resolve() for path in values if path.is_file()))


def _source_label(path: Path) -> str:
    """Give repository files stable labels and external files explicit labels."""

    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return f"external:{path}"


def source_manifest() -> dict[str, Any]:
    """Capture exact bytes for every conservative triage source."""

    files = {
        _source_label(path): {
            "sha256": file_sha256(path),
            "byte_length": path.stat().st_size,
        }
        for path in source_paths()
    }
    payload = {"files": files, "file_count": len(files)}
    payload["manifest_sha256"] = canonical_sha256(payload)
    return payload


def _git(*arguments: str) -> str | None:
    """Read one bounded Git provenance fact."""

    result = subprocess.run(
        ("git", *arguments),
        cwd=REPO,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _distribution_version(name: str) -> str | None:
    """Read package metadata without importing the package."""

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def runtime_facts() -> dict[str, Any]:
    """Capture process facts that do not claim independent certification."""

    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "dependency_versions": {
            name: _distribution_version(name)
            for name in ("jax", "jaxlib", "jaxmarl", "numpy")
        },
        "environment": {
            name: os.environ.get(name)
            for name in (
                "JAX_PLATFORM_NAME",
                "JAX_PLATFORMS",
                "JAX_ENABLE_X64",
                "XLA_FLAGS",
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "self_reported_not_independently_certified": True,
    }


def provenance(argv: list[str]) -> dict[str, Any]:
    """Capture launcher provenance and the complete source-byte manifest."""

    manifest = source_manifest()
    return {
        "source_manifest": manifest,
        "source_manifest_sha256": manifest["manifest_sha256"],
        "pins": observed_pins(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "argv": argv,
        "cwd": str(Path.cwd().resolve()),
        "runtime": runtime_facts(),
    }


def plan() -> dict[str, Any]:
    """Return the only workload and call sequence this triage permits."""

    return {
        "coordinates": json.loads(canonical_bytes(COORDINATES)),
        "coordinate_order_is_mandatory": True,
        "fresh_worker_per_coordinate": True,
        "call_sequence": list(CALL_SEQUENCE),
        "real_sample_count": 2,
        "synchronize_every_result_leaf": True,
        "deadline_ns": DEADLINE_NS,
        "deadline_miss_is_valid_negative_not_worker_failure": True,
        "g1_failure_stops_before_g10": True,
    }


def base_artifact(argv: list[str]) -> dict[str, Any]:
    """Create the immutable outer artifact before any worker starts."""

    return {
        "schema_version": SCHEMA_VERSION,
        "triage_id": TRIAGE_ID,
        "status": STATUS,
        "outcome": "RUNNING_INCOMPLETE",
        "claims": dict(CLAIMS),
        "plan": plan(),
        "provenance": provenance(argv),
        "workers": [],
        "failure": None,
    }


def _is_int(value: Any, *, minimum: int = 0) -> bool:
    """Accept exact non-Boolean JSON integers at or above a lower bound."""

    return type(value) is int and value >= minimum


def _require_keys(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    """Require one exact-key JSON object."""

    if type(value) is not dict or set(value) != keys:
        raise ContractError(f"{label} has missing or extra fields")
    return value


def _require_digest(value: Any, label: str) -> None:
    """Require one lowercase SHA-256 spelling."""

    if type(value) is not str or len(value) != 64:
        raise ContractError(f"{label} is not a SHA-256 digest")
    if any(character not in "0123456789abcdef" for character in value):
        raise ContractError(f"{label} is not lowercase hexadecimal")


def _verify_progress(rows: Any, *, complete: bool) -> None:
    """Verify a contiguous phase-prefix transcript with exact sequence IDs."""

    if type(rows) is not list or not rows:
        raise ContractError("worker progress must be a nonempty list")
    phases = []
    for index, row in enumerate(rows):
        _require_keys(row, {"sequence", "phase", "elapsed_ns"}, "progress row")
        if row["sequence"] != index or not _is_int(row["elapsed_ns"]):
            raise ContractError("progress sequence or elapsed time is invalid")
        if index and row["elapsed_ns"] < rows[index - 1]["elapsed_ns"]:
            raise ContractError("progress elapsed time moved backwards")
        phases.append(row["phase"])
    expected = list(PROGRESS_PHASES[: len(phases)])
    if phases != expected or (complete and phases != list(PROGRESS_PHASES)):
        raise ContractError("progress phases are not the fixed contiguous prefix")


def _verify_timing(value: Any) -> bool:
    """Verify lower/compile separation and the exact four-call timing sequence."""

    keys = {
        "lower_wall_ns",
        "compile_wall_ns",
        "first_postcompile_ns",
        "discarded_synchronized_warmup_ns",
        "measured_sample_ns",
        "measured_max_ns",
        "deadline_ns",
        "deadline_missed",
    }
    timing = _require_keys(value, keys, "worker timing")
    scalar_names = keys - {"measured_sample_ns", "deadline_missed"}
    if any(not _is_int(timing[name]) for name in scalar_names):
        raise ContractError("timing scalar is not an exact nonnegative integer")
    samples = timing["measured_sample_ns"]
    if type(samples) is not list or len(samples) != 2:
        raise ContractError("exactly two real samples are required")
    if any(not _is_int(sample) for sample in samples):
        raise ContractError("real sample is not an exact nonnegative integer")
    missed = max(samples) > DEADLINE_NS
    if timing["measured_max_ns"] != max(samples):
        raise ContractError("measured max does not equal the two real samples")
    if timing["deadline_ns"] != DEADLINE_NS or timing["deadline_missed"] is not missed:
        raise ContractError("deadline classification is not derived from real samples")
    return missed


def _verify_consistency(value: Any, worker: dict[str, Any]) -> None:
    """Require four identical output/state digests and their derived summary."""

    keys = {
        "call_output_digests",
        "call_state_digests",
        "call_projection_digests",
        "call_combined_digests",
        "output_digest_sha256",
        "state_digest_sha256",
        "projection_digest_sha256",
        "combined_digest_sha256",
        "all_four_calls_identical",
    }
    row = _require_keys(value, keys, "worker consistency")
    lists = (
        ("call_output_digests", "output_digest_sha256"),
        ("call_state_digests", "state_digest_sha256"),
        ("call_projection_digests", "projection_digest_sha256"),
        ("call_combined_digests", "combined_digest_sha256"),
    )
    for list_name, summary_name in lists:
        values = row[list_name]
        if type(values) is not list or len(values) != 4:
            raise ContractError("consistency requires all four calls")
        for digest in values:
            _require_digest(digest, list_name)
        if len(set(values)) != 1 or row[summary_name] != values[0]:
            raise ContractError("output/state call digests are inconsistent")
        _require_digest(row[summary_name], summary_name)
    if row["all_four_calls_identical"] is not True:
        raise ContractError("call consistency flag must be derived true")
    names = ("compact_output", "schedule_config", "route_counts")
    projection = canonical_sha256({name: worker[name] for name in names})
    if row["projection_digest_sha256"] != projection:
        raise ContractError("compact output and route projection digest changed")
    names = ("output_digest_sha256", "state_digest_sha256", "projection_digest_sha256")
    combined = canonical_sha256({name: row[name] for name in names})
    if row["combined_digest_sha256"] != combined:
        raise ContractError("combined digest is not derived from output/state/projection")


def _verify_complete_worker(value: Any, expected: dict[str, Any]) -> bool:
    """Verify one complete candidate-only coordinate observation."""

    keys = {
        "coordinate",
        "status",
        "provenance",
        "fixture",
        "timing",
        "consistency",
        "compact_output",
        "schedule_config",
        "route_counts",
        "progress",
        "progress_sha256",
        "process_lifetime_resource_fact",
        "claims",
    }
    row = _require_keys(value, keys, "complete worker")
    if row["status"] != "COMPLETE" or not exact_json(row["coordinate"], expected):
        raise ContractError("complete worker coordinate or status changed")
    _verify_progress(row["progress"], complete=True)
    if canonical_sha256(row["progress"]) != row["progress_sha256"]:
        raise ContractError("complete worker progress digest changed")
    _verify_consistency(row["consistency"], row)
    _verify_complete_payloads(row, expected)
    return _verify_timing(row["timing"])


def _verify_certificate(value: Any, seed: int) -> None:
    """Verify one raw-authority B0 ownership certificate."""

    keys = {
        "case_id",
        "game_index",
        "game_seed",
        "boundary",
        "selected_action_id",
        "acting_roster_player",
        "raw_authority_legal_ids",
        "raw_authority_mask_sha256",
        "raw_authority_noop_48_false",
        "validation",
        "prevalidation_passed",
    }
    row = _require_keys(value, keys, "authority certificate")
    identity = (
        row["case_id"],
        row["game_index"],
        row["game_seed"],
        row["boundary"],
        row["selected_action_id"],
    )
    expected = (
        f"willflame_hgroup_level1_5p_v1_game_{seed}",
        seed,
        seed,
        0,
        B0_ACTIONS[seed],
    )
    if not exact_json(list(identity), list(expected)):
        raise ContractError("authority certificate identity or B0 action changed")
    if not _is_int(row["acting_roster_player"]) or row["acting_roster_player"] > 4:
        raise ContractError("authority certificate actor is invalid")
    legal = row["raw_authority_legal_ids"]
    if type(legal) is not list or not legal or legal != sorted(set(legal)):
        raise ContractError("raw authority legal IDs are not sorted and unique")
    if any(not _is_int(action) or action > 47 for action in legal):
        raise ContractError("raw authority legal ID is outside action space")
    if B0_ACTIONS[seed] not in legal:
        raise ContractError("selected B0 action is absent from raw legal IDs")
    _require_digest(row["raw_authority_mask_sha256"], "authority mask digest")
    mask = [int(action in legal) for action in range(48)] + [0]
    if row["raw_authority_mask_sha256"] != canonical_sha256(mask):
        raise ContractError("authority mask digest is not derived from legal IDs")
    if row["raw_authority_noop_48_false"] is not True:
        raise ContractError("raw authority NOOP entry must be false")
    flags = {
        "physical_actor_valid": True,
        "roster_mapping_valid": True,
        "action_in_range": True,
        "authority_action_legal": True,
        "chronology_valid": True,
    }
    if not exact_json(row["validation"], flags):
        raise ContractError("raw authority validation flags are incomplete")
    if row["prevalidation_passed"] is not True:
        raise ContractError("authority prevalidation did not pass")


def _verify_fixture(value: Any, expected: dict[str, Any]) -> None:
    """Verify authentic B0 ownership, fixed active mask, and input digest."""

    fixture_keys = {
        "kind",
        "boundary",
        "logical_games",
        "outer_width",
        "active_mask",
        "authority_certificates",
        "input_digest_sha256",
        "every_action_raw_authority_legal",
    }
    fixture = _require_keys(value, fixture_keys, "worker fixture")
    expected_mask = [True] * expected["logical_games"] + [False] * (
        expected["outer_width"] - expected["logical_games"]
    )
    if fixture["kind"] != "authentic_raw_authority_b0":
        raise ContractError("fixture is not the fixed authentic B0 kind")
    identity = [fixture["boundary"], fixture["logical_games"], fixture["outer_width"]]
    wanted = [0, expected["logical_games"], expected["outer_width"]]
    if not exact_json(identity, wanted):
        raise ContractError("fixture coordinate changed")
    if not exact_json(fixture["active_mask"], expected_mask):
        raise ContractError("fixture active mask changed")
    if fixture["every_action_raw_authority_legal"] is not True:
        raise ContractError("raw authority did not own every selected action")
    certificates = fixture["authority_certificates"]
    if type(certificates) is not list or len(certificates) != expected["logical_games"]:
        raise ContractError("authority certificate count changed")
    for seed, certificate in zip(expected["game_seeds"], certificates, strict=True):
        _verify_certificate(certificate, seed)
    _require_digest(fixture["input_digest_sha256"], "fixture input digest")


def _verify_schedule(row: dict[str, Any], expected: dict[str, Any]) -> None:
    """Verify static schedule coordinates and compact nonnegative route counts."""

    chunk = min(expected["outer_width"], 8)
    semantic = min(chunk, 2)
    schedule = {
        "outer_width": expected["outer_width"],
        "lane_chunk_width": chunk,
        "semantic_width": semantic,
        "repair_root_width": 8,
        "history_axis_width": min(semantic, 4),
        "history_pair_width": 1,
        "current_axis_width": semantic,
        "current_pair_width": 1,
        "history_axis_limit": 512,
        "current_axis_limit": 320,
    }
    if not exact_json(row["schedule_config"], schedule):
        raise ContractError("candidate schedule differs from fixed v2 defaults")
    counts = _require_keys(row["route_counts"], set(ROUTE_FIELDS), "route counts")
    if any(not _is_int(value) for value in counts.values()):
        raise ContractError("route count is not an exact nonnegative integer")
    logical = expected["logical_games"]
    required = {
        "lane_chunks": expected["outer_width"] // chunk,
        "chronology_ready_lanes": 0,
        "chronology_ordinary_lanes": logical,
        "chronology_full_lanes": 0,
        "chronology_full_roots": 0,
        "chronology_full_root_chunks": 0,
        "semantic_lanes": logical,
        "no_positive_lanes": logical,
        "positive_lanes": 0,
        "factor_ir_builds": 0,
    }
    if any(counts[name] != value for name, value in required.items()):
        raise ContractError("authentic B0 route counts changed")


def _verify_compact_output(value: Any, logical_games: int) -> None:
    """Verify the bounded active-lane output projection and non-parity label."""

    fields = {
        "follows",
        "violates",
        "valid_input",
        "failure_bits",
        "used_full_rebuild",
        "solved_root_count",
        "historical_pass_count",
        "current_rectangle_count",
        "current_scan_cost",
        "current_backend_id",
        "candidate_self_consistency_passed",
        "semantic_parity_checked",
    }
    output = _require_keys(value, fields, "compact output")
    bool_fields = ("follows", "violates", "valid_input", "used_full_rebuild")
    int_fields = (
        "failure_bits",
        "solved_root_count",
        "historical_pass_count",
        "current_rectangle_count",
        "current_scan_cost",
        "current_backend_id",
    )
    for name in bool_fields:
        values = output[name]
        if type(values) is not list or len(values) != logical_games:
            raise ContractError(f"compact {name} width changed")
        if any(type(item) is not bool for item in values):
            raise ContractError(f"compact {name} is not Boolean")
    for name in int_fields:
        values = output[name]
        if type(values) is not list or len(values) != logical_games:
            raise ContractError(f"compact {name} width changed")
        if any(not _is_int(item) for item in values):
            raise ContractError(f"compact {name} is not a nonnegative integer")
    if output["valid_input"] != [True] * logical_games:
        raise ContractError("active candidate inputs did not all validate")
    if output["failure_bits"] != [0] * logical_games:
        raise ContractError("active candidate inputs reported failure bits")
    if output["used_full_rebuild"] != [False] * logical_games:
        raise ContractError("authentic B0 unexpectedly used full rebuild")
    if output["candidate_self_consistency_passed"] is not True:
        raise ContractError("candidate self-consistency did not pass")
    if output["semantic_parity_checked"] is not False:
        raise ContractError("tiny triage overclaims semantic parity")


def _verify_resource(value: Any) -> None:
    """Verify clearly scoped lifetime ru_maxrss without latency polling claims."""

    resource = _require_keys(
        value,
        {
            "ru_maxrss_raw",
            "ru_maxrss_units",
            "scope",
            "latency_rss_polling_performed",
            "not_synchronized_candidate_memory_peak_evidence",
        },
        "worker resource fact",
    )
    if not _is_int(resource["ru_maxrss_raw"]):
        raise ContractError("ru_maxrss must be a nonnegative integer")
    if resource["scope"] != "whole_worker_process_lifetime":
        raise ContractError("ru_maxrss lifetime scope changed")
    allowed_units = {
        "bytes_on_darwin",
        "kibibytes_on_linux",
        "platform_defined_ru_maxrss_units",
    }
    if resource["ru_maxrss_units"] not in allowed_units:
        raise ContractError("ru_maxrss units are not explicitly labeled")
    if resource["latency_rss_polling_performed"] is not False:
        raise ContractError("latency path performed RSS polling")
    if resource["not_synchronized_candidate_memory_peak_evidence"] is not True:
        raise ContractError("resource fact overclaims candidate memory evidence")


def _verify_complete_payloads(row: dict[str, Any], expected: dict[str, Any]) -> None:
    """Verify fixture, provenance, output, route, resource, and claim envelopes."""

    provenance_keys = {"source_manifest_sha256", "pins", "runtime"}
    provenance = _require_keys(row["provenance"], provenance_keys, "worker provenance")
    _require_digest(provenance["source_manifest_sha256"], "worker source manifest")
    _verify_pins(provenance["pins"])
    _verify_fixture(row["fixture"], expected)
    _verify_schedule(row, expected)
    _verify_compact_output(row["compact_output"], expected["logical_games"])
    _verify_resource(row["process_lifetime_resource_fact"])
    if not exact_json(row["claims"], CLAIMS):
        raise ContractError("worker claims exceed nonqualifying triage")


def _verify_failed_worker(value: Any, expected: dict[str, Any]) -> None:
    """Verify one bounded failure/timeout record and its retained phase prefix."""

    keys = {
        "coordinate",
        "status",
        "failure_kind",
        "failure_message",
        "returncode",
        "timed_out",
        "progress",
        "progress_available",
        "progress_sha256",
        "log_tail",
    }
    row = _require_keys(value, keys, "failed worker")
    if row["status"] != "FAILED" or not exact_json(row["coordinate"], expected):
        raise ContractError("failed worker coordinate or status changed")
    if type(row["failure_kind"]) is not str or type(row["failure_message"]) is not str:
        raise ContractError("failure classification must be textual")
    if len(row["failure_message"].encode("utf-8", errors="replace")) > FAILURE_MESSAGE_MAX_BYTES:
        raise ContractError("failure message exceeds its fixed byte bound")
    if row["returncode"] is not None and type(row["returncode"]) is not int:
        raise ContractError("failure return code type changed")
    if type(row["timed_out"]) is not bool or type(row["log_tail"]) is not str:
        raise ContractError("failure timeout or log field type changed")
    if len(row["log_tail"].encode("utf-8", errors="replace")) > FAILURE_LOG_TAIL_MAX_BYTES:
        raise ContractError("failure log tail exceeds its fixed byte bound")
    if row["timed_out"] is not (row["failure_kind"] == "SupervisorTimeout"):
        raise ContractError("failure timeout flag is not derived")
    if type(row["progress_available"]) is not bool:
        raise ContractError("failure progress availability is not Boolean")
    if row["progress_available"] is not bool(row["progress"]):
        raise ContractError("failure progress availability is not derived")
    if row["progress"]:
        _verify_progress(row["progress"], complete=False)
    if canonical_sha256(row["progress"]) != row["progress_sha256"]:
        raise ContractError("failure progress digest changed")


def _verify_pins(value: Any, *, require_match: bool = True) -> bool:
    """Verify observed pin digests, derived flags, and optional exact match."""

    pins = _require_keys(
        value,
        {"candidate", "fixture", "candidate_all_match", "fixture_all_match"},
        "pin observation",
    )
    for label, expected in (("candidate", CANDIDATE_PINS), ("fixture", FIXTURE_PINS)):
        observed = pins[label]
        if type(observed) is not dict or set(observed) != set(expected):
            raise ContractError(f"{label} pin names changed")
        for digest in observed.values():
            _require_digest(digest, f"{label} observed pin")
        flag = pins[f"{label}_all_match"]
        if type(flag) is not bool or flag is not (observed == expected):
            raise ContractError(f"{label} match flag is not derived")
    matched = pins["candidate_all_match"] and pins["fixture_all_match"]
    if require_match and not matched:
        raise ContractError("complete evidence requires every exact source pin")
    return matched


def _verify_source_manifest(value: Any) -> None:
    """Verify exact file records, count, and canonical manifest binding."""

    manifest = _require_keys(
        value, {"files", "file_count", "manifest_sha256"}, "source manifest"
    )
    files = manifest["files"]
    if type(files) is not dict or not files:
        raise ContractError("source manifest files must be a nonempty object")
    if not _is_int(manifest["file_count"], minimum=1):
        raise ContractError("source manifest file count is invalid")
    if manifest["file_count"] != len(files):
        raise ContractError("source manifest file count is not derived")
    for label, record in files.items():
        if type(label) is not str:
            raise ContractError("source manifest label is not textual")
        row = _require_keys(record, {"sha256", "byte_length"}, "source file")
        _require_digest(row["sha256"], "source file digest")
        if not _is_int(row["byte_length"]):
            raise ContractError("source file byte length is invalid")
    unsigned = {"files": files, "file_count": manifest["file_count"]}
    if canonical_sha256(unsigned) != manifest["manifest_sha256"]:
        raise ContractError("source manifest digest changed")


def _verify_outer(value: Any) -> tuple[list[Any], Any, bool]:
    """Verify immutable outer identity, plan, provenance, and claims."""

    keys = {
        "schema_version",
        "triage_id",
        "status",
        "outcome",
        "claims",
        "plan",
        "provenance",
        "workers",
        "failure",
    }
    artifact = _require_keys(value, keys, "artifact")
    identity = (artifact["schema_version"], artifact["triage_id"], artifact["status"])
    if not exact_json(list(identity), [SCHEMA_VERSION, TRIAGE_ID, STATUS]):
        raise ContractError("artifact identity or mandatory status changed")
    if not exact_json(artifact["claims"], CLAIMS) or not exact_json(artifact["plan"], plan()):
        raise ContractError("artifact plan or claims changed")
    provenance = _require_keys(
        artifact["provenance"],
        {
            "source_manifest",
            "source_manifest_sha256",
            "pins",
            "git_commit",
            "git_branch",
            "argv",
            "cwd",
            "runtime",
        },
        "launcher provenance",
    )
    pins_match = _verify_pins(provenance["pins"], require_match=False)
    manifest = provenance["source_manifest"]
    _verify_source_manifest(manifest)
    files = manifest["files"]
    for name, digest in provenance["pins"]["candidate"].items():
        label = _source_label(HERE / name)
        if files.get(label, {}).get("sha256") != digest:
            raise ContractError("candidate pin is not bound to source manifest")
    for name, digest in provenance["pins"]["fixture"].items():
        label = _source_label(REPO / name)
        if files.get(label, {}).get("sha256") != digest:
            raise ContractError("fixture pin is not bound to source manifest")
    if provenance["source_manifest_sha256"] != manifest["manifest_sha256"]:
        raise ContractError("launcher source-manifest binding changed")
    workers = artifact["workers"]
    if type(workers) is not list or not 1 <= len(workers) <= 2:
        raise ContractError("artifact must retain one or two ordered workers")
    return workers, artifact["failure"], pins_match


def verify_artifact(value: Any, *, check_current_sources: bool = True) -> dict[str, Any]:
    """Verify one complete or failed nonqualifying tiny-triage artifact."""

    workers, failure, launcher_pins_match = _verify_outer(value)
    deadline_misses = []
    failed_index = None
    for index, worker in enumerate(workers):
        if type(worker) is not dict:
            raise ContractError("worker evidence is not an object")
        expected = COORDINATES[index]
        if worker.get("status") == "COMPLETE":
            deadline_misses.append(_verify_complete_worker(worker, expected))
            if worker["provenance"]["source_manifest_sha256"] != value[
                "provenance"
            ]["source_manifest_sha256"]:
                raise ContractError("worker source manifest differs from launcher")
        else:
            _verify_failed_worker(worker, expected)
            failed_index = index
            if index != len(workers) - 1:
                raise ContractError("a failed worker must be the final attempted worker")
    if failed_index is None:
        expected_outcome = (
            "COMPLETE_DEADLINE_MISS"
            if any(deadline_misses)
            else "COMPLETE_WITHIN_TRIAGE_DEADLINE"
        )
        if len(workers) != 2 or value["failure"] is not None:
            raise ContractError("complete triage requires both fresh workers")
    else:
        expected_outcome = "FAILED_G1_STOPPED" if failed_index == 0 else "FAILED_G10"
        failure = _require_keys(
            failure,
            {
                "coordinate_id",
                "failure_kind",
                "failure_message",
                "g1_stopped_before_g10",
            },
            "outer failure",
        )
        if failure["coordinate_id"] != COORDINATES[failed_index]["coordinate_id"]:
            raise ContractError("outer failure is not bound to failed worker")
        if failure["failure_kind"] != workers[-1]["failure_kind"]:
            raise ContractError("outer failure kind differs from worker evidence")
        if failure["failure_message"] != workers[-1]["failure_message"]:
            raise ContractError("outer failure message differs from worker evidence")
        if failure["g1_stopped_before_g10"] is not (failed_index == 0):
            raise ContractError("G1 stop flag is not derived")
        if not launcher_pins_match and (
            failed_index != 0 or workers[0]["failure_kind"] != "ContractError"
        ):
            raise ContractError("pin drift must stop as a G1 provenance failure")
    if value["outcome"] != expected_outcome:
        raise ContractError("artifact outcome is not derived from worker evidence")
    if check_current_sources:
        current = source_manifest()
        if not exact_json(value["provenance"]["source_manifest"], current):
            raise ContractError("current source bytes differ from captured provenance")
        if failed_index is None:
            require_exact_pins()
    return value


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Decode one JSON object while rejecting duplicate member names."""

    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ContractError(f"duplicate JSON member: {key}")
        value[key] = item
    return value


def read_artifact(path: Path) -> dict[str, Any]:
    """Read canonical JSON bytes from one absolute existing result path."""

    if not path.is_absolute() or not path.is_file():
        raise ContractError("verify requires an absolute existing file")
    raw = path.read_bytes()
    try:
        value = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ContractError(f"invalid JSON constant: {token}")
            ),
        )
        encoded = canonical_bytes(value) + b"\n"
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ContractError("result is not strict UTF-8 JSON") from error
    if raw != encoded:
        raise ContractError("result bytes are not the canonical JSON encoding")
    return verify_artifact(value)


def validate_new_output_path(path: Path) -> Path:
    """Require an absolute nonexisting JSON target with an existing parent."""

    if not path.is_absolute() or path.suffix != ".json":
        raise ContractError("output must be an absolute .json path")
    if path.exists() or path.is_symlink():
        raise ContractError("output target already exists; overwrite is forbidden")
    if not path.parent.is_dir():
        raise ContractError("output parent directory must already exist")
    return path


def atomic_publish_json(path: Path, value: Any) -> None:
    """Publish canonical result or failure evidence without replacing a target."""

    target = validate_new_output_path(path)
    payload = canonical_bytes(value) + b"\n"
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
        directory = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary.exists():
            temporary.unlink()
