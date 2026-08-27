"""Import-light contract and mutation tests for parallel-v2 tiny triage."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
import sys

import pytest


_RUNTIME_MODULES_BEFORE = {
    name for name in sys.modules if name == "jax" or name.startswith("jax.")
}
import parallel_v2_tiny_triage as launcher  # noqa: E402
import parallel_v2_tiny_triage_contract as contract  # noqa: E402
import parallel_v2_tiny_triage_fakes as fakes  # noqa: E402
_RUNTIME_MODULES_AFTER = {
    name for name in sys.modules if name == "jax" or name.startswith("jax.")
}


HERE = Path(__file__).resolve().parent
WORKER = HERE / "parallel_v2_tiny_triage_worker.py"
LAUNCHER = HERE / "parallel_v2_tiny_triage.py"


@pytest.fixture(scope="module")
def complete() -> dict:
    """Build one source-current complete artifact for isolated mutations."""

    return fakes.complete_artifact()


def _rejects(value: dict) -> None:
    """Require strict verifier rejection without rehashing current sources."""

    with pytest.raises(contract.ContractError):
        contract.verify_artifact(value, check_current_sources=False)


def test_launcher_contract_and_fakes_are_import_light() -> None:
    """Importing run parser, verifier, and fakes must not import JAX."""

    assert _RUNTIME_MODULES_AFTER == _RUNTIME_MODULES_BEFORE


def test_complete_and_deadline_miss_artifacts_remain_nonqualifying() -> None:
    """Accept both observations while deriving the negative deadline outcome."""

    complete = fakes.complete_artifact()
    missed = fakes.complete_artifact(missed_index=0)
    assert contract.verify_artifact(complete, check_current_sources=False) is complete
    assert contract.verify_artifact(missed, check_current_sources=False) is missed
    assert complete["status"] == missed["status"] == "NONQUALIFYING_TRIAGE"
    assert missed["outcome"] == "COMPLETE_DEADLINE_MISS"
    assert len(missed["workers"]) == 2


def test_g1_failure_stops_and_g10_failure_retains_prior_complete() -> None:
    """Accept only the two fixed failure-prefix shapes."""

    g1 = fakes.failure_artifact(0)
    g10 = fakes.failure_artifact(1)
    assert contract.verify_artifact(g1, check_current_sources=False) is g1
    assert contract.verify_artifact(g10, check_current_sources=False) is g10
    assert len(g1["workers"]) == 1
    assert [row["status"] for row in g10["workers"]] == ["COMPLETE", "FAILED"]


@pytest.mark.parametrize(
    ("path", "replacement"),
    (
        (("status",), "QUALIFIED"),
        (("claims", "qualification"), True),
        (("claims", "semantic_parity"), True),
        (("claims", "simultaneous_game_concurrency"), True),
        (("claims", "workflow_latency"), True),
        (("claims", "memory_peak"), True),
        (("claims", "subsecond_guarantee"), True),
        (("workers", 0, "timing", "measured_sample_ns"), [True, 100]),
        (("workers", 0, "timing", "deadline_missed"), True),
        (("workers", 0, "claims", "qualification"), True),
        (("workers", 0, "fixture", "active_mask"), [False]),
        (("workers", 0, "fixture", "every_action_raw_authority_legal"), False),
        (("workers", 0, "compact_output", "semantic_parity_checked"), True),
        (("workers", 0, "route_counts", "positive_lanes"), 1),
        (("workers", 0, "process_lifetime_resource_fact", "latency_rss_polling_performed"), True),
    ),
)
def test_decisive_claim_timing_fixture_and_route_mutations_reject(
    complete: dict, path: tuple, replacement: object
) -> None:
    """Reject overclaims, Boolean-as-integer timing, and decisive input drift."""

    _rejects(fakes.mutate(complete, path, replacement))


def test_coordinate_order_and_g1_stop_policy_are_immutable(complete: dict) -> None:
    """Reject reordered complete workers and a failed G1 with a retained G10."""

    reordered = copy.deepcopy(complete)
    reordered["workers"].reverse()
    _rejects(reordered)
    invalid_stop = fakes.failure_artifact(0)
    manifest = invalid_stop["provenance"]["source_manifest_sha256"]
    invalid_stop["workers"].append(
        fakes.complete_worker(contract.COORDINATES[1], manifest)
    )
    _rejects(invalid_stop)


def test_compile_call_order_progress_and_two_real_samples_are_bound(complete: dict) -> None:
    """Reject a missing compile wall, reordered phase, or a third real sample."""

    no_compile = copy.deepcopy(complete)
    del no_compile["workers"][0]["timing"]["compile_wall_ns"]
    _rejects(no_compile)
    reordered = copy.deepcopy(complete)
    reordered["workers"][0]["progress"][4]["phase"] = "sample_0_complete"
    reordered["workers"][0]["progress_sha256"] = contract.canonical_sha256(
        reordered["workers"][0]["progress"]
    )
    _rejects(reordered)
    three_samples = copy.deepcopy(complete)
    three_samples["workers"][0]["timing"]["measured_sample_ns"].append(100)
    _rejects(three_samples)


def test_output_and_state_digest_substitutions_reject(complete: dict) -> None:
    """Reject same-shape substitutions in either deterministic digest domain."""

    output = fakes.mutate(
        complete,
        ("workers", 0, "consistency", "call_output_digests", 2),
        "0" * 64,
    )
    state = fakes.mutate(
        complete,
        ("workers", 0, "consistency", "call_state_digests", 1),
        "f" * 64,
    )
    _rejects(output)
    _rejects(state)
    projection = fakes.mutate(
        complete, ("workers", 0, "compact_output", "follows"), [False]
    )
    combined = copy.deepcopy(complete)
    combined["workers"][0]["consistency"]["call_combined_digests"] = ["0" * 64] * 4
    combined["workers"][0]["consistency"]["combined_digest_sha256"] = "0" * 64
    _rejects(projection)
    _rejects(combined)


def test_authority_certificate_action_and_pin_binding_reject(complete: dict) -> None:
    """Reject a substituted selected action or pin detached from source bytes."""

    action = fakes.mutate(
        complete,
        ("workers", 0, "fixture", "authority_certificates", 0, "selected_action_id"),
        29,
    )
    pins = copy.deepcopy(complete)
    pins["provenance"]["pins"]["candidate"]["parallel_batch_v2.py"] = "0" * 64
    pins["provenance"]["pins"]["candidate_all_match"] = False
    mask = fakes.mutate(
        complete,
        ("workers", 0, "fixture", "authority_certificates", 0, "raw_authority_mask_sha256"),
        "f" * 64,
    )
    _rejects(action)
    _rejects(pins)
    _rejects(mask)


def test_current_source_mutation_is_rejected_by_full_verify(complete: dict) -> None:
    """Reject a recomputed manifest whose bytes do not match the current closure."""

    changed = copy.deepcopy(complete)
    label = str(contract.RUNTIME_SOURCES[0].relative_to(contract.REPO))
    changed["provenance"]["source_manifest"]["files"][label]["sha256"] = "0" * 64
    unsigned = {
        "files": changed["provenance"]["source_manifest"]["files"],
        "file_count": changed["provenance"]["source_manifest"]["file_count"],
    }
    digest = contract.canonical_sha256(unsigned)
    changed["provenance"]["source_manifest"]["manifest_sha256"] = digest
    changed["provenance"]["source_manifest_sha256"] = digest
    for worker in changed["workers"]:
        worker["provenance"]["source_manifest_sha256"] = digest
    with pytest.raises(contract.ContractError):
        contract.verify_artifact(changed, check_current_sources=True)


def test_atomic_publication_never_overwrites(tmp_path: Path) -> None:
    """Publish once and reject replacement of the existing result target."""

    target = tmp_path / "result.json"
    contract.atomic_publish_json(target, {"kind": "first"})
    with pytest.raises(contract.ContractError):
        contract.atomic_publish_json(target, {"kind": "replacement"})
    assert target.read_bytes() == contract.canonical_bytes({"kind": "first"}) + b"\n"


def test_verify_cleanly_rejects_nonfinite_exponent(tmp_path: Path) -> None:
    """Reject exponent overflow as ContractError rather than leaking ValueError."""

    target = tmp_path / "nonfinite.json"
    target.write_bytes(b'{"value":1e999}\n')
    with pytest.raises(contract.ContractError):
        contract.read_artifact(target)


def test_failure_log_tail_byte_bound_is_enforced() -> None:
    """Reject failure evidence whose textual diagnostics exceed fixed bounds."""

    artifact = fakes.failure_artifact(0)
    artifact["workers"][0]["log_tail"] = "x" * (
        contract.FAILURE_LOG_TAIL_MAX_BYTES + 1
    )
    _rejects(artifact)
    artifact = fakes.failure_artifact(0)
    artifact["workers"][0]["failure_message"] = "x" * (
        contract.FAILURE_MESSAGE_MAX_BYTES + 1
    )
    artifact["failure"]["failure_message"] = artifact["workers"][0][
        "failure_message"
    ]
    _rejects(artifact)


def test_producer_b0_route_partition_crosses_complete_worker_verifier_seam() -> None:
    """Accept producer-authentic B0 routes and diagnose the old false invariant."""

    coordinate = contract.COORDINATES[0]
    manifest = "a" * 64
    worker = fakes.complete_worker(coordinate, manifest)
    assert worker["route_counts"]["chronology_ready_lanes"] == 0
    assert worker["route_counts"]["chronology_ordinary_lanes"] == 1
    accepted, diagnostic = launcher._accept_complete_worker(
        worker, coordinate, manifest
    )
    assert accepted is worker and diagnostic is None

    invalid = copy.deepcopy(worker)
    invalid["route_counts"]["chronology_ready_lanes"] = 1
    projection = contract.canonical_sha256(
        {name: invalid[name] for name in ("compact_output", "schedule_config", "route_counts")}
    )
    consistency = invalid["consistency"]
    consistency["call_projection_digests"] = [projection] * 4
    consistency["projection_digest_sha256"] = projection
    combined = contract.canonical_sha256(
        {
            "output_digest_sha256": consistency["output_digest_sha256"],
            "state_digest_sha256": consistency["state_digest_sha256"],
            "projection_digest_sha256": projection,
        }
    )
    consistency["call_combined_digests"] = [combined] * 4
    consistency["combined_digest_sha256"] = combined
    accepted, diagnostic = launcher._accept_complete_worker(
        invalid, coordinate, manifest
    )
    assert accepted is None
    assert diagnostic == (
        "worker result failed validation; verifier_error=ContractError: "
        "authentic B0 route counts changed; "
        f"canonical_payload_sha256={contract.canonical_sha256(invalid)}; "
        f"canonical_file_bytes={len(contract.canonical_bytes(invalid)) + 1}"
    )
    assert len(diagnostic.encode("utf-8")) <= contract.FAILURE_MESSAGE_MAX_BYTES


def test_public_parser_exposes_only_fixed_run_and_verify(capsys) -> None:
    """Expose no widths, profiles, seeds, warmups, samples, or thresholds."""

    run = launcher._parse_arguments(["run", "--output", "/tmp/result.json"])
    verify = launcher._parse_arguments(["verify", "/tmp/result.json"])
    assert vars(run) == {"command": "run", "output": Path("/tmp/result.json")}
    assert vars(verify) == {"command": "verify", "result": Path("/tmp/result.json")}
    with pytest.raises(SystemExit):
        launcher._parse_arguments(["run", "--output", "/tmp/x.json", "--width", "8"])
    with pytest.raises(SystemExit):
        launcher._parse_arguments(["run", "--out", "/tmp/x.json"])
    capsys.readouterr()


def test_worker_and_supervisor_source_own_required_guards() -> None:
    """Statically bind fresh groups, timeout kill, synchronization, and no RSS poll."""

    launcher_source = LAUNCHER.read_text(encoding="utf-8")
    worker_source = WORKER.read_text(encoding="utf-8")
    ast.parse(launcher_source)
    ast.parse(worker_source)
    assert "start_new_session=True" in launcher_source
    assert "os.killpg" in launcher_source
    assert "timeout=coordinate[\"timeout_seconds\"]" in launcher_source
    assert "program.lower" in worker_source
    assert "lowered.compile()" in worker_source
    assert "jax.block_until_ready(leaf)" in worker_source
    assert "time.perf_counter_ns()" in worker_source
    assert "mcvp_enabled=False" in worker_source
    assert "psutil" not in worker_source
    assert "memory_info" not in worker_source
    assert "latency_rss_polling_performed\": False" in worker_source
