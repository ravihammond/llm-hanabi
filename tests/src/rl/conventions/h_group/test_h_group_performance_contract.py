"""Characterize the checked-in H-Group performance evidence contract."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]


def _load_reference(name: str) -> dict[str, object]:
    """Load one machine-readable H-Group performance reference.

    Args:
        name: Filename of the checked-in performance reference.

    Returns:
        Parsed performance corpus or measurement contract.
    """

    # Read the existing reference directly without creating measurement artifacts.
    path = REPO_ROOT / "docs" / "reference" / name
    return json.loads(path.read_text(encoding="utf-8"))


def test_fixed_performance_corpus_covers_topologies_and_boundary_classes() -> None:
    """The immutable corpus spans every promised topology and work class."""

    # Check the shared case inventory before comparing each training/profiler boundary.
    corpus = _load_reference("h-group-performance-corpus.json")
    cases = corpus["cases"]

    assert corpus["schema_version"] == 1
    assert corpus["game_seed_contract_version"] == 1
    assert {case["num_players"] for case in cases} == {2, 3, 4, 5}
    assert {case["boundary_class"] for case in cases} == {
        "easy",
        "ambiguous",
        "search-heavy",
    }
    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        profiler = case["profiler"]
        training = case["training"]
        assert profiler["replay_boundary"] == len(profiler["preset_action_ids"])
        assert training["replay_boundary"] == profiler["replay_boundary"]
        assert training["archive_prefix_action_ids"] == profiler["preset_action_ids"]
        assert training["selected_action_id"] in profiler["selected_action_ids"]


def test_measurement_contract_fixes_samples_work_and_pre_slice_budgets() -> None:
    """Every migration slice inherits one numerical comparison contract."""

    # Preserve the recorded sampling protocol, work accounting, and comparison budgets.
    contract = _load_reference("h-group-performance-contract.json")
    protocol = contract["measurement_protocol"]
    budgets = contract["pre_slice_budgets"]

    assert protocol["warmup_repetitions"] >= 1
    assert protocol["measured_repetitions"] >= 5
    assert protocol["synchronization"] == "jax.block_until_ready"
    assert set(protocol["separate_metrics"]) == {
        "compile_time_seconds",
        "warm_latency_seconds",
        "xla_output_bytes",
        "xla_temporary_bytes",
        "xla_alias_bytes",
        "host_result_bytes",
        "device_dispatch_count",
        "sampled_process_tree_rss_bytes",
    }
    assert protocol["sampled_rss"]["interval_seconds"] == 0.1
    assert protocol["sampled_rss"]["is_hard_peak_ceiling"] is False
    assert protocol["summary"] == ["median", "minimum", "maximum"]

    assert contract["work_accounting"]["profiler"] == (
        "ReplayScan(T) + SharedPrepare(T) + "
        "sum_{a in legal actions}(L_a + N_a + W_a * R)"
    )
    assert contract["work_accounting"]["training"] == (
        "ArchiveUpdate + Shared/CurrentPrepare + "
        "L_selected + N_selected + W_selected * R"
    )
    assert contract["work_accounting"]["symbols"]["ArchiveUpdate"] == (
        "append one accepted Canonical Transition to HSM Archive State"
    )
    assert contract["work_accounting"]["symbols"]["Shared/CurrentPrepare"] == (
        "shared replay and observer preparation for the current Replay Boundary"
    )
    assert contract["work_accounting"]["training_legal_action_multiplier"] == 1
    assert contract["work_accounting"]["profiler_cross_action_product"] is False
    assert set(contract["work_accounting"]["historical_semantic_ledger"]) == {
        "accepted_action_lowering",
        "accepted_action_search",
        "accepted_action_feasible_worlds",
        "accepted_action_semantic_reduction",
    }

    assert budgets["applies_to_issue_numbers"] == list(range(188, 227))
    assert budgets["semantic_result_mismatches_allowed"] == 0
    assert budgets["maximum_metric_ratio_to_baseline"] == {
        metric: 1.0 for metric in protocol["separate_metrics"]
    }
