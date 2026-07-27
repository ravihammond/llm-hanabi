from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from hanabi_live.config import resolve_play_config
from hanabi_live.control_api import ControlApiError
from hanabi_live.hsm_diagnostics import (
    AuthorityLegalActionProjection,
    DiagnosticCorrelationError,
    DiagnosticNotFoundError,
    LiveHSMRunDiagnostics,
    StaleDiagnosticRequestError,
    debug_capabilities_from_config,
)
from hanabi_live.hsm_inspector import (
    service_hsm_physical_truth_requests,
    service_hsm_snapshot_requests,
)
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    HSMEvaluationRequest,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import (
    empty_full_diagnostic_computation,
    full_diagnostic_outcome,
    selected_action_outcome,
)


class _RecordingLiveAdapter:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.evaluations: list[dict] = []

    def initialize_history(self, **kwargs):
        self.calls.append("initialize")
        archive = SimpleNamespace(
            generation_id=jnp.asarray(kwargs["generation_id"], dtype=jnp.uint32),
            transition_count=jnp.asarray(0, dtype=jnp.int16),
            current_player=jnp.asarray([0, 1, 0], dtype=jnp.int8),
            num_players=jnp.asarray(kwargs["num_players"], dtype=jnp.int8),
            hand_size=jnp.asarray(5, dtype=jnp.int8),
            terminal=jnp.asarray([False, False, False], dtype=jnp.bool_),
            hand_card_ids=jnp.asarray(
                [
                    [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
                    [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
                    [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
                ],
                dtype=jnp.int8,
            ),
            card_identity=jnp.arange(50, dtype=jnp.int8) % 25,
        )
        return SimpleNamespace(
            archive=archive,
            provenance={"source_id": kwargs["source_id"]},
        )

    def project_legal_actions(self, _history, legal_actions):
        self.calls.append("project")
        mask = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        for action in legal_actions:
            mask = mask.at[int(action["id"])].set(True)
        return mask

    def evaluate(self, history, **kwargs):
        self.calls.append("evaluate")
        self.evaluations.append(kwargs)
        return self._result(history, **kwargs)

    def _result(self, history, **kwargs):
        request = HSMEvaluationRequest(
            target_boundary=jnp.asarray(kwargs["target_boundary"], dtype=jnp.int16),
            evidence_boundary=jnp.asarray(kwargs["evidence_boundary"], dtype=jnp.int16),
            perspective_player=jnp.asarray(
                kwargs["perspective_player"], dtype=jnp.int8
            ),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=kwargs["legal_action_mask"],
            semantic_profile=kwargs["semantic_profile"],
        )
        result = empty_hsm_result(
            generation_id=history.archive.generation_id,
            request=request,
        )
        return result.replace(
            action_classification=result.action_classification.replace(
                available=jnp.asarray(True, dtype=jnp.bool_),
                final_follow_mask=result.action_classification.final_follow_mask.at[
                    3
                ].set(True),
            )
        )

    def evaluate_selected_action(self, history, **kwargs):
        self.calls.append("evaluate_selected")
        self.evaluations.append(kwargs)
        result = self._result(history, **kwargs)
        request = HSMEvaluationRequest(
            target_boundary=result.target_boundary,
            evidence_boundary=result.evidence_boundary,
            perspective_player=result.perspective_player,
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=kwargs["legal_action_mask"],
            semantic_profile=kwargs["semantic_profile"],
        )
        return selected_action_outcome(
            result,
            request,
            jnp.asarray(kwargs["selected_action_id"], dtype=jnp.int8),
        )

    def evaluate_full_diagnostic(self, history, **kwargs):
        result = self.evaluate(history, **kwargs)
        boundary = kwargs["target_boundary"]
        actor = (
            None
            if bool(history.archive.terminal[boundary])
            else int(history.archive.current_player[boundary])
        )
        if kwargs["perspective_player"] != actor:
            classification = result.action_classification
            result = result.replace(
                action_classification=classification.replace(
                    available=jnp.asarray(False, dtype=jnp.bool_),
                    final_follow_mask=jnp.zeros_like(classification.final_follow_mask),
                    final_violation_mask=jnp.zeros_like(
                        classification.final_violation_mask
                    ),
                    rule_follow_mask=jnp.zeros_like(classification.rule_follow_mask),
                    rule_violation_mask=jnp.zeros_like(
                        classification.rule_violation_mask
                    ),
                    focused_meaning_mask=jnp.zeros_like(
                        classification.focused_meaning_mask
                    ),
                    semantic_evidence_mask=jnp.zeros_like(
                        classification.semantic_evidence_mask
                    ),
                )
            )
        request = HSMEvaluationRequest(
            target_boundary=result.target_boundary,
            evidence_boundary=result.evidence_boundary,
            perspective_player=result.perspective_player,
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=kwargs["legal_action_mask"],
            semantic_profile=kwargs["semantic_profile"],
        )
        computation = empty_full_diagnostic_computation(result)
        diagnoses = computation.diagnoses.replace(
            count=jnp.asarray(1, dtype=jnp.int32),
            valid=computation.diagnoses.valid.at[0].set(True),
            physical_guard=computation.diagnoses.physical_guard.replace(
                count=computation.diagnoses.physical_guard.count.at[0].set(1),
                valid=computation.diagnoses.physical_guard.valid.at[0, 0].set(True),
                physical_feasibility_proven=(
                    computation.diagnoses.physical_guard.physical_feasibility_proven.at[
                        0, 0
                    ].set(True)
                ),
                evidence_boundary=(
                    computation.diagnoses.physical_guard.evidence_boundary.at[0, 0].set(
                        result.evidence_boundary
                    )
                ),
                semantic_profile_id=(
                    computation.diagnoses.physical_guard.semantic_profile_id.at[
                        0, 0
                    ].set(result.semantic_profile_id)
                ),
            ),
        )
        return full_diagnostic_outcome(
            computation.replace(diagnoses=diagnoses),
            request,
        )

    def consume_public_event(self, history, _event):
        self.calls.append("consume")
        history.archive.transition_count = jnp.asarray(1, dtype=jnp.int16)
        return history


class _FailingSnapshotAdapter(_RecordingLiveAdapter):
    fail = False

    def evaluate(self, history, **kwargs):
        if self.fail:
            raise RuntimeError("exact solver defect")
        return super().evaluate(history, **kwargs)


class _TypedFailingSnapshotAdapter(_RecordingLiveAdapter):
    def evaluate_full_diagnostic(self, history, **kwargs):
        result = self._result(history, **kwargs)
        result = result.replace(
            solver_diagnostics=result.solver_diagnostics.replace(
                retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
            )
        )
        request = HSMEvaluationRequest(
            target_boundary=result.target_boundary,
            evidence_boundary=result.evidence_boundary,
            perspective_player=result.perspective_player,
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=kwargs["legal_action_mask"],
            semantic_profile=kwargs["semantic_profile"],
        )
        return full_diagnostic_outcome(
            empty_full_diagnostic_computation(result),
            request,
        )


class _MismatchedSnapshotAdapter(_RecordingLiveAdapter):
    def evaluate_full_diagnostic(self, history, **kwargs):
        outcome = super().evaluate_full_diagnostic(history, **kwargs)
        mismatched = outcome.success.replace(
            result=outcome.success.result.replace(
                generation_id=jnp.asarray(8, dtype=jnp.uint32)
            )
        )
        return outcome.replace(success=mismatched)


class _TerminalLiveAdapter(_RecordingLiveAdapter):
    def consume_public_event(self, history, event):
        history = super().consume_public_event(history, event)
        history.archive.terminal = history.archive.terminal.at[1].set(True)
        return history


class _BlockingSnapshotAdapter(_RecordingLiveAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.block_snapshots = False
        self.snapshot_entries = 0
        self.snapshot_started = threading.Event()
        self.snapshot_release = threading.Event()

    def evaluate(self, history, **kwargs):
        if self.block_snapshots:
            self.snapshot_entries += 1
            if self.snapshot_entries == 1:
                self.snapshot_started.set()
                assert self.snapshot_release.wait(timeout=5)
        return super().evaluate(history, **kwargs)


class _RecordingSnapshotPublisher:
    def __init__(self) -> None:
        self.publications: list[dict] = []
        self.failure_publications: list[dict] = []
        self.unavailable_publications: list[dict] = []

    def publish_hsm_snapshot(self, _session_id, **publication):
        self.publications.append(publication)

    def publish_hsm_snapshot_failure(self, _session_id, **publication):
        self.failure_publications.append(publication)

    def publish_hsm_snapshot_unavailable(self, _session_id, **publication):
        self.unavailable_publications.append(publication)

    def publish_hsm_physical_truth(self, _session_id, **publication):
        self.publications.append(publication)

    def publish_hsm_physical_truth_failure(self, _session_id, **publication):
        self.failure_publications.append(publication)


class _RetryingSnapshotPublisher(_RecordingSnapshotPublisher):
    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    def publish_hsm_snapshot(self, _session_id, **publication):
        self.attempts += 1
        if self.attempts == 1:
            raise ControlApiError(
                "delivery unavailable",
                status_code=503,
                retryable=True,
            )
        super().publish_hsm_snapshot(_session_id, **publication)


def _authority_projection(*legal_action_ids: int) -> AuthorityLegalActionProjection:
    mask = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
    for action_id in legal_action_ids:
        mask = mask.at[action_id].set(True)
    return AuthorityLegalActionProjection.from_mask(mask)


def _snapshot_transport_request(
    *,
    server_request_id: int,
    client_request_id: int,
    identity: str = "alice",
    generation_id: int = 7,
    target_boundary: int = 0,
    evidence_boundary: int = 0,
    perspective_player: int = 0,
    actor_player: int = 0,
    legal_action_ids: tuple[int, ...] = (3,),
) -> dict:
    return {
        "identity": identity,
        "server_request_id": server_request_id,
        "client_request_id": client_request_id,
        "archive_generation_id": generation_id,
        "target_boundary": target_boundary,
        "evidence_boundary": evidence_boundary,
        "perspective_player": perspective_player,
        "actor_player": actor_player,
        "semantic_profile_id": 1,
        "authority_legal_projection": _authority_projection(
            *legal_action_ids
        ).to_transport(),
    }


def test_accepted_action_captures_the_pre_action_result_before_advancing(
    tmp_path,
) -> None:
    adapter = _RecordingLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )

    record = diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}, {"id": 4}],
    )

    assert adapter.calls == [
        "initialize",
        "project",
        "project",
        "evaluate_selected",
        "consume",
    ]
    assert int(record.target_boundary) == 0
    assert int(record.selected_action_id) == 3
    assert bool(record.final_follow)
    assert diagnostics.action_time_records == (record,)


def test_switched_perspective_retains_the_immutable_action_time_result(
    tmp_path,
) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_RecordingLiveAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    captured = diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}, {"id": 4}],
    )

    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )
    diagnostics.resolve_pending_snapshots()
    ready = diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )

    assert ready.status == "ready"
    assert ready.action_time_record is captured
    assert int(ready.action_time_record.perspective_player) == 0


def test_diagnostic_authority_uses_only_resolved_stable_identity_capabilities() -> None:
    resolved = resolve_play_config(
        {
            "mode": "single_game",
            "game": {"seed": 1},
            "hsm_debug_spectator": True,
            "players": [
                {"human": {"hsm_debug": "own_perspective"}},
                "random",
            ],
        }
    )

    assert debug_capabilities_from_config(resolved) == {
        "roster_player_0": "own_perspective",
        "hsm_debug_spectator": "switchable",
    }


def test_unknown_server_identity_never_discloses_diagnostic_lifecycle(
    tmp_path,
) -> None:
    adapter = _FailingSnapshotAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )

    with pytest.raises(DiagnosticNotFoundError):
        diagnostics.request_snapshot(
            identity="unknown-viewer",
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=0,
        )

    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}],
    )
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )
    adapter.fail = True
    diagnostics.resolve_pending_snapshots()

    unavailable = diagnostics.request_snapshot(
        identity="alice",
        archive_generation_id=7,
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
        semantic_profile_id=1,
        authority_legal_projection=_authority_projection(3),
    )
    assert unavailable.status == "unavailable"

    with pytest.raises(DiagnosticNotFoundError):
        diagnostics.request_snapshot(
            identity="unknown-viewer",
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=0,
        )


def test_snapshot_request_rejects_a_stale_server_archive_generation(tmp_path) -> None:
    adapter = _RecordingLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    with pytest.raises(StaleDiagnosticRequestError, match="Archive Generation"):
        diagnostics.request_snapshot(
            identity="alice",
            archive_generation_id=6,
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=0,
        )

    assert adapter.evaluations == []


def test_snapshot_result_must_match_its_exact_requested_coordinate(tmp_path) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_MismatchedSnapshotAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    diagnostics.request_snapshot(
        identity="alice",
        archive_generation_id=7,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )

    diagnostics.resolve_pending_snapshots()
    unavailable = diagnostics.request_snapshot(
        identity="alice",
        archive_generation_id=7,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        semantic_profile_id=1,
        authority_legal_projection=_authority_projection(3),
    )
    assert unavailable.status == "unavailable"


def test_server_authorized_identities_gate_and_singleflight_exact_snapshots(
    tmp_path,
) -> None:
    adapter = _RecordingLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={
            "alice": "own_perspective",
            "hsm_debug_spectator": "switchable",
            "bob": "none",
        },
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}, {"id": 4}],
    )
    with pytest.raises(DiagnosticNotFoundError):
        diagnostics.request_snapshot(
            identity="unknown-viewer",
            target_boundary=0,
            evidence_boundary=1,
            perspective_player=0,
        )
    with pytest.raises(PermissionError, match="own perspective"):
        diagnostics.request_snapshot(
            identity="alice",
            target_boundary=0,
            evidence_boundary=1,
            perspective_player=1,
        )

    first = diagnostics.request_snapshot(
        identity="hsm_debug_spectator",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )
    concurrent = diagnostics.request_snapshot(
        identity="hsm_debug_spectator",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )

    assert first.status == concurrent.status == "pending"
    assert len(adapter.evaluations) == 1
    diagnostics.resolve_pending_snapshots()
    ready = diagnostics.request_snapshot(
        identity="hsm_debug_spectator",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )
    assert ready.status == "ready"
    assert ready.result is not None
    assert ready.result.aggregate_action_classifications == ()
    assert len(adapter.evaluations) == 2


def test_normal_live_publication_includes_correlated_diagnoses(tmp_path) -> None:
    adapter = _RecordingLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}, {"id": 4}],
    )
    request = _snapshot_transport_request(
        server_request_id=13,
        client_request_id=91,
        evidence_boundary=1,
        legal_action_ids=(3, 4),
    )
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=0,
    )
    diagnostics.resolve_pending_snapshots()
    publisher = _RecordingSnapshotPublisher()

    service_hsm_snapshot_requests(
        [request],
        diagnostics=diagnostics,
        control_client=publisher,
        session_id="game-1",
        player_names=["Alice", "Bob"],
    )

    assert publisher.publications[0]["snapshot"]["diagnoses"][0]["label"].startswith(
        "hsm-diagnosis:"
    )
    action_time = publisher.publications[0]["snapshot"][
        "action_time_classification"
    ]
    assert {
        key: action_time[key]
        for key in (
            "generation_id",
            "target_boundary",
            "evidence_boundary",
            "perspective_player",
            "semantic_profile_id",
            "selected_action_id",
            "final_follow",
            "final_violation",
        )
    } == {
        "generation_id": 7,
        "target_boundary": 0,
        "evidence_boundary": 0,
        "perspective_player": 0,
        "semantic_profile_id": 1,
        "selected_action_id": 3,
        "final_follow": True,
        "final_violation": False,
    }
    assert len(action_time["rule_follow"]) == len(action_time["rule_violation"])


def test_live_publication_preserves_the_exact_server_response_identity(
    tmp_path,
) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_RecordingLiveAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    diagnostics.request_snapshot(
        identity="alice",
        archive_generation_id=7,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )
    diagnostics.resolve_pending_snapshots()
    publisher = _RecordingSnapshotPublisher()

    service_hsm_snapshot_requests(
        [
            _snapshot_transport_request(
                server_request_id=13,
                client_request_id=91,
            )
        ],
        diagnostics=diagnostics,
        control_client=publisher,
        session_id="game-1",
        player_names=["Alice", "Bob"],
    )

    publication = publisher.publications[0]
    assert {
        key: publication[key]
        for key in (
            "server_request_id",
            "client_request_id",
            "archive_generation_id",
            "target_boundary",
            "evidence_boundary",
            "perspective_player",
        )
    } == {
        "server_request_id": 13,
        "client_request_id": 91,
        "archive_generation_id": 7,
        "target_boundary": 0,
        "evidence_boundary": 0,
        "perspective_player": 0,
    }
    assert publication["actor_player"] == 0
    assert {
        "generationID",
        "targetBoundary",
        "evidenceBoundary",
        "perspectivePlayer",
    }.isdisjoint(publication["snapshot"])


def test_transport_projection_and_profile_must_match_live_authority(tmp_path) -> None:
    adapter = _RecordingLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    publisher = _RecordingSnapshotPublisher()

    mismatched_projection = _snapshot_transport_request(
        server_request_id=20,
        client_request_id=120,
        legal_action_ids=(4,),
    )
    with pytest.raises(DiagnosticCorrelationError, match="live authority"):
        service_hsm_snapshot_requests(
            [mismatched_projection],
            diagnostics=diagnostics,
            control_client=publisher,
            session_id="game-1",
            player_names=["Alice", "Bob"],
        )

    mismatched_profile = _snapshot_transport_request(
        server_request_id=21,
        client_request_id=121,
    )
    mismatched_profile["semantic_profile_id"] = 2
    with pytest.raises(DiagnosticCorrelationError, match="semantic profile"):
        service_hsm_snapshot_requests(
            [mismatched_profile],
            diagnostics=diagnostics,
            control_client=publisher,
            session_id="game-1",
            player_names=["Alice", "Bob"],
        )

    assert adapter.evaluations == []
    assert publisher.publications == []


def test_retryable_snapshot_delivery_keeps_the_exact_result_for_retry(tmp_path) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_RecordingLiveAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )
    diagnostics.resolve_pending_snapshots()
    request = _snapshot_transport_request(
        server_request_id=22,
        client_request_id=122,
    )
    publisher = _RetryingSnapshotPublisher()

    for _attempt in range(2):
        service_hsm_snapshot_requests(
            [request],
            diagnostics=diagnostics,
            control_client=publisher,
            session_id="game-1",
            player_names=["Alice", "Bob"],
        )

    assert publisher.attempts == 2
    assert publisher.publications[0]["server_request_id"] == 22


def test_snapshot_requests_use_only_authority_published_legal_actions(tmp_path) -> None:
    adapter = _RecordingLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}, {"id": 4}])

    response = diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )
    diagnostics.resolve_pending_snapshots()

    assert response.status == "pending"
    assert bool(adapter.evaluations[-1]["legal_action_mask"][3])
    assert bool(adapter.evaluations[-1]["legal_action_mask"][4])


def test_authority_legal_actions_are_projected_once_per_replay_boundary(
    tmp_path,
) -> None:
    adapter = _RecordingLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )

    diagnostics.publish_current_legal_actions([{"id": 3}, {"id": 4}])
    diagnostics.publish_current_legal_actions([{"id": 3}, {"id": 4}])

    assert adapter.calls.count("project") == 1


def test_terminal_boundary_has_no_fabricated_decision_actor(tmp_path) -> None:
    adapter = _TerminalLiveAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={"type": "action_applied", "turn_index": 0, "action": {"id": 3}},
        legal_actions=[{"id": 3}],
    )
    response = diagnostics.request_snapshot(
        identity="alice",
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
    )
    diagnostics.resolve_pending_snapshots()
    ready = diagnostics.request_snapshot(
        identity="alice",
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
    )

    assert response.status == "pending"
    assert ready.result is not None
    assert ready.result.aggregate_action_classifications == ()
    assert not any(ready.legal_action_mask or ())


def test_physical_truth_has_a_separate_role_and_context_gate(tmp_path) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={
            "alice": "switchable",
            "hsm_debug_spectator": "switchable",
        },
        physical_truth_grants={"hsm_debug_spectator"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_RecordingLiveAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    with pytest.raises(PermissionError, match="Physical Truth"):
        diagnostics.request_physical_truth(
            identity="alice",
            target_boundary=0,
            perspective_player=0,
        )

    spectator_truth = diagnostics.request_physical_truth(
        identity="hsm_debug_spectator",
        archive_generation_id=7,
        target_boundary=0,
        perspective_player=0,
    )

    assert spectator_truth.hand_identities[0] == (0, 1, 2, 3, 4)


def test_physical_truth_uses_a_separate_correlated_publication_path(tmp_path) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"debug-viewer": "switchable"},
        physical_truth_grants={"debug-viewer"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_RecordingLiveAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    publisher = _RecordingSnapshotPublisher()

    service_hsm_physical_truth_requests(
        [
            {
                "identity": "debug-viewer",
                "server_request_id": 31,
                "client_request_id": 131,
                "archive_generation_id": 7,
                "target_boundary": 0,
                "perspective_player": 1,
            }
        ],
        diagnostics=diagnostics,
        control_client=publisher,
        session_id="game-1",
    )

    assert publisher.publications[0]["server_request_id"] == 31
    assert publisher.publications[0]["overlay"]["cards"][0] == {
        "stableCardID": 0,
        "identity": 0,
    }
    assert "snapshot" not in publisher.publications[0]


def test_concurrent_snapshot_resolvers_compute_one_exact_result(tmp_path) -> None:
    adapter = _BlockingSnapshotAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}],
    )
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )
    adapter.block_snapshots = True
    first = threading.Thread(target=diagnostics.resolve_pending_snapshots)
    second = threading.Thread(target=diagnostics.resolve_pending_snapshots)

    first.start()
    assert adapter.snapshot_started.wait(timeout=5)
    second.start()
    second.join(timeout=1)
    during = diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )
    adapter.snapshot_release.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert not first.is_alive()
    assert not second.is_alive()
    assert during.status == "pending"
    assert adapter.snapshot_entries == 1


def test_snapshot_polling_stays_responsive_while_exact_evaluation_runs(
    tmp_path,
) -> None:
    adapter = _BlockingSnapshotAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    publisher = _RecordingSnapshotPublisher()
    request = _snapshot_transport_request(
        server_request_id=11,
        client_request_id=71,
    )
    adapter.block_snapshots = True

    started = time.monotonic()
    service_hsm_snapshot_requests(
        [request],
        diagnostics=diagnostics,
        control_client=publisher,
        session_id="game-1",
        player_names=["Alice", "Bob"],
    )
    elapsed = time.monotonic() - started

    assert elapsed < 0.5
    assert adapter.snapshot_started.wait(timeout=1)
    assert publisher.publications == []

    adapter.snapshot_release.set()
    deadline = time.monotonic() + 2
    while not publisher.publications and time.monotonic() < deadline:
        service_hsm_snapshot_requests(
            [request],
            diagnostics=diagnostics,
            control_client=publisher,
            session_id="game-1",
            player_names=["Alice", "Bob"],
        )
        time.sleep(0.01)

    assert publisher.publications[0]["server_request_id"] == 11


def test_background_snapshot_evaluations_are_serialized(tmp_path) -> None:
    adapter = _BlockingSnapshotAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=1,
    )
    adapter.block_snapshots = True

    diagnostics.schedule_pending_snapshots()
    assert adapter.snapshot_started.wait(timeout=1)
    time.sleep(0.05)

    assert adapter.snapshot_entries == 1
    adapter.snapshot_release.set()


def test_run_shutdown_waits_for_the_snapshot_worker_before_deleting_store(
    tmp_path,
) -> None:
    adapter = _BlockingSnapshotAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )
    temporary_path = diagnostics.temporary_path
    adapter.block_snapshots = True
    diagnostics.schedule_pending_snapshots()
    assert adapter.snapshot_started.wait(timeout=1)
    closed = threading.Event()

    def close_diagnostics() -> None:
        diagnostics.close()
        closed.set()

    close_thread = threading.Thread(target=close_diagnostics)
    close_thread.start()

    assert not closed.wait(timeout=0.05)
    assert temporary_path.exists()
    adapter.snapshot_release.set()
    close_thread.join(timeout=2)
    assert closed.is_set()
    assert not temporary_path.exists()


def test_unexpected_snapshot_defect_publishes_unavailable_without_typed_failure(
    tmp_path,
) -> None:
    adapter = _FailingSnapshotAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    request = _snapshot_transport_request(
        server_request_id=12,
        client_request_id=72,
    )
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )
    adapter.fail = True
    diagnostics.resolve_pending_snapshots()
    publisher = _RecordingSnapshotPublisher()

    service_hsm_snapshot_requests(
        [request],
        diagnostics=diagnostics,
        control_client=publisher,
        session_id="game-1",
        player_names=["Alice", "Bob"],
    )

    assert publisher.failure_publications == []
    assert publisher.unavailable_publications == [
        {
            "protocol_version": 1,
            "server_request_id": 12,
            "client_request_id": 72,
            "archive_generation_id": 7,
            "target_boundary": 0,
            "evidence_boundary": 0,
            "perspective_player": 0,
            "actor_player": 0,
            "semantic_profile_id": 1,
            "authority_legal_projection_digest": _authority_projection(3).digest,
            "reason_code": "diagnostics_unavailable",
            "error": "HSM diagnostics are unavailable.",
        }
    ]


def test_typed_snapshot_failure_is_published_without_terminating_live_authority(
    tmp_path,
) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_TypedFailingSnapshotAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    request = _snapshot_transport_request(
        server_request_id=14,
        client_request_id=74,
    )
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )

    diagnostics.resolve_pending_snapshots()
    publisher = _RecordingSnapshotPublisher()
    service_hsm_snapshot_requests(
        [request],
        diagnostics=diagnostics,
        control_client=publisher,
        session_id="game-1",
        player_names=["Alice", "Bob"],
    )

    assert publisher.publications == []
    assert publisher.failure_publications[0]["failure"]["category"] == (
        "semantic_program_unsatisfiable"
    )
    assert (
        diagnostics.request_snapshot(
            identity="alice",
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=0,
        ).status
        == "failed"
    )


def test_run_store_retains_completed_artifacts_and_scavenges_abandoned_stores(
    tmp_path,
) -> None:
    temporary_root = tmp_path / "temporary"
    retention_root = tmp_path / "retained"
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=temporary_root,
        retention_root=retention_root,
        adapter=_RecordingLiveAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}],
    )
    temporary_path = diagnostics.temporary_path
    abandoned = temporary_root / "hsm-diagnostics-abandoned"
    abandoned.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    linked = temporary_root / "hsm-diagnostics-linked"
    linked.symlink_to(outside, target_is_directory=True)
    old = time.time() - 7200
    os.utime(abandoned, (old, old))
    os.utime(outside, (old, old))
    os.utime(temporary_path, (old, old))

    removed = LiveHSMRunDiagnostics.scavenge_abandoned(
        temporary_root, older_than_seconds=3600, now=time.time()
    )
    assert temporary_path.is_dir()
    diagnostics.close()

    assert removed == (abandoned,)
    assert not abandoned.exists()
    assert linked.is_symlink()
    assert outside.is_dir()
    assert not temporary_path.exists()
    assert (retention_root / "run-1" / "action_time_records.jsonl").is_file()
    assert (retention_root / "run-1" / "reconstruction_inputs.jsonl").is_file()
    assert (retention_root / "run-1" / "semantic_configuration.jsonl").is_file()
    assert (retention_root / "run-1" / "association_provenance.jsonl").is_file()


def test_run_identifier_cannot_escape_retention_paths(tmp_path) -> None:
    retention_root = tmp_path / "retained"
    diagnostics = LiveHSMRunDiagnostics(
        run_id="..",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path / "temporary",
        retention_root=retention_root,
        adapter=_RecordingLiveAdapter(),
    )

    retained_paths = list(retention_root.iterdir())
    assert [path.parent for path in retained_paths] == [retention_root]
    assert not (tmp_path / "semantic_configuration.jsonl").exists()
    assert retained_paths[0].name not in {"", ".", ".."}
    diagnostics.close()


def test_disabled_diagnostics_resolve_later_requests_as_unavailable(
    tmp_path,
) -> None:
    adapter = _FailingSnapshotAdapter()
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "switchable"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="game-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={
            "type": "action_applied",
            "turn_index": 0,
            "action": {"id": 3},
        },
        legal_actions=[{"id": 3}],
    )
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
    )
    adapter.fail = True

    diagnostics.resolve_pending_snapshots()

    response = diagnostics.request_snapshot(
        identity="alice",
        archive_generation_id=7,
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
        semantic_profile_id=1,
        authority_legal_projection=_authority_projection(3),
    )
    assert response.status == "unavailable"


def test_replacement_game_keeps_authorized_identity_but_updates_its_seat(
    tmp_path,
) -> None:
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path,
        adapter=_RecordingLiveAdapter(),
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="attempt-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.accept_action(
        event={"type": "action_applied", "turn_index": 0, "action": {"id": 3}},
        legal_actions=[{"id": 3}],
    )
    assert len(diagnostics.action_time_records) == 1
    diagnostics.start_game(
        generation_id=8,
        source_id="attempt-2",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 1, "bob": 0},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])

    assert diagnostics.action_time_records == ()
    with pytest.raises(PermissionError, match="own perspective"):
        diagnostics.request_snapshot(
            identity="alice",
            target_boundary=0,
            evidence_boundary=0,
            perspective_player=0,
        )
    response = diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=1,
    )
    assert response.status == "pending"


def test_replacement_generation_discards_an_old_inflight_snapshot(tmp_path) -> None:
    adapter = _BlockingSnapshotAdapter()
    retention_root = tmp_path / "retained"
    diagnostics = LiveHSMRunDiagnostics(
        run_id="run-1",
        participant_capabilities={"alice": "own_perspective"},
        semantic_profile=semantic_profile_from_config({}),
        temporary_root=tmp_path / "temporary",
        retention_root=retention_root,
        adapter=adapter,
    )
    diagnostics.start_game(
        generation_id=7,
        source_id="attempt-1",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    diagnostics.publish_current_legal_actions([{"id": 3}])
    diagnostics.request_snapshot(
        identity="alice",
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
    )
    adapter.block_snapshots = True
    diagnostics.schedule_pending_snapshots()
    assert adapter.snapshot_started.wait(timeout=1)

    diagnostics.start_game(
        generation_id=8,
        source_id="attempt-2",
        deck_order=[(0, 0)] * 50,
        roster_player_to_seat={"alice": 0, "bob": 1},
    )
    adapter.snapshot_release.set()
    diagnostics.close()

    assert not (retention_root / "run-1" / "diagnostic_snapshots.jsonl").exists()
