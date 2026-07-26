"""Run-scoped temporal HSM diagnostic authority for Hanabi.live."""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import re
import secrets
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import jax.numpy as jnp
import numpy as np

from hanabi_live.hsm_capability import HSM_DEBUG_CAPABILITIES
from obl.obl_train.conventions.h_group.config import SemanticProfile
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    ActionTimeClassificationRecord,
    HSMEvaluationFailure,
    HSMFullDiagnosticPayload,
    HSMSelectedActionProjection,
)
from obl.obl_train.conventions.h_group.semantics import (
    MaterializedHSMFullDiagnostic,
    materialize_full_diagnostic,
)
from obl.obl_train.conventions.h_group.workflow_adapters import HanabiLiveHSMAdapter

_STORE_PREFIX = "hsm-diagnostics-"
HSM_PROTOCOL_VERSION = 1
LEGAL_ACTION_PROJECTION_ENCODING = "canonical-action-legality-v1"
_RETAINED_ARTIFACT_ALLOWLIST = frozenset(
    {
        "semantic_configuration.jsonl",
        "reconstruction_inputs.jsonl",
        "association_provenance.jsonl",
        "action_time_records.jsonl",
        "diagnostic_snapshots.jsonl",
    }
)
_WORKER_SHUTDOWN_TIMEOUT_SECONDS = 5.0


def debug_capabilities_from_config(
    resolved_config: Mapping[str, Any],
) -> dict[str, str]:
    """Extract only server-resolved stable identities with debug authority."""

    capabilities: dict[str, str] = {}
    for player in resolved_config.get("roster_players", ()):
        capability = player.get("hsm_debug_capability", "none")
        if capability != "none":
            capabilities[str(player["roster_player_id"])] = str(capability)
    spectator = resolved_config.get("hsm_debug_spectator")
    if isinstance(spectator, Mapping):
        capabilities[str(spectator["identity"])] = str(spectator["capability"])
    invalid = set(capabilities.values()) - HSM_DEBUG_CAPABILITIES
    if invalid:
        raise ValueError(f"unsupported HSM Debug Capability: {sorted(invalid)}")
    return capabilities


def debug_physical_truth_grants_from_config(
    resolved_config: Mapping[str, Any],
) -> frozenset[str]:
    """Extract identities with an explicit, independent Physical Truth grant."""

    granted = {
        str(player["roster_player_id"])
        for player in resolved_config.get("roster_players", ())
        if player.get("hsm_physical_truth_grant") is True
    }
    spectator = resolved_config.get("hsm_debug_spectator")
    if isinstance(spectator, Mapping) and spectator.get("physical_truth_grant") is True:
        granted.add(str(spectator["identity"]))
    return frozenset(granted)


class DiagnosticNotFoundError(LookupError):
    """Represent an absent endpoint without disclosing diagnostic enablement."""


class StaleDiagnosticRequestError(RuntimeError):
    """Reject a request whose server-owned Archive Generation is no longer active."""


class DiagnosticCorrelationError(RuntimeError):
    """Reject transport coordinates that do not name one exact HSM evaluation."""


class DiagnosticUnavailableError(RuntimeError):
    """Report that run-scoped diagnostics were disabled after an internal defect."""


@dataclass(frozen=True)
class AuthorityLegalActionProjection:
    """Canonical authority legality and its map-order-independent digest."""

    legality: tuple[bool, ...]
    digest: str
    encoding: str = LEGAL_ACTION_PROJECTION_ENCODING

    @classmethod
    def from_mask(
        cls,
        mask: Sequence[bool] | np.ndarray | jnp.ndarray,
    ) -> "AuthorityLegalActionProjection":
        """Materialize the canonical transport projection from a numeric mask."""

        values = tuple(bool(value) for value in np.asarray(mask, dtype=bool).tolist())
        if len(values) != MAX_ACTIONS:
            raise DiagnosticCorrelationError(
                f"authority legal projection must contain {MAX_ACTIONS} actions"
            )
        return cls(legality=values, digest=_legal_projection_digest(values))

    @classmethod
    def from_transport(
        cls,
        value: Mapping[str, Any],
    ) -> "AuthorityLegalActionProjection":
        """Strictly validate one server-owned legal-action projection."""

        if not isinstance(value, Mapping):
            raise DiagnosticCorrelationError(
                "authority legal projection must be a mapping"
            )
        if set(value) != {"encoding", "actions", "digest"}:
            raise DiagnosticCorrelationError(
                "authority legal projection has an unsupported schema"
            )
        encoding = value["encoding"]
        if encoding != LEGAL_ACTION_PROJECTION_ENCODING:
            raise DiagnosticCorrelationError(
                "authority legal projection encoding is not supported"
            )
        actions = value["actions"]
        if not isinstance(actions, list) or len(actions) != MAX_ACTIONS:
            raise DiagnosticCorrelationError(
                f"authority legal projection must contain {MAX_ACTIONS} actions"
            )
        legality: list[bool] = []
        for expected_action_id, action in enumerate(actions):
            if not isinstance(action, Mapping) or set(action) != {
                "canonical_action_id",
                "legal",
            }:
                raise DiagnosticCorrelationError(
                    "authority legal projection action has an unsupported schema"
                )
            action_id = action["canonical_action_id"]
            legal = action["legal"]
            if (
                isinstance(action_id, bool)
                or not isinstance(action_id, int)
                or action_id != expected_action_id
            ):
                raise DiagnosticCorrelationError(
                    "authority legal projection action IDs must be sorted and complete"
                )
            if not isinstance(legal, bool):
                raise DiagnosticCorrelationError(
                    "authority legal projection legality must be boolean"
                )
            legality.append(legal)
        digest = value["digest"]
        expected_digest = _legal_projection_digest(legality)
        if not isinstance(digest, str) or digest != expected_digest:
            raise DiagnosticCorrelationError(
                "authority legal projection digest does not match its actions"
            )
        return cls(legality=tuple(legality), digest=digest, encoding=encoding)

    def to_transport(self) -> dict[str, Any]:
        """Return the canonical JSON-compatible authority projection."""

        return {
            "encoding": self.encoding,
            "actions": [
                {"canonical_action_id": action_id, "legal": legal}
                for action_id, legal in enumerate(self.legality)
            ],
            "digest": self.digest,
        }


@dataclass(frozen=True)
class DiagnosticSnapshotKey:
    """Exact cache coordinate for one observer-relative diagnostic result."""

    generation_id: int
    target_boundary: int
    evidence_boundary: int
    perspective_player: int
    semantic_profile_id: int
    legal_action_projection: tuple[bool, ...]
    legal_action_projection_digest: str


@dataclass(frozen=True)
class DiagnosticSnapshotResponse:
    """Visible loading or completed state for one exact snapshot request."""

    status: str
    actor_player: int | None
    key: DiagnosticSnapshotKey
    result: MaterializedHSMFullDiagnostic | None = None
    failure: HSMEvaluationFailure | None = None
    action_time_record: ActionTimeClassificationRecord | None = None
    legal_action_mask: tuple[bool, ...] | None = None


@dataclass(frozen=True)
class PhysicalTruthSnapshot:
    """Separately authorized physical identities for hands at one boundary."""

    generation_id: int
    target_boundary: int
    hand_card_ids: tuple[tuple[int, ...], ...]
    hand_identities: tuple[tuple[int, ...], ...]


class _DiagnosticArtifactStore:
    """Own diagnostic artifact paths, retention writes, and the active lease."""

    def __init__(
        self,
        *,
        run_id: str,
        temporary_root: Path,
        retention_root: Path | None,
    ) -> None:
        safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
        if safe_run_id != run_id or safe_run_id in {"", ".", ".."}:
            prefix = safe_run_id.strip("._-") or "run"
            digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:12]
            safe_run_id = f"{prefix}-{digest}"
        self.url_run_id = safe_run_id
        self.temporary_path = temporary_root / (
            f"{_STORE_PREFIX}{safe_run_id}-{secrets.token_hex(8)}"
        )
        self.temporary_path.mkdir(parents=True, exist_ok=False)
        self._lease_stream = (self.temporary_path / ".active.lock").open("a+")
        fcntl.flock(self._lease_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        self._retention_path = (
            None if retention_root is None else retention_root / safe_run_id
        )
        if self._retention_path is not None:
            self._retention_path.mkdir(parents=True, exist_ok=True)

    def append(self, filename: str, value: Any) -> None:
        """Append one JSON-lines artifact to temporary and retained stores."""

        encoded = json.dumps(_jsonable(value), sort_keys=True) + "\n"
        roots = [self.temporary_path]
        if (
            self._retention_path is not None
            and filename in _RETAINED_ARTIFACT_ALLOWLIST
        ):
            roots.append(self._retention_path)
        for root in roots:
            with (root / filename).open("a", encoding="utf-8") as stream:
                stream.write(encoded)

    def close(self) -> None:
        """Release the active lease and delete temporary artifacts."""

        if not self._lease_stream.closed:
            fcntl.flock(self._lease_stream.fileno(), fcntl.LOCK_UN)
            self._lease_stream.close()
        if self.temporary_path.exists():
            shutil.rmtree(self.temporary_path)

    @staticmethod
    def scavenge_abandoned(
        temporary_root: Path,
        *,
        older_than_seconds: float,
        now: float | None,
    ) -> tuple[Path, ...]:
        """Remove aged stores only after acquiring their abandoned lease."""

        if older_than_seconds < 0:
            raise ValueError("abandoned-store age must be non-negative")
        if not temporary_root.exists():
            return ()
        cutoff = (time.time() if now is None else now) - older_than_seconds
        removed = []
        for candidate in sorted(temporary_root.iterdir()):
            if (
                candidate.is_dir()
                and not candidate.is_symlink()
                and candidate.name.startswith(_STORE_PREFIX)
                and candidate.stat().st_mtime <= cutoff
            ):
                lease_path = candidate / ".active.lock"
                with lease_path.open("a+") as lease_stream:
                    try:
                        fcntl.flock(
                            lease_stream.fileno(),
                            fcntl.LOCK_EX | fcntl.LOCK_NB,
                        )
                    except BlockingIOError:
                        continue
                    shutil.rmtree(candidate)
                    removed.append(candidate)
        return tuple(removed)


class LiveHSMRunDiagnostics:
    """Own one authoritative HSM archive and diagnostic store for a live run."""

    def __init__(
        self,
        *,
        run_id: str,
        participant_capabilities: Mapping[str, str],
        physical_truth_grants: Sequence[str] = (),
        semantic_profile: SemanticProfile,
        temporary_root: Path,
        retention_root: Path | None = None,
        adapter: Any | None = None,
    ) -> None:
        """Create an isolated run store without computing any diagnostic view."""

        self.run_id = str(run_id)
        capabilities = {
            str(identity): str(capability)
            for identity, capability in participant_capabilities.items()
        }
        invalid = set(capabilities.values()) - HSM_DEBUG_CAPABILITIES
        if invalid:
            raise ValueError(f"unsupported HSM Debug Capability: {sorted(invalid)}")
        self._capabilities = MappingProxyType(capabilities)
        grants = frozenset(str(identity) for identity in physical_truth_grants)
        unknown_grants = {
            identity
            for identity in grants
            if capabilities.get(identity) not in {"own_perspective", "switchable"}
        }
        if unknown_grants:
            raise ValueError(
                "Physical Truth grants require HSM Debug authorization for "
                f"{sorted(unknown_grants)}"
            )
        self._physical_truth_grants = grants
        self._semantic_profile = semantic_profile
        self._adapter = adapter or HanabiLiveHSMAdapter()
        self._store = _DiagnosticArtifactStore(
            run_id=self.run_id,
            temporary_root=temporary_root,
            retention_root=retention_root,
        )
        self._history: Any | None = None
        self._active_generation_id: int | None = None
        self._roster_player_to_seat: dict[str, int] = {}
        self._action_time_records: list[ActionTimeClassificationRecord] = []
        self._legal_by_boundary: dict[tuple[int, int], jnp.ndarray] = {}
        self._pending: dict[DiagnosticSnapshotKey, jnp.ndarray] = {}
        self._computing: set[DiagnosticSnapshotKey] = set()
        self._snapshots: dict[DiagnosticSnapshotKey, MaterializedHSMFullDiagnostic] = {}
        self._failures: dict[DiagnosticSnapshotKey, HSMEvaluationFailure] = {}
        self._snapshot_lock = threading.RLock()
        self._background_snapshot_worker_active = False
        self._background_snapshot_worker: threading.Thread | None = None
        self._generation_ids: set[int] = set()
        self._fatal_error: str | None = None
        self._append_artifact(
            "semantic_configuration.jsonl",
            {
                "semantic_profile_id": int(self._semantic_profile.profile_id),
                "mcvp_enabled": bool(self._semantic_profile.mcvp_enabled),
            },
        )

    @property
    def temporary_path(self) -> Path:
        """Return this run's isolated temporary diagnostic directory."""

        return self._store.temporary_path

    @property
    def action_time_records(self) -> tuple[ActionTimeClassificationRecord, ...]:
        """Return immutable action-time records in accepted-action order."""

        return tuple(self._action_time_records)

    @property
    def active_generation_id(self) -> int | None:
        """Return the server-correlated active Archive Generation ID."""

        with self._snapshot_lock:
            return self._active_generation_id

    def start_game(
        self,
        *,
        generation_id: int,
        source_id: str,
        deck_order: Sequence[Sequence[int]],
        roster_player_to_seat: Mapping[str, int],
        first_player: int = 0,
    ) -> None:
        """Start an independent Archive Generation for one live game."""

        seats = {
            str(identity): int(seat) for identity, seat in roster_player_to_seat.items()
        }
        with self._snapshot_lock:
            self._active_generation_id = generation_id
            self._history = None
            self._roster_player_to_seat = seats
            self._action_time_records.clear()
            self._legal_by_boundary.clear()
            self._pending.clear()
            self._computing.clear()
            self._snapshots.clear()
            self._failures.clear()
        if generation_id in self._generation_ids:
            self._disable_diagnostics(
                ValueError("Archive Generation ID must be unique within a live run")
            )
            return
        self._generation_ids.add(generation_id)
        if sorted(seats.values()) != list(range(len(seats))):
            self._disable_diagnostics(
                ValueError("Roster Player mapping must name every live seat once")
            )
            return
        if self._fatal_error is not None:
            return
        try:
            history = self._adapter.initialize_history(
                generation_id=generation_id,
                deck_order=deck_order,
                num_players=len(seats),
                source_id=source_id,
                first_player=first_player,
            )
        except Exception as exc:
            self._disable_diagnostics(exc)
            return
        with self._snapshot_lock:
            self._history = history
        try:
            self._append_artifact(
                "reconstruction_inputs.jsonl",
                {
                    "kind": "game_started",
                    "run_id": self.run_id,
                    "generation_id": generation_id,
                    "source_id": source_id,
                    "deck_order": deck_order,
                    "roster_player_to_seat": seats,
                    "semantic_profile_id": int(self._semantic_profile.profile_id),
                },
            )
            self._append_artifact(
                "association_provenance.jsonl",
                {
                    "run_id": self.run_id,
                    "generation_id": generation_id,
                    "authority": "hanabi_live",
                    "source_id": source_id,
                    "roster_player_to_seat": seats,
                },
            )
        except Exception as exc:
            self._disable_diagnostics(exc)

    def request_snapshot(
        self,
        *,
        identity: str,
        archive_generation_id: int | None = None,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        semantic_profile_id: int | None = None,
        authority_legal_projection: AuthorityLegalActionProjection | None = None,
    ) -> DiagnosticSnapshotResponse:
        """Verify a server-authorized identity and request one lazy snapshot."""

        if identity not in self._capabilities:
            raise DiagnosticNotFoundError("diagnostic endpoint is not available")
        with self._snapshot_lock:
            generation_id = self._active_generation_id
            if generation_id is None:
                raise DiagnosticUnavailableError("HSM diagnostics are unavailable")
            if archive_generation_id is None:
                archive_generation_id = generation_id
            if generation_id != archive_generation_id:
                raise StaleDiagnosticRequestError(
                    "HSM request names an inactive Archive Generation"
                )
            configured_profile_id = int(self._semantic_profile.profile_id)
            if semantic_profile_id is None:
                semantic_profile_id = configured_profile_id
            if semantic_profile_id != configured_profile_id:
                raise DiagnosticCorrelationError(
                    "HSM request semantic profile does not match the active run"
                )
            capability = self._capabilities[identity]
            if capability == "own_perspective":
                own_seat = self._roster_player_to_seat.get(identity)
                if own_seat is None or perspective_player != own_seat:
                    raise PermissionError(
                        "HSM Debug Participant is limited to own perspective"
                    )
            if self._fatal_error is not None:
                if authority_legal_projection is None:
                    raise DiagnosticCorrelationError(
                        "disabled diagnostics require the server-owned legal projection"
                    )
                key = DiagnosticSnapshotKey(
                    generation_id=generation_id,
                    target_boundary=target_boundary,
                    evidence_boundary=evidence_boundary,
                    perspective_player=perspective_player,
                    semantic_profile_id=configured_profile_id,
                    legal_action_projection=authority_legal_projection.legality,
                    legal_action_projection_digest=authority_legal_projection.digest,
                )
                return DiagnosticSnapshotResponse(
                    status="unavailable",
                    actor_player=None,
                    key=key,
                    legal_action_mask=key.legal_action_projection,
                )
            history = self._history
            if history is None:
                raise DiagnosticUnavailableError("HSM diagnostics are unavailable")
            num_players = int(history.archive.num_players)
            current_boundary = int(history.archive.transition_count)
            if perspective_player < 0 or perspective_player >= num_players:
                raise ValueError("HSM Debug Perspective must name a live player")
            if (
                target_boundary < 0
                or evidence_boundary < target_boundary
                or evidence_boundary > current_boundary
            ):
                raise ValueError("diagnostic temporal boundaries are invalid")

            actor = _decision_actor(history.archive, target_boundary)
            legal_projection = self._legal_by_boundary.get(
                (generation_id, target_boundary)
            )
            if legal_projection is None and actor is None:
                legal_projection = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            if legal_projection is None:
                raise ValueError(
                    "diagnostic snapshots require authority-published boundary "
                    "legal actions"
                )
            local_projection = AuthorityLegalActionProjection.from_mask(
                legal_projection
            )
            if authority_legal_projection is None:
                authority_legal_projection = local_projection
            if local_projection != authority_legal_projection:
                raise DiagnosticCorrelationError(
                    "HSM request legal projection does not match live authority"
                )
        key = DiagnosticSnapshotKey(
            generation_id=generation_id,
            target_boundary=target_boundary,
            evidence_boundary=evidence_boundary,
            perspective_player=perspective_player,
            semantic_profile_id=configured_profile_id,
            legal_action_projection=local_projection.legality,
            legal_action_projection_digest=local_projection.digest,
        )
        with self._snapshot_lock:
            if not self._generation_is_active(key.generation_id):
                raise StaleDiagnosticRequestError(
                    "HSM request names an inactive Archive Generation"
                )
            cached = self._snapshots.get(key)
            if cached is not None:
                return DiagnosticSnapshotResponse(
                    status="ready",
                    actor_player=actor,
                    key=key,
                    result=cached,
                    action_time_record=self._record_for(key),
                    legal_action_mask=key.legal_action_projection,
                )
            failure = self._failures.get(key)
            if failure is not None:
                return DiagnosticSnapshotResponse(
                    status="failed",
                    actor_player=actor,
                    key=key,
                    failure=failure,
                    legal_action_mask=key.legal_action_projection,
                )
            self._pending.setdefault(
                key,
                jnp.asarray(key.legal_action_projection, dtype=jnp.bool_),
            )
            return DiagnosticSnapshotResponse(
                status="pending",
                actor_player=actor,
                key=key,
                legal_action_mask=key.legal_action_projection,
            )

    def publish_current_legal_actions(
        self, legal_actions: Sequence[Mapping[str, Any] | str]
    ) -> None:
        """Record the authority-owned legal projection for the current boundary."""

        with self._snapshot_lock:
            if self._fatal_error is not None:
                return
            history = self._history
        if history is None:
            return
        generation_id = int(history.archive.generation_id)
        boundary = int(history.archive.transition_count)
        boundary_key = (generation_id, boundary)
        with self._snapshot_lock:
            if boundary_key in self._legal_by_boundary:
                return
        try:
            projection = self._adapter.project_legal_actions(history, legal_actions)
        except Exception as exc:
            with self._snapshot_lock:
                if not self._generation_is_active(generation_id):
                    return
            self._disable_diagnostics(exc)
            return
        with self._snapshot_lock:
            self._legal_by_boundary.setdefault(boundary_key, projection)

    def request_physical_truth(
        self,
        *,
        identity: str,
        archive_generation_id: int | None = None,
        target_boundary: int,
        perspective_player: int,
    ) -> PhysicalTruthSnapshot:
        """Return separately gated Physical Truth for one replay boundary."""

        if identity not in self._capabilities:
            raise DiagnosticNotFoundError("diagnostic endpoint is not available")
        with self._snapshot_lock:
            if self._fatal_error is not None:
                raise DiagnosticUnavailableError(
                    "Physical Truth is unavailable for this request"
                )
            history = self._history
            if history is None:
                raise DiagnosticUnavailableError(
                    "Physical Truth is unavailable for this request"
                )
            archive = history.archive
            generation_id = int(archive.generation_id)
            if archive_generation_id is None:
                archive_generation_id = generation_id
            if generation_id != archive_generation_id:
                raise StaleDiagnosticRequestError(
                    "Physical Truth request names an inactive Archive Generation"
                )
            if identity not in self._physical_truth_grants:
                raise PermissionError("Physical Truth requires an explicit grant")
            current_boundary = int(archive.transition_count)
            num_players = int(archive.num_players)
            if target_boundary < 0 or target_boundary > current_boundary:
                raise ValueError("Physical Truth boundary is invalid")
            if perspective_player < 0 or perspective_player >= num_players:
                raise ValueError("HSM Debug Perspective must name a live player")
            hand_size = int(archive.hand_size)
            hand_card_ids = np.asarray(archive.hand_card_ids[target_boundary])[
                :num_players, :hand_size
            ].copy()
            card_identity = np.asarray(archive.card_identity).copy()
        card_ids = tuple(
            tuple(int(card_id) for card_id in hand) for hand in hand_card_ids
        )
        hands = tuple(
            tuple(
                -1 if int(card_id) < 0 else int(card_identity[int(card_id)])
                for card_id in hand
            )
            for hand in hand_card_ids
        )
        return PhysicalTruthSnapshot(
            generation_id=generation_id,
            target_boundary=target_boundary,
            hand_card_ids=card_ids,
            hand_identities=hands,
        )

    def resolve_pending_snapshots(self) -> None:
        """Compute each requested exact coordinate once and publish atomically."""

        history, pending = self._claim_pending_snapshots()
        if history is None:
            return
        for key, legal_projection in pending:
            self._resolve_snapshot(history, key, legal_projection)

    def schedule_pending_snapshots(self) -> None:
        """Start exact snapshot work without blocking the orchestration poll."""

        with self._snapshot_lock:
            if self._fatal_error is not None or self._background_snapshot_worker_active:
                return
            self._background_snapshot_worker_active = True
            worker = threading.Thread(
                target=self._drain_pending_snapshots,
                name=f"hsm-snapshot-worker-{self.run_id}",
                daemon=True,
            )
            self._background_snapshot_worker = worker
            worker.start()

    def _claim_pending_snapshots(
        self,
    ) -> tuple[Any | None, list[tuple[DiagnosticSnapshotKey, jnp.ndarray]]]:
        with self._snapshot_lock:
            if self._fatal_error is not None or self._history is None:
                return None, []
            history = self._history
            pending = [
                (key, legal_projection)
                for key, legal_projection in self._pending.items()
                if key not in self._computing
            ]
            self._computing.update(key for key, _projection in pending)
        return history, pending

    def _resolve_snapshot(
        self,
        history: Any,
        key: DiagnosticSnapshotKey,
        legal_projection: jnp.ndarray,
    ) -> None:
        try:
            outcome = self._adapter.evaluate_full_diagnostic(
                history,
                target_boundary=key.target_boundary,
                evidence_boundary=key.evidence_boundary,
                perspective_player=key.perspective_player,
                legal_action_mask=legal_projection,
                semantic_profile=self._semantic_profile,
            )
            success_valid = bool(outcome.success_valid)
            failure_valid = bool(outcome.failure_valid)
            if success_valid == failure_valid:
                raise DiagnosticCorrelationError(
                    "HSM outcome must contain exactly one success or failure"
                )
            if failure_valid:
                _validate_failure_coordinate(outcome.failure, key)
                with self._snapshot_lock:
                    if not self._generation_is_active(key.generation_id):
                        self._computing.discard(key)
                        return
                    self._failures[key] = outcome.failure
                    self._pending.pop(key, None)
                    self._computing.discard(key)
                    self._append_artifact(
                        "diagnostic_failures.jsonl",
                        {"key": key, "failure": outcome.failure},
                    )
                return
            numeric_payload = outcome.success
            _validate_success_coordinate(numeric_payload, key)
            result = materialize_full_diagnostic(numeric_payload)
        except Exception as exc:
            # A replacement game may become active while the old generation is
            # still compiling. Its completion, including an old-generation
            # exception, has no authority over the replacement generation.
            with self._snapshot_lock:
                if not self._generation_is_active(key.generation_id):
                    self._computing.discard(key)
                    return
            self._disable_diagnostics(exc)
            return
        try:
            with self._snapshot_lock:
                if not self._generation_is_active(key.generation_id):
                    self._computing.discard(key)
                    return
                self._snapshots[key] = result
                self._pending.pop(key, None)
                self._computing.discard(key)
                self._append_artifact(
                    "diagnostic_snapshots.jsonl", {"key": key, "result": result}
                )
        except Exception as exc:
            self._disable_diagnostics(exc)

    def _drain_pending_snapshots(self) -> None:
        """Evaluate queued coordinates serially to avoid cold-JIT contention."""

        try:
            while True:
                with self._snapshot_lock:
                    if self._fatal_error is not None:
                        return
                    next_pending = next(
                        (
                            (key, legal_projection)
                            for key, legal_projection in self._pending.items()
                            if key not in self._computing
                        ),
                        None,
                    )
                    if next_pending is None:
                        return
                    key, legal_projection = next_pending
                    history = self._history
                    if history is None:
                        return
                    self._computing.add(key)
                self._resolve_snapshot(history, key, legal_projection)
        except Exception as exc:
            self._disable_diagnostics(exc)
        finally:
            with self._snapshot_lock:
                self._background_snapshot_worker_active = False

    def accept_action(
        self,
        *,
        event: Mapping[str, Any],
        legal_actions: Sequence[Mapping[str, Any] | str],
    ) -> ActionTimeClassificationRecord | None:
        """Classify, detach, and then record one authority-accepted action."""

        with self._snapshot_lock:
            if self._fatal_error is not None or self._history is None:
                return None
            history = self._history
        try:
            if event.get("type") != "action_applied":
                raise ValueError(
                    "accepted diagnostic actions require action_applied events"
                )
            boundary = int(history.archive.transition_count)
            if event.get("turn_index") != boundary:
                raise ValueError("accepted action boundary mismatches the HSM archive")
            actor = int(history.archive.current_player[boundary])
            action = event.get("action")
            if not isinstance(action, Mapping):
                raise ValueError("accepted action event is incomplete")
            legal_projection = self._adapter.project_legal_actions(
                history, legal_actions
            )
            selected_projection = self._adapter.project_legal_actions(history, [action])
            selected_ids = np.flatnonzero(np.asarray(selected_projection))
            if selected_ids.size != 1 or not bool(legal_projection[selected_ids[0]]):
                raise ValueError("accepted action is absent from the legal projection")
            outcome = self._adapter.evaluate_selected_action(
                history,
                target_boundary=boundary,
                evidence_boundary=boundary,
                perspective_player=actor,
                legal_action_mask=legal_projection,
                selected_action_id=int(selected_ids[0]),
                semantic_profile=self._semantic_profile,
            )
            expected_coordinate = (
                int(history.archive.generation_id),
                boundary,
                boundary,
                actor,
                int(self._semantic_profile.profile_id),
            )
            success_valid = bool(outcome.success_valid)
            failure_valid = bool(outcome.failure_valid)
            if success_valid == failure_valid:
                raise DiagnosticCorrelationError(
                    "selected-action outcome must contain exactly one result"
                )
            if failure_valid:
                if _coordinate_values(outcome.failure) != expected_coordinate:
                    raise DiagnosticCorrelationError(
                        "action-time HSM failure coordinate does not match live authority"
                    )
                self._append_artifact(
                    "action_time_failures.jsonl",
                    {
                        "selected_action_id": int(selected_ids[0]),
                        "failure": outcome.failure,
                    },
                )
                record = None
            else:
                projection = outcome.success
                if _coordinate_values(projection) != expected_coordinate or int(
                    projection.selected_action_id
                ) != int(selected_ids[0]):
                    raise DiagnosticCorrelationError(
                        "Action-Time Classification Record coordinate is not immutable"
                    )
                record = _action_time_record_from_projection(projection)
                self._action_time_records.append(record)
                self._append_artifact("action_time_records.jsonl", record)
            self._append_artifact("reconstruction_inputs.jsonl", event)
            next_history = self._adapter.consume_public_event(history, event)
            generation_id = int(history.archive.generation_id)
            boundary_key = (generation_id, boundary)
            with self._snapshot_lock:
                existing = self._legal_by_boundary.get(boundary_key)
                if existing is not None and not np.array_equal(
                    np.asarray(existing),
                    np.asarray(legal_projection),
                ):
                    raise RuntimeError(
                        "accepted action legal projection differs from live authority"
                    )
                if not self._generation_is_active(generation_id):
                    return None
                self._legal_by_boundary[boundary_key] = legal_projection
                self._history = next_history
            return record
        except Exception as exc:
            self._disable_diagnostics(exc)
            return None

    def close(self) -> None:
        """Delete this run's temporary store; retained artifacts stay separate."""

        with self._snapshot_lock:
            worker = self._background_snapshot_worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
            if worker.is_alive():
                self._disable_diagnostics(
                    TimeoutError("HSM snapshot worker did not stop before shutdown")
                )
                return
        try:
            self._store.close()
        except Exception as exc:
            self._disable_diagnostics(exc)

    def disable_after_internal_defect(self, error: Exception) -> None:
        """Disable optional diagnostics while leaving live authority untouched."""

        self._disable_diagnostics(error)

    @classmethod
    def scavenge_abandoned(
        cls,
        temporary_root: Path,
        *,
        older_than_seconds: float,
        now: float | None = None,
    ) -> tuple[Path, ...]:
        """Remove only aged, run-isolated temporary diagnostic stores."""

        return _DiagnosticArtifactStore.scavenge_abandoned(
            temporary_root,
            older_than_seconds=older_than_seconds,
            now=now,
        )

    def _disable_diagnostics(self, error: Exception) -> None:
        """Disable this optional subsystem without affecting game authority."""

        public_message = "HSM diagnostics stopped after an internal evaluation defect"
        with self._snapshot_lock:
            if self._fatal_error is not None:
                return
            self._fatal_error = public_message
            self._pending.clear()
            self._computing.clear()
            self._snapshots.clear()
        try:
            self._append_artifact(
                "fatal.jsonl",
                {
                    "kind": "fatal_hsm_defect",
                    "message": public_message,
                    "exception_type": type(error).__name__,
                },
            )
        except Exception:
            # Artifact retention is part of the optional diagnostics subsystem.
            # Its own failure must not escape into live game authority.
            pass

    def _record_for(
        self, key: DiagnosticSnapshotKey
    ) -> ActionTimeClassificationRecord | None:
        for record in self._action_time_records:
            if (
                int(record.generation_id) == key.generation_id
                and int(record.target_boundary) == key.target_boundary
                and int(record.evidence_boundary) == key.target_boundary
                and int(record.perspective_player) == key.perspective_player
                and int(record.semantic_profile_id) == key.semantic_profile_id
            ):
                return record
        return None

    def _append_artifact(self, filename: str, value: Any) -> None:
        self._store.append(filename, value)

    def _generation_is_active(self, generation_id: int) -> bool:
        return self._active_generation_id == generation_id


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _legal_projection_digest(legality: Sequence[bool]) -> str:
    """Hash the shared versioned Canonical Action legality encoding."""

    encoded = [f"{LEGAL_ACTION_PROJECTION_ENCODING}\n"]
    encoded.extend(
        f"{action_id}={'1' if legal else '0'}\n"
        for action_id, legal in enumerate(legality)
    )
    return f"sha256:{hashlib.sha256(''.join(encoded).encode('utf-8')).hexdigest()}"


def _coordinate_values(value: Any) -> tuple[int, int, int, int, int]:
    """Return the public HSM coordinate shared by success and failure values."""

    return (
        int(value.generation_id),
        int(value.target_boundary),
        int(value.evidence_boundary),
        int(value.perspective_player),
        int(value.semantic_profile_id),
    )


def _key_coordinate(key: DiagnosticSnapshotKey) -> tuple[int, int, int, int, int]:
    return (
        key.generation_id,
        key.target_boundary,
        key.evidence_boundary,
        key.perspective_player,
        key.semantic_profile_id,
    )


def _validate_success_coordinate(
    payload: HSMFullDiagnosticPayload,
    key: DiagnosticSnapshotKey,
) -> None:
    """Reject a successful payload that cannot belong to the requested key."""

    if _coordinate_values(payload.result) != _key_coordinate(key):
        raise DiagnosticCorrelationError(
            "HSM success response coordinate does not match its request"
        )


def _validate_failure_coordinate(
    failure: HSMEvaluationFailure,
    key: DiagnosticSnapshotKey,
) -> None:
    """Reject a typed failure that cannot belong to the requested key."""

    if _coordinate_values(failure) != _key_coordinate(key):
        raise DiagnosticCorrelationError(
            "HSM failure response coordinate does not match its request"
        )
    legality = tuple(
        bool(value)
        for value in np.asarray(failure.legal_action_mask, dtype=bool).tolist()
    )
    if legality != key.legal_action_projection:
        raise DiagnosticCorrelationError(
            "HSM failure legal projection does not match its request"
        )


def _action_time_record_from_projection(
    projection: HSMSelectedActionProjection,
) -> ActionTimeClassificationRecord:
    """Detach the canonical selected-action projection before transition."""

    return ActionTimeClassificationRecord(
        generation_id=projection.generation_id,
        target_boundary=projection.target_boundary,
        evidence_boundary=projection.evidence_boundary,
        perspective_player=projection.perspective_player,
        semantic_profile_id=projection.semantic_profile_id,
        selected_action_id=projection.selected_action_id,
        final_follow=projection.final_follow,
        final_violation=projection.final_violation,
        rule_follow_mask=projection.rule_follow_mask,
        rule_violation_mask=projection.rule_violation_mask,
    )


def _decision_actor(archive: Any, boundary: int) -> int | None:
    """Return the boundary actor only when a live decision actually exists."""

    if bool(archive.terminal[boundary]):
        return None
    return int(archive.current_player[boundary])
