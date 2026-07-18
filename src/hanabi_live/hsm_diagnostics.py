"""Run-scoped temporal HSM diagnostic authority for Hanabi.live."""

from __future__ import annotations

import dataclasses
import json
import re
import secrets
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from obl.obl_train.hsm import api
from obl.obl_train.hsm.config import SemanticProfile
from obl.obl_train.hsm.contract import ActionTimeClassificationRecord, HSMResult
from obl.obl_train.hsm.workflow_adapters import HanabiLiveHSMAdapter

HSM_DEBUG_CAPABILITIES = frozenset({"none", "own_perspective", "switchable"})
_STORE_PREFIX = "hsm-diagnostics-"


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


class LiveHSMFatalError(RuntimeError):
    """Raised after a fatal HSM defect makes the live session unavailable."""


class DiagnosticNotFoundError(LookupError):
    """Represent an absent endpoint without disclosing diagnostic enablement."""


@dataclass(frozen=True)
class DiagnosticSnapshotKey:
    """Exact cache coordinate for one observer-relative diagnostic result."""

    generation_id: int
    target_boundary: int
    evidence_boundary: int
    perspective_player: int
    semantic_profile_id: int
    legal_action_projection: tuple[bool, ...]


@dataclass(frozen=True)
class DiagnosticSnapshotResponse:
    """Visible loading or completed state for one exact snapshot request."""

    status: str
    result: HSMResult | None = None
    action_time_record: ActionTimeClassificationRecord | None = None


class LiveHSMRunDiagnostics:
    """Own one authoritative HSM archive and diagnostic store for a live run."""

    def __init__(
        self,
        *,
        run_id: str,
        participant_capabilities: Mapping[str, str],
        semantic_profile: SemanticProfile,
        temporary_root: Path,
        retention_root: Path | None = None,
        adapter: Any | None = None,
    ) -> None:
        """Create an isolated run store without computing any diagnostic view."""

        self.run_id = str(run_id)
        self._capabilities = dict(participant_capabilities)
        invalid = set(self._capabilities.values()) - HSM_DEBUG_CAPABILITIES
        if invalid:
            raise ValueError(f"unsupported HSM Debug Capability: {sorted(invalid)}")
        self._semantic_profile = semantic_profile
        self._adapter = adapter or HanabiLiveHSMAdapter()
        safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", self.run_id)
        self._temporary_path = temporary_root / (
            f"{_STORE_PREFIX}{safe_run_id}-{secrets.token_hex(8)}"
        )
        self._url_run_id = safe_run_id
        self._temporary_path.mkdir(parents=True, exist_ok=False)
        self._retention_path = (
            None if retention_root is None else retention_root / safe_run_id
        )
        if self._retention_path is not None:
            self._retention_path.mkdir(parents=True, exist_ok=True)
        self._history: Any | None = None
        self._roster_player_to_seat: dict[str, int] = {}
        self._action_time_records: list[ActionTimeClassificationRecord] = []
        self._legal_by_boundary: dict[tuple[int, int], jnp.ndarray] = {}
        self._bearer_identity: dict[str, str] = {}
        self._links_by_identity: dict[str, str] = {}
        self._pending: dict[DiagnosticSnapshotKey, jnp.ndarray] = {}
        self._computing: set[DiagnosticSnapshotKey] = set()
        self._snapshots: dict[DiagnosticSnapshotKey, HSMResult] = {}
        self._snapshot_lock = threading.RLock()
        self._generation_ids: set[int] = set()
        self._current_result: HSMResult | None = None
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

        return self._temporary_path

    @property
    def action_time_records(self) -> tuple[ActionTimeClassificationRecord, ...]:
        """Return immutable action-time records in accepted-action order."""

        return tuple(self._action_time_records)

    @property
    def diagnostic_available(self) -> bool:
        """Whether a non-fatal current action-boundary result is available."""

        return self._fatal_error is None and self._current_result is not None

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

        self._ensure_available()
        if generation_id in self._generation_ids:
            raise ValueError("Archive Generation ID must be unique within a live run")
        seats = {
            str(identity): int(seat)
            for identity, seat in roster_player_to_seat.items()
        }
        if sorted(seats.values()) != list(range(len(seats))):
            raise ValueError("Roster Player mapping must name every live seat once")
        try:
            self._history = self._adapter.initialize_history(
                generation_id=generation_id,
                deck_order=deck_order,
                num_players=len(seats),
                source_id=source_id,
                first_player=first_player,
            )
        except Exception as exc:
            self._fail_fatal(exc)
        self._roster_player_to_seat = seats
        self._generation_ids.add(generation_id)
        with self._snapshot_lock:
            self._pending.clear()
            self._computing.clear()
        self._current_result = None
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

    def mint_bearer_links(self, base_url: str) -> dict[str, str]:
        """Mint one opaque run-scoped read-only link per authorized identity."""

        self._ensure_available()
        root = base_url.rstrip("/")
        for identity, capability in self._capabilities.items():
            if capability == "none" or identity in self._links_by_identity:
                continue
            token = secrets.token_urlsafe(32)
            self._bearer_identity[token] = identity
            self._links_by_identity[identity] = (
                f"{root}/hsm-debug/{self._url_run_id}/{token}"
            )
        return dict(self._links_by_identity)

    def request_snapshot(
        self,
        *,
        bearer_token: str,
        target_boundary: int,
        evidence_boundary: int,
        perspective_player: int,
        legal_actions: Sequence[Mapping[str, Any] | str] | None = None,
    ) -> DiagnosticSnapshotResponse:
        """Authorize and request one lazy historical or hindsight snapshot."""

        history = self._active_history()
        identity = self._bearer_identity.get(bearer_token)
        if identity is None:
            raise DiagnosticNotFoundError("diagnostic endpoint is not available")
        capability = self._capabilities[identity]
        if capability == "own_perspective":
            own_seat = self._roster_player_to_seat.get(identity)
            if own_seat is None or perspective_player != own_seat:
                raise PermissionError(
                    "HSM Debug Participant is limited to own perspective"
                )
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

        generation_id = int(history.archive.generation_id)
        actor = int(history.archive.current_player[target_boundary])
        if perspective_player == actor:
            legal_projection = self._legal_by_boundary.get(
                (generation_id, target_boundary)
            )
            if legal_projection is None:
                if legal_actions is None or target_boundary != current_boundary:
                    raise ValueError(
                        "actor diagnostic snapshots require the boundary legal actions"
                    )
                legal_projection = self._adapter.project_legal_actions(
                    history, legal_actions
                )
        else:
            legal_projection = jnp.zeros((49,), dtype=jnp.bool_)
        key = DiagnosticSnapshotKey(
            generation_id=generation_id,
            target_boundary=target_boundary,
            evidence_boundary=evidence_boundary,
            perspective_player=perspective_player,
            semantic_profile_id=int(self._semantic_profile.profile_id),
            legal_action_projection=tuple(
                bool(value) for value in np.asarray(legal_projection).tolist()
            ),
        )
        with self._snapshot_lock:
            cached = self._snapshots.get(key)
            if cached is not None:
                return DiagnosticSnapshotResponse(
                    status="ready",
                    result=cached,
                    action_time_record=self._record_for(key),
                )
            self._pending.setdefault(key, legal_projection)
            return DiagnosticSnapshotResponse(status="pending")

    def resolve_pending_snapshots(self) -> None:
        """Compute each requested exact coordinate once and publish atomically."""

        with self._snapshot_lock:
            history = self._active_history()
            pending = [
                (key, legal_projection)
                for key, legal_projection in self._pending.items()
                if key not in self._computing
            ]
            self._computing.update(key for key, _projection in pending)
        for key, legal_projection in pending:
            try:
                result = self._adapter.evaluate(
                    history,
                    target_boundary=key.target_boundary,
                    evidence_boundary=key.evidence_boundary,
                    perspective_player=key.perspective_player,
                    legal_action_mask=legal_projection,
                    semantic_profile=self._semantic_profile,
                )
                actor = int(history.archive.current_player[key.target_boundary])
                if key.perspective_player != actor:
                    result = result.replace(
                        action_classification=_empty_action_classification(
                            result.action_classification
                        )
                    )
            except Exception as exc:
                self._fail_fatal(exc)
            with self._snapshot_lock:
                self._snapshots[key] = result
                self._pending.pop(key, None)
                self._computing.discard(key)
                self._append_artifact(
                    "diagnostic_snapshots.jsonl", {"key": key, "result": result}
                )

    def accept_action(
        self,
        *,
        event: Mapping[str, Any],
        legal_actions: Sequence[Mapping[str, Any] | str],
    ) -> ActionTimeClassificationRecord:
        """Classify, detach, and then record one authority-accepted action."""

        history = self._active_history()
        if event.get("type") != "action_applied":
            raise ValueError("accepted diagnostic actions require action_applied events")
        boundary = int(history.archive.transition_count)
        if event.get("turn_index") != boundary:
            raise ValueError("accepted action boundary mismatches the HSM archive")
        actor = int(history.archive.current_player[boundary])
        action = event.get("action")
        if not isinstance(action, Mapping):
            raise ValueError("accepted action event is incomplete")
        try:
            legal_projection = self._adapter.project_legal_actions(
                history, legal_actions
            )
            result = self._adapter.evaluate(
                history,
                target_boundary=boundary,
                evidence_boundary=boundary,
                perspective_player=actor,
                legal_action_mask=legal_projection,
                semantic_profile=self._semantic_profile,
            )
            selected_projection = self._adapter.project_legal_actions(
                history, [action]
            )
            selected_ids = np.flatnonzero(np.asarray(selected_projection))
            if selected_ids.size != 1 or not bool(legal_projection[selected_ids[0]]):
                raise ValueError("accepted action is absent from the legal projection")
            record = api.capture_action_time_classification(
                result,
                selected_action_id=jnp.asarray(selected_ids[0], dtype=jnp.int8),
            )
            self._action_time_records.append(record)
            self._append_artifact("action_time_records.jsonl", record)
            self._append_artifact("reconstruction_inputs.jsonl", event)
            next_history = self._adapter.consume_public_event(history, event)
        except Exception as exc:
            self._fail_fatal(exc)
        self._current_result = result
        generation_id = int(history.archive.generation_id)
        self._legal_by_boundary[(generation_id, boundary)] = legal_projection
        self._history = next_history
        return record

    def close(self) -> None:
        """Delete this run's temporary store; retained artifacts stay separate."""

        if self._temporary_path.exists():
            shutil.rmtree(self._temporary_path)

    @classmethod
    def scavenge_abandoned(
        cls,
        temporary_root: Path,
        *,
        older_than_seconds: float,
        now: float | None = None,
    ) -> tuple[Path, ...]:
        """Remove only aged, run-isolated temporary diagnostic stores."""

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
                shutil.rmtree(candidate)
                removed.append(candidate)
        return tuple(removed)

    def _active_history(self) -> Any:
        self._ensure_available()
        if self._history is None:
            raise ValueError("no live HSM Archive Generation is active")
        return self._history

    def _ensure_available(self) -> None:
        if self._fatal_error is not None:
            raise LiveHSMFatalError(self._fatal_error)

    def _fail_fatal(self, error: Exception) -> None:
        self._current_result = None
        with self._snapshot_lock:
            self._pending.clear()
            self._computing.clear()
            self._snapshots.clear()
        self._fatal_error = str(error)
        self._append_artifact(
            "fatal.jsonl", {"kind": "fatal_hsm_defect", "message": str(error)}
        )
        raise LiveHSMFatalError(str(error)) from error

    def _record_for(
        self, key: DiagnosticSnapshotKey
    ) -> ActionTimeClassificationRecord | None:
        for record in self._action_time_records:
            if (
                int(record.generation_id) == key.generation_id
                and int(record.target_boundary) == key.target_boundary
            ):
                return record
        return None

    def _append_artifact(self, filename: str, value: Any) -> None:
        encoded = json.dumps(_jsonable(value), sort_keys=True) + "\n"
        for root in (self._temporary_path, self._retention_path):
            if root is None:
                continue
            with (root / filename).open("a", encoding="utf-8") as stream:
                stream.write(encoded)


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


def _empty_action_classification(classification: Any) -> Any:
    """Remove fabricated action meaning from an observer-only result."""

    return classification.replace(
        available=jnp.asarray(False, dtype=jnp.bool_),
        final_follow_mask=jnp.zeros_like(classification.final_follow_mask),
        final_violation_mask=jnp.zeros_like(classification.final_violation_mask),
        rule_follow_mask=jnp.zeros_like(classification.rule_follow_mask),
        rule_violation_mask=jnp.zeros_like(classification.rule_violation_mask),
        focused_meaning_mask=jnp.zeros_like(classification.focused_meaning_mask),
        semantic_evidence_mask=jnp.zeros_like(
            classification.semantic_evidence_mask
        ),
    )
