"""Validated host materialization for canonical numeric HSM diagnostics.

The JAX compiler and exact solver are the sole semantic authority.  This module
does not compile, solve, rank, relax, or repair semantics.  It validates the
complete numeric result at the device-to-host boundary and converts it into a
deterministic, privacy-safe transport object.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from typing import Any, Tuple

import numpy as np

from .contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_CONNECTIONS,
    MAX_DIAGNOSES,
    MAX_DIAGNOSIS_GUARD_CLAUSES,
    MAX_DIAGNOSTIC_OUTPUTS,
    MAX_HAND_SIZE,
    MAX_OBLIGATIONS,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_EVIDENCE_FLAGS,
    NUM_FOCUSED_MEANINGS,
    NUM_IDENTITIES,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMFullDiagnosticOutcome,
    HSMFullDiagnosticPayload,
    ObligationKind,
)
from .identity import (
    CANONICAL_SEMANTIC_PROGRAM_ID,
    canonical_semantic_program_digest,
)

_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_TOPOLOGY_BY_ACTION_COUNT = {21: 2, 31: 3, 39: 4, 49: 5}


class HSMHostContractViolation(ValueError):
    """Typed structural failure raised before any diagnostic is published."""

    category = HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE
    phase = HSMEvaluationPhase.STRUCTURAL_VALIDATION

    def __init__(self, defect: str):
        """Initialize one privacy-safe host-contract failure."""

        super().__init__(defect)
        self.defect = defect


class HSMNumericEvaluationFailure(RuntimeError):
    """Typed numeric HSM failure selected by a full-diagnostic outcome."""

    def __init__(self, failure: Any):
        """Retain the complete numeric failure without publishing padding."""

        self.failure = failure
        category = _enum_label(
            HSMEvaluationFailureCategory,
            int(np.asarray(failure.category)),
        )
        phase = _enum_label(HSMEvaluationPhase, int(np.asarray(failure.phase)))
        super().__init__(f"HSM evaluation failed: category={category} phase={phase}")


@dataclass(frozen=True, order=True)
class CardBeliefReason:
    """One named reason and its exact Physical Card Identity mask."""

    reason: str
    identity_mask: int


@dataclass(frozen=True, order=True)
class CardBelief:
    """Lossless observer-relative belief state for one Stable Card."""

    stable_card_id: int
    candidate_identity_mask: int
    reason_identity_masks: Tuple[CardBeliefReason, ...]


@dataclass(frozen=True, order=True)
class CardIdentityRequirement:
    """One ordered Stable Card requirement and supported identity mask."""

    stable_card_id: int
    identity_mask: int


@dataclass(frozen=True, order=True)
class MaterializedPlayConnection:
    """One complete Play Connection from the numeric diagnostic."""

    source_transition: int
    available_from_boundary: int
    provenance_id: int
    focus_card_id: int
    focus_identity_mask: int
    prerequisites: Tuple[CardIdentityRequirement, ...]


@dataclass(frozen=True, order=True)
class MaterializedConnectionObligation:
    """One complete Prompt or Finesse obligation."""

    kind: str
    owner_player: int
    source_transition: int
    available_from_boundary: int
    provenance_id: int
    focus_card_id: int
    focus_identity_mask: int
    candidates: Tuple[CardIdentityRequirement, ...]
    current_candidate_index: int


@dataclass(frozen=True, order=True)
class MaterializedConventionApplication:
    """One named source-backed Convention Application value."""

    source_transition: int
    historical_actor: int
    outer_observer: int
    rule: str
    meaning: str
    subject_kind: str
    subject_id: int
    provenance_id: int
    applicable: bool


@dataclass(frozen=True, order=True)
class MaterializedClassification:
    """One active final or rule-level action classification."""

    action_id: int
    classifier: str
    follow: bool
    violation: bool


@dataclass(frozen=True, order=True)
class MaterializedMistakenAction:
    """One shared historical action proven violating in every diagnosis."""

    transition_index: int
    historical_actor: int
    action_id: int
    violating_classifiers: Tuple[str, ...]


@dataclass(frozen=True, order=True)
class MaterializedSemanticValue:
    """One named focused meaning or semantic-evidence value."""

    action_id: int
    category: str
    name: str
    active: bool


@dataclass(frozen=True)
class MaterializedPhysicalGuard:
    """Privacy-safe exact symbolic clauses supporting one diagnosis.

    ``clause_ids`` are SHA-256 commitments over the exact symbolic residual
    domains and Convention Application assignment.  The browser never receives
    raw identity masks or concrete hidden card identities.
    """

    clause_ids: Tuple[str, ...]
    evidence_boundary: int
    semantic_profile_id: int


@dataclass(frozen=True)
class MaterializedHSMDiagnosis:
    """One complete, typed, correlated host diagnosis."""

    label: str
    physical_guard: MaterializedPhysicalGuard
    applications: Tuple[MaterializedConventionApplication, ...]
    card_beliefs: Tuple[CardBelief, ...]
    play_connections: Tuple[MaterializedPlayConnection, ...]
    connection_obligations: Tuple[MaterializedConnectionObligation, ...]
    classifications: Tuple[MaterializedClassification, ...]
    semantic_values: Tuple[MaterializedSemanticValue, ...]


@dataclass(frozen=True)
class MaterializedHSMConsensus:
    """Complete typed projection shared across all diagnoses."""

    applications: Tuple[MaterializedConventionApplication, ...]
    card_beliefs: Tuple[CardBelief, ...]
    play_connections: Tuple[MaterializedPlayConnection, ...]
    connection_obligations: Tuple[MaterializedConnectionObligation, ...]
    classifications: Tuple[MaterializedClassification, ...]
    semantic_values: Tuple[MaterializedSemanticValue, ...]


@dataclass(frozen=True)
class MaterializedHSMFullDiagnostic:
    """Deterministic host-domain view of a successful full diagnostic."""

    generation_id: int
    target_boundary: int
    evidence_boundary: int
    perspective_player: int
    semantic_program_id: str
    semantic_profile_id: int
    mistaken_actions: Tuple[MaterializedMistakenAction, ...]
    aggregate_action_classifications: Tuple[MaterializedClassification, ...]
    diagnoses: Tuple[MaterializedHSMDiagnosis, ...]
    consensus: MaterializedHSMConsensus

    def to_payload(self) -> dict[str, object]:
        """Return the deterministic transport primitive for this DTO."""

        return _dto_primitive(self)

    def to_json_bytes(self) -> bytes:
        """Return canonical JSON bytes for transport and regression checks."""

        return json.dumps(
            self.to_payload(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()


@dataclass(frozen=True)
class _MaterializedDiagnosisDraft:
    """Complete semantic fields and exact host-only clause identities."""

    applications: Tuple[MaterializedConventionApplication, ...]
    card_beliefs: Tuple[CardBelief, ...]
    play_connections: Tuple[MaterializedPlayConnection, ...]
    connection_obligations: Tuple[MaterializedConnectionObligation, ...]
    classifications: Tuple[MaterializedClassification, ...]
    semantic_values: Tuple[MaterializedSemanticValue, ...]
    clause_ids: Tuple[str, ...]
    evidence_boundary: int
    semantic_profile_id: int


def _fail(message: str) -> None:
    """Raise one typed host-contract violation."""

    raise HSMHostContractViolation(message)


def _require(condition: bool, message: str) -> None:
    """Require one host-side structural invariant."""

    if not condition:
        _fail(message)


def _array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: str,
) -> np.ndarray:
    """Return one exactly shaped and typed host array."""

    array = np.asarray(value)
    _require(array.shape == shape, f"{name} has shape {array.shape}, expected {shape}")
    _require(
        str(array.dtype) == dtype, f"{name} has dtype {array.dtype}, expected {dtype}"
    )
    return array


def _scalar(value: Any, *, name: str, dtype: str) -> int:
    """Return one exactly typed scalar integer."""

    return int(_array(value, name=name, shape=(), dtype=dtype))


def _enum_label(enum_type: type, value: int) -> str:
    """Return a canonical lower-case label for a validated numeric enum."""

    try:
        return enum_type(value).name.lower().replace("_", "-")
    except ValueError as error:
        raise HSMHostContractViolation(
            f"unknown {enum_type.__name__} value in full diagnostic: {value}"
        ) from error


def _numeric_row(table: Any, index: int) -> Any:
    """Select one leading-axis row from a numeric flax dataclass."""

    return type(table)(
        **{field.name: getattr(table, field.name)[index] for field in fields(table)}
    )


def _dto_primitive(value: Any) -> Any:
    """Convert one typed DTO into exact JSON-compatible primitives."""

    if hasattr(value, "__dataclass_fields__"):
        return {
            field.name: _dto_primitive(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, tuple):
        return [_dto_primitive(item) for item in value]
    return value


def _identity_mask(mask: int, *, name: str, allow_zero: bool = False) -> None:
    """Validate one bounded 25-identity bit mask."""

    _require(mask >= 0 and mask & ~_IDENTITY_MASK == 0, f"{name} is out of range")
    if not allow_zero:
        _require(mask != 0, f"{name} cannot be empty")


def _validate_card_notes(
    card_notes: Any,
    *,
    prefix: tuple[int, ...],
    name: str,
) -> None:
    """Validate exact card-note shapes, ranges, masks, and padding."""

    shape = prefix + (MAX_HAND_SIZE,)
    valid = _array(card_notes.valid, name=f"{name}.valid", shape=shape, dtype="bool")
    stable = _array(
        card_notes.stable_card_id,
        name=f"{name}.stable_card_id",
        shape=shape,
        dtype="int8",
    )
    mask_fields = (
        "candidate_identity_mask",
        "play_identity_mask",
        "ready_play_identity_mask",
        "waiting_play_identity_mask",
        "five_save_identity_mask",
        "two_save_identity_mask",
        "critical_save_identity_mask",
        "prompt_identity_mask",
        "finesse_identity_mask",
        "good_touch_identity_mask",
        "trash_identity_mask",
    )
    masks = {
        field: _array(
            getattr(card_notes, field),
            name=f"{name}.{field}",
            shape=shape,
            dtype="uint32",
        )
        for field in mask_fields
    }
    rows = int(np.prod(prefix, dtype=int)) if prefix else 1
    flat_valid = valid.reshape(rows, MAX_HAND_SIZE)
    flat_stable = stable.reshape(rows, MAX_HAND_SIZE)
    flat_masks = {
        field: values.reshape(rows, MAX_HAND_SIZE) for field, values in masks.items()
    }
    for row in range(rows):
        ids: list[int] = []
        for slot in range(MAX_HAND_SIZE):
            if not bool(flat_valid[row, slot]):
                _require(
                    int(flat_stable[row, slot]) == -1,
                    f"{name} padded card ID is not -1",
                )
                _require(
                    all(int(values[row, slot]) == 0 for values in flat_masks.values()),
                    f"{name} padded card masks are not zero",
                )
                continue
            card_id = int(flat_stable[row, slot])
            _require(0 <= card_id < MAX_CARDS, f"{name} card ID is out of range")
            ids.append(card_id)
            candidate = int(flat_masks["candidate_identity_mask"][row, slot])
            _identity_mask(candidate, name=f"{name} candidate mask")
            for field, values in flat_masks.items():
                mask = int(values[row, slot])
                _identity_mask(
                    mask,
                    name=f"{name} {field}",
                    allow_zero=field != "candidate_identity_mask",
                )
                _require(
                    mask & ~candidate == 0,
                    f"{name} {field} is not a subset of the candidate mask",
                )
        _require(len(ids) == len(set(ids)), f"{name} repeats a Stable Card ID")


def _validate_play_connections(
    table: Any,
    *,
    prefix: tuple[int, ...],
    name: str,
    evidence_boundary: int,
) -> None:
    """Validate complete Play Connection rows and canonical padding."""

    row_shape = prefix + (MAX_CONNECTIONS,)
    matrix_shape = row_shape + (MAX_CARDS,)
    valid = _array(table.valid, name=f"{name}.valid", shape=row_shape, dtype="bool")
    source = _array(
        table.source_transition_index,
        name=f"{name}.source_transition_index",
        shape=row_shape,
        dtype="int16",
    )
    available = _array(
        table.available_from_boundary,
        name=f"{name}.available_from_boundary",
        shape=row_shape,
        dtype="int16",
    )
    provenance = _array(
        table.provenance_id,
        name=f"{name}.provenance_id",
        shape=row_shape,
        dtype="int16",
    )
    focus = _array(
        table.focus_card_id,
        name=f"{name}.focus_card_id",
        shape=row_shape,
        dtype="int8",
    )
    focus_mask = _array(
        table.focus_identity_mask,
        name=f"{name}.focus_identity_mask",
        shape=row_shape,
        dtype="uint32",
    )
    count = _array(
        table.prerequisite_count,
        name=f"{name}.prerequisite_count",
        shape=row_shape,
        dtype="int8",
    )
    card_ids = _array(
        table.prerequisite_card_ids,
        name=f"{name}.prerequisite_card_ids",
        shape=matrix_shape,
        dtype="int8",
    )
    masks = _array(
        table.prerequisite_identity_masks,
        name=f"{name}.prerequisite_identity_masks",
        shape=matrix_shape,
        dtype="uint32",
    )
    rows = int(np.prod(prefix, dtype=int)) if prefix else 1
    for row in range(rows):
        for index in range(MAX_CONNECTIONS):
            key = (row, index)
            is_valid = bool(valid.reshape(rows, MAX_CONNECTIONS)[key])
            scalar_values = (
                source.reshape(rows, MAX_CONNECTIONS)[key],
                available.reshape(rows, MAX_CONNECTIONS)[key],
                provenance.reshape(rows, MAX_CONNECTIONS)[key],
                focus.reshape(rows, MAX_CONNECTIONS)[key],
                focus_mask.reshape(rows, MAX_CONNECTIONS)[key],
                count.reshape(rows, MAX_CONNECTIONS)[key],
            )
            row_ids = card_ids.reshape(rows, MAX_CONNECTIONS, MAX_CARDS)[key]
            row_masks = masks.reshape(rows, MAX_CONNECTIONS, MAX_CARDS)[key]
            if not is_valid:
                _require(
                    tuple(int(value) for value in scalar_values)
                    == (-1, -1, -1, -1, 0, 0),
                    f"{name} has noncanonical padded row",
                )
                _require(
                    bool(np.all(row_ids == -1)) and bool(np.all(row_masks == 0)),
                    f"{name} has noncanonical padded prerequisites",
                )
                continue
            source_id, boundary, provenance_id, focus_id, identity_mask, size = (
                int(value) for value in scalar_values
            )
            # Current-decision convention candidates use the target boundary as
            # their prospective source transition and become available at the
            # following boundary.  Established rows are strictly earlier.
            _require(
                0 <= source_id <= evidence_boundary,
                f"{name} source transition is out of range",
            )
            _require(
                source_id + 1 <= boundary <= evidence_boundary + 1,
                f"{name} availability boundary is out of range",
            )
            _require(provenance_id >= 0, f"{name} provenance is out of range")
            _require(0 <= focus_id < MAX_CARDS, f"{name} focus card is out of range")
            _identity_mask(identity_mask, name=f"{name} focus identity mask")
            _require(0 <= size <= MAX_CARDS, f"{name} prerequisite count is invalid")
            for child in range(MAX_CARDS):
                if child < size:
                    _require(
                        0 <= int(row_ids[child]) < MAX_CARDS,
                        f"{name} prerequisite card is out of range",
                    )
                    _identity_mask(
                        int(row_masks[child]),
                        name=f"{name} prerequisite identity mask",
                    )
                else:
                    _require(
                        int(row_ids[child]) == -1 and int(row_masks[child]) == 0,
                        f"{name} prerequisite padding is not canonical",
                    )


def _validate_obligations(
    table: Any,
    *,
    prefix: tuple[int, ...],
    name: str,
    evidence_boundary: int,
    num_players: int,
) -> None:
    """Validate complete Prompt/Finesse obligations and canonical padding."""

    row_shape = prefix + (MAX_OBLIGATIONS,)
    matrix_shape = row_shape + (MAX_HAND_SIZE,)
    valid = _array(table.valid, name=f"{name}.valid", shape=row_shape, dtype="bool")
    fields_and_dtypes = {
        "source_transition_index": "int16",
        "available_from_boundary": "int16",
        "provenance_id": "int16",
        "kind": "uint8",
        "owner_player": "int8",
        "focus_card_id": "int8",
        "focus_identity_mask": "uint32",
        "candidate_count": "int8",
        "current_candidate_index": "int8",
    }
    arrays = {
        field: _array(
            getattr(table, field),
            name=f"{name}.{field}",
            shape=row_shape,
            dtype=dtype,
        )
        for field, dtype in fields_and_dtypes.items()
    }
    card_ids = _array(
        table.candidate_card_ids,
        name=f"{name}.candidate_card_ids",
        shape=matrix_shape,
        dtype="int8",
    )
    masks = _array(
        table.candidate_identity_masks,
        name=f"{name}.candidate_identity_masks",
        shape=matrix_shape,
        dtype="uint32",
    )
    rows = int(np.prod(prefix, dtype=int)) if prefix else 1
    flat = {
        field: value.reshape(rows, MAX_OBLIGATIONS) for field, value in arrays.items()
    }
    flat_valid = valid.reshape(rows, MAX_OBLIGATIONS)
    flat_ids = card_ids.reshape(rows, MAX_OBLIGATIONS, MAX_HAND_SIZE)
    flat_masks = masks.reshape(rows, MAX_OBLIGATIONS, MAX_HAND_SIZE)
    for row in range(rows):
        for index in range(MAX_OBLIGATIONS):
            if not bool(flat_valid[row, index]):
                expected = {
                    "source_transition_index": -1,
                    "available_from_boundary": -1,
                    "provenance_id": -1,
                    "kind": int(ObligationKind.NONE),
                    "owner_player": -1,
                    "focus_card_id": -1,
                    "focus_identity_mask": 0,
                    "candidate_count": 0,
                    "current_candidate_index": -1,
                }
                _require(
                    all(
                        int(flat[field][row, index]) == padded
                        for field, padded in expected.items()
                    ),
                    f"{name} has noncanonical padded row",
                )
                _require(
                    bool(np.all(flat_ids[row, index] == -1))
                    and bool(np.all(flat_masks[row, index] == 0)),
                    f"{name} has noncanonical candidate padding",
                )
                continue
            source = int(flat["source_transition_index"][row, index])
            available = int(flat["available_from_boundary"][row, index])
            _require(
                0 <= source <= evidence_boundary,
                f"{name} source transition is out of range",
            )
            _require(
                source + 1 <= available <= evidence_boundary + 1,
                f"{name} availability boundary is out of range",
            )
            _require(
                int(flat["provenance_id"][row, index]) >= 0,
                f"{name} provenance is out of range",
            )
            kind = int(flat["kind"][row, index])
            _require(
                kind in (int(ObligationKind.PROMPT), int(ObligationKind.FINESSE)),
                f"{name} has an unknown obligation kind",
            )
            _require(
                0 <= int(flat["owner_player"][row, index]) < num_players,
                f"{name} owner is out of range",
            )
            _require(
                0 <= int(flat["focus_card_id"][row, index]) < MAX_CARDS,
                f"{name} focus card is out of range",
            )
            _identity_mask(
                int(flat["focus_identity_mask"][row, index]),
                name=f"{name} focus identity mask",
            )
            size = int(flat["candidate_count"][row, index])
            current = int(flat["current_candidate_index"][row, index])
            _require(1 <= size <= MAX_HAND_SIZE, f"{name} candidate count is invalid")
            _require(0 <= current < size, f"{name} candidate index is invalid")
            for child in range(MAX_HAND_SIZE):
                if child < size:
                    _require(
                        0 <= int(flat_ids[row, index, child]) < MAX_CARDS,
                        f"{name} candidate card is out of range",
                    )
                    _identity_mask(
                        int(flat_masks[row, index, child]),
                        name=f"{name} candidate identity mask",
                    )
                else:
                    _require(
                        int(flat_ids[row, index, child]) == -1
                        and int(flat_masks[row, index, child]) == 0,
                        f"{name} candidate padding is not canonical",
                    )


def _validate_classification(
    table: Any,
    *,
    prefix: tuple[int, ...],
    name: str,
    action_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Validate hierarchy, rule, meaning, and evidence classification axes."""

    action_shape = prefix + (MAX_ACTIONS,)
    available = _array(
        table.available,
        name=f"{name}.available",
        shape=prefix,
        dtype="bool",
    )
    valid = _array(
        table.action_valid,
        name=f"{name}.action_valid",
        shape=action_shape,
        dtype="bool",
    )
    final_follow = _array(
        table.final_follow_mask,
        name=f"{name}.final_follow_mask",
        shape=action_shape,
        dtype="bool",
    )
    final_violation = _array(
        table.final_violation_mask,
        name=f"{name}.final_violation_mask",
        shape=action_shape,
        dtype="bool",
    )
    rule_follow = _array(
        table.rule_follow_mask,
        name=f"{name}.rule_follow_mask",
        shape=prefix + (NUM_CLASSIFIERS, MAX_ACTIONS),
        dtype="bool",
    )
    rule_violation = _array(
        table.rule_violation_mask,
        name=f"{name}.rule_violation_mask",
        shape=prefix + (NUM_CLASSIFIERS, MAX_ACTIONS),
        dtype="bool",
    )
    focused = _array(
        table.focused_meaning_mask,
        name=f"{name}.focused_meaning_mask",
        shape=prefix + (MAX_ACTIONS, NUM_FOCUSED_MEANINGS),
        dtype="bool",
    )
    evidence = _array(
        table.semantic_evidence_mask,
        name=f"{name}.semantic_evidence_mask",
        shape=prefix + (MAX_ACTIONS, NUM_EVIDENCE_FLAGS),
        dtype="bool",
    )
    rows = int(np.prod(prefix, dtype=int)) if prefix else 1
    flat_available = available.reshape(rows)
    flat_valid = valid.reshape(rows, MAX_ACTIONS)
    flat_final_follow = final_follow.reshape(rows, MAX_ACTIONS)
    flat_final_violation = final_violation.reshape(rows, MAX_ACTIONS)
    flat_rule_follow = rule_follow.reshape(rows, NUM_CLASSIFIERS, MAX_ACTIONS)
    flat_rule_violation = rule_violation.reshape(rows, NUM_CLASSIFIERS, MAX_ACTIONS)
    flat_focused = focused.reshape(rows, MAX_ACTIONS, NUM_FOCUSED_MEANINGS)
    flat_evidence = evidence.reshape(rows, MAX_ACTIONS, NUM_EVIDENCE_FLAGS)
    expected = None if action_valid is None else np.asarray(action_valid, dtype=bool)
    for row in range(rows):
        row_valid = flat_valid[row]
        count = int(np.count_nonzero(row_valid))
        _require(
            count in _TOPOLOGY_BY_ACTION_COUNT,
            f"{name} has unsupported action topology",
        )
        _require(
            bool(np.all(row_valid[:count])) and not bool(np.any(row_valid[count:])),
            f"{name} action validity is not a canonical prefix",
        )
        if expected is not None:
            _require(
                bool(np.array_equal(row_valid, expected)),
                f"{name} action-valid axis differs from the aggregate result",
            )
        _require(
            not bool(np.any(flat_final_follow[row] & flat_final_violation[row])),
            f"{name} final Follow and Violation overlap",
        )
        _require(
            not bool(np.any(flat_rule_follow[row] & flat_rule_violation[row])),
            f"{name} rule Follow and Violation overlap",
        )
        noop = count - 1
        payload = (
            flat_final_follow[row]
            | flat_final_violation[row]
            | np.any(flat_rule_follow[row] | flat_rule_violation[row], axis=0)
            | np.any(flat_focused[row], axis=1)
            | np.any(flat_evidence[row], axis=1)
        )
        _require(not bool(payload[noop]), f"{name} classifies canonical NOOP")
        _require(
            not bool(np.any(payload[~row_valid])),
            f"{name} classifies a padded action",
        )
        if not bool(flat_available[row]):
            _require(
                not bool(np.any(payload)),
                f"{name} publishes classifications while unavailable",
            )
    return valid


def _validate_mistaken_actions(
    table: Any,
    *,
    evidence_boundary: int,
    num_players: int,
    action_count: int,
) -> None:
    """Validate universal Mistaken Action proofs and padding."""

    count = _scalar(table.count, name="result.mistaken_actions.count", dtype="int16")
    valid = _array(
        table.valid,
        name="result.mistaken_actions.valid",
        shape=(MAX_TRANSITIONS,),
        dtype="bool",
    )
    transition = _array(
        table.transition_index,
        name="result.mistaken_actions.transition_index",
        shape=(MAX_TRANSITIONS,),
        dtype="int16",
    )
    actor = _array(
        table.historical_actor,
        name="result.mistaken_actions.historical_actor",
        shape=(MAX_TRANSITIONS,),
        dtype="int8",
    )
    action = _array(
        table.action_id,
        name="result.mistaken_actions.action_id",
        shape=(MAX_TRANSITIONS,),
        dtype="int8",
    )
    violation = _array(
        table.rule_violation_mask,
        name="result.mistaken_actions.rule_violation_mask",
        shape=(MAX_TRANSITIONS, NUM_CLASSIFIERS),
        dtype="bool",
    )
    _require(count == int(np.count_nonzero(valid)), "Mistaken Action count mismatch")
    coordinates: list[int] = []
    for row in range(MAX_TRANSITIONS):
        if not bool(valid[row]):
            _require(
                int(transition[row]) == -1
                and int(actor[row]) == -1
                and int(action[row]) == -1
                and not bool(np.any(violation[row])),
                "Mistaken Action padding is not canonical",
            )
            continue
        transition_id = int(transition[row])
        _require(
            0 <= transition_id < evidence_boundary,
            "Mistaken Action transition is out of range",
        )
        _require(
            0 <= int(actor[row]) < num_players,
            "Mistaken Action actor is out of range",
        )
        _require(
            0 <= int(action[row]) < action_count - 1,
            "Mistaken Action action is out of range",
        )
        _require(
            bool(np.any(violation[row])),
            "Mistaken Action has no universal violating classifier",
        )
        coordinates.append(transition_id)
    _require(
        coordinates == sorted(set(coordinates)),
        "Mistaken Actions are not unique canonical transitions",
    )


def _validate_result(payload: HSMFullDiagnosticPayload) -> tuple[int, int, np.ndarray]:
    """Validate aggregate result coordinates, topology, tables, and padding."""

    result = payload.result
    generation = _scalar(
        result.generation_id, name="result.generation_id", dtype="uint32"
    )
    target = _scalar(
        result.target_boundary, name="result.target_boundary", dtype="int16"
    )
    evidence = _scalar(
        result.evidence_boundary,
        name="result.evidence_boundary",
        dtype="int16",
    )
    perspective = _scalar(
        result.perspective_player,
        name="result.perspective_player",
        dtype="int8",
    )
    program = _array(
        result.semantic_program_id,
        name="result.semantic_program_id",
        shape=(32,),
        dtype="uint8",
    )
    _scalar(
        result.semantic_profile_id,
        name="result.semantic_profile_id",
        dtype="uint8",
    )
    _require(generation > 0, "result generation must be nonzero")
    _require(
        0 <= target <= evidence <= MAX_TRANSITIONS, "result boundaries are invalid"
    )
    _require(
        tuple(int(value) for value in program)
        == tuple(int(value) for value in canonical_semantic_program_digest()),
        "full diagnostic has an unknown semantic-program identity",
    )
    action_valid = _validate_classification(
        result.action_classification,
        prefix=(),
        name="result.action_classification",
    )
    action_count = int(np.count_nonzero(action_valid))
    num_players = _TOPOLOGY_BY_ACTION_COUNT[action_count]
    _require(
        0 <= perspective < num_players,
        "result perspective player is outside its topology",
    )
    _validate_card_notes(result.card_notes, prefix=(), name="result.card_notes")
    _validate_play_connections(
        result.play_connections,
        prefix=(),
        name="result.play_connections",
        evidence_boundary=evidence,
    )
    _validate_obligations(
        result.obligations,
        prefix=(),
        name="result.obligations",
        evidence_boundary=evidence,
        num_players=num_players,
    )
    _validate_mistaken_actions(
        result.mistaken_actions,
        evidence_boundary=evidence,
        num_players=num_players,
        action_count=action_count,
    )
    solver = result.solver_diagnostics
    for field in (
        "retained_interpretation_count",
        "decision_count",
        "propagation_count",
        "exact_knowledge_query_count",
        "branch_create_count",
        "completed_branch_count",
        "reused_residual_count",
        "distinct_guard_reuse_count",
        "cache_miss_count",
        "cache_fallback_count",
        "branch_release_count",
        "peak_active_lane_count",
        "backpressure_count",
    ):
        value = _scalar(
            getattr(solver, field),
            name=f"result.solver_diagnostics.{field}",
            dtype="int32",
        )
        _require(value >= 0, f"result solver diagnostic {field} is negative")
    _require(
        int(np.asarray(solver.retained_interpretation_count)) > 0,
        "successful full diagnostic retained no exact interpretations",
    )
    capacity = result.capacity_diagnostics
    _require(
        bool(
            _array(
                capacity.within_proven_capacity,
                name="result.capacity_diagnostics.within_proven_capacity",
                shape=(),
                dtype="bool",
            )
        ),
        "successful full diagnostic exceeded proven capacity",
    )
    capacity_fields = (
        ("transition_count", "int16", 0, MAX_TRANSITIONS),
        ("card_count", "int8", 0, MAX_CARDS),
        ("connection_count", "int8", 0, MAX_CONNECTIONS),
        ("obligation_count", "int8", 0, MAX_OBLIGATIONS),
        ("transition_capacity", "int16", MAX_TRANSITIONS, MAX_TRANSITIONS),
        ("card_capacity", "int8", MAX_CARDS, MAX_CARDS),
        ("connection_capacity", "int8", MAX_CONNECTIONS, MAX_CONNECTIONS),
        ("obligation_capacity", "int8", MAX_OBLIGATIONS, MAX_OBLIGATIONS),
    )
    for field, dtype, minimum, maximum in capacity_fields:
        value = _scalar(
            getattr(capacity, field),
            name=f"result.capacity_diagnostics.{field}",
            dtype=dtype,
        )
        _require(
            minimum <= value <= maximum,
            f"result capacity diagnostic {field} is invalid",
        )
    return evidence, num_players, action_valid


def _validate_applications(
    applications: Any,
    *,
    diagnosis_valid: np.ndarray,
    evidence_boundary: int,
    num_players: int,
) -> None:
    """Validate complete declaration metadata and exact per-diagnosis values."""

    row_shape = (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS)
    count = _array(
        applications.count,
        name="diagnoses.convention_applications.count",
        shape=(MAX_DIAGNOSES,),
        dtype="int16",
    )
    valid = _array(
        applications.valid,
        name="diagnoses.convention_applications.valid",
        shape=row_shape,
        dtype="bool",
    )
    applicable = _array(
        applications.applicable,
        name="diagnoses.convention_applications.applicable",
        shape=row_shape,
        dtype="bool",
    )
    specifications = {
        "source_transition_index": ("int16", -1),
        "historical_actor": ("int8", -1),
        "outer_observer": ("int8", -1),
        "rule_id": ("int16", -1),
        "meaning_id": ("int16", -1),
        "subject_kind": ("uint8", 0),
        "subject_id": ("int16", -1),
        "provenance_id": ("int32", -1),
    }
    metadata = {
        field: _array(
            getattr(applications, field),
            name=f"diagnoses.convention_applications.{field}",
            shape=row_shape,
            dtype=dtype,
        )
        for field, (dtype, _) in specifications.items()
    }
    reference_valid: np.ndarray | None = None
    reference_metadata: tuple[np.ndarray, ...] | None = None
    for diagnosis in range(MAX_DIAGNOSES):
        row_valid = valid[diagnosis]
        if not bool(diagnosis_valid[diagnosis]):
            _require(
                int(count[diagnosis]) == 0
                and not bool(np.any(row_valid))
                and not bool(np.any(applicable[diagnosis])),
                "padded diagnosis has Convention Application values",
            )
        _require(
            int(count[diagnosis]) == int(np.count_nonzero(row_valid)),
            "Convention Application count does not match valid rows",
        )
        coordinates: list[tuple[int, ...]] = []
        for row in range(MAX_DIAGNOSTIC_OUTPUTS):
            if not bool(row_valid[row]):
                _require(
                    not bool(applicable[diagnosis, row])
                    and all(
                        int(metadata[field][diagnosis, row]) == padded
                        for field, (_, padded) in specifications.items()
                    ),
                    "Convention Application padding is not canonical",
                )
                continue
            source = int(metadata["source_transition_index"][diagnosis, row])
            actor = int(metadata["historical_actor"][diagnosis, row])
            observer = int(metadata["outer_observer"][diagnosis, row])
            rule = int(metadata["rule_id"][diagnosis, row])
            meaning = int(metadata["meaning_id"][diagnosis, row])
            subject_kind = int(metadata["subject_kind"][diagnosis, row])
            subject = int(metadata["subject_id"][diagnosis, row])
            provenance = int(metadata["provenance_id"][diagnosis, row])
            _require(
                0 <= source <= evidence_boundary,
                "Convention Application source transition is out of range",
            )
            _require(
                0 <= actor < num_players and 0 <= observer < num_players,
                "Convention Application player is out of range",
            )
            _enum_label(HSMApplicationRule, rule)
            _enum_label(HSMApplicationMeaning, meaning)
            _enum_label(HSMApplicationSubjectKind, subject_kind)
            maximum_subject = (
                MAX_ACTIONS
                if subject_kind == int(HSMApplicationSubjectKind.CANONICAL_ACTION)
                else MAX_CARDS
            )
            _require(
                0 <= subject < maximum_subject,
                "Convention Application subject is out of range",
            )
            _require(provenance >= 0, "Convention Application provenance is invalid")
            coordinates.append(
                (
                    source,
                    actor,
                    observer,
                    rule,
                    meaning,
                    subject_kind,
                    subject,
                    provenance,
                )
            )
        _require(
            len(coordinates) == len(set(coordinates)),
            "one diagnosis repeats a Convention Application declaration",
        )
        if bool(diagnosis_valid[diagnosis]):
            row_metadata = tuple(
                values[diagnosis].copy() for values in metadata.values()
            )
            if reference_valid is None:
                reference_valid = row_valid.copy()
                reference_metadata = row_metadata
            else:
                _require(
                    bool(np.array_equal(row_valid, reference_valid))
                    and all(
                        np.array_equal(left, right)
                        for left, right in zip(
                            row_metadata,
                            reference_metadata or (),
                            strict=True,
                        )
                    ),
                    "diagnoses do not share one Convention Application declaration axis",
                )


def _clause_commitment(
    guard: Any,
    *,
    diagnosis: int,
    clause: int,
    program_digest: np.ndarray,
) -> str:
    """Commit one exact symbolic clause without exposing hidden identities."""

    card_valid = np.asarray(guard.card_valid[diagnosis, clause], dtype=bool)
    domains = np.asarray(guard.identity_domain_mask[diagnosis, clause], dtype=np.uint32)
    application_valid = np.asarray(
        guard.application_valid[diagnosis, clause],
        dtype=bool,
    )
    application_values = np.asarray(
        guard.application_applicable[diagnosis, clause],
        dtype=bool,
    )
    primitive = {
        "schema": "hsm-symbolic-guard-v1",
        "semantic_program_id": bytes(program_digest).hex(),
        "evidence_boundary": int(guard.evidence_boundary[diagnosis, clause]),
        "semantic_profile_id": int(guard.semantic_profile_id[diagnosis, clause]),
        "applications": [
            [int(index), bool(application_values[index])]
            for index in np.flatnonzero(application_valid)
        ],
        "card_domains": [
            [int(index), int(domains[index])] for index in np.flatnonzero(card_valid)
        ],
    }
    encoded = json.dumps(
        primitive,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _validate_guards(
    payload: HSMFullDiagnosticPayload,
    *,
    diagnosis_valid: np.ndarray,
) -> tuple[Tuple[str, ...], ...]:
    """Validate exact symbolic DNF clauses and derive host-only commitments."""

    guard = payload.diagnoses.physical_guard
    count = _array(
        guard.count,
        name="diagnoses.physical_guard.count",
        shape=(MAX_DIAGNOSES,),
        dtype="int32",
    )
    clause_shape = (MAX_DIAGNOSES, MAX_DIAGNOSIS_GUARD_CLAUSES)
    application_shape = clause_shape + (MAX_DIAGNOSTIC_OUTPUTS,)
    card_shape = clause_shape + (MAX_CARDS,)
    valid = _array(
        guard.valid,
        name="diagnoses.physical_guard.valid",
        shape=clause_shape,
        dtype="bool",
    )
    application_valid = _array(
        guard.application_valid,
        name="diagnoses.physical_guard.application_valid",
        shape=application_shape,
        dtype="bool",
    )
    application_values = _array(
        guard.application_applicable,
        name="diagnoses.physical_guard.application_applicable",
        shape=application_shape,
        dtype="bool",
    )
    card_valid = _array(
        guard.card_valid,
        name="diagnoses.physical_guard.card_valid",
        shape=card_shape,
        dtype="bool",
    )
    domains = _array(
        guard.identity_domain_mask,
        name="diagnoses.physical_guard.identity_domain_mask",
        shape=card_shape,
        dtype="uint32",
    )
    proven = _array(
        guard.physical_feasibility_proven,
        name="diagnoses.physical_guard.physical_feasibility_proven",
        shape=clause_shape,
        dtype="bool",
    )
    evidence = _array(
        guard.evidence_boundary,
        name="diagnoses.physical_guard.evidence_boundary",
        shape=clause_shape,
        dtype="int16",
    )
    profile = _array(
        guard.semantic_profile_id,
        name="diagnoses.physical_guard.semantic_profile_id",
        shape=clause_shape,
        dtype="uint32",
    )
    result = payload.result
    result_evidence = int(np.asarray(result.evidence_boundary))
    result_profile = int(np.asarray(result.semantic_profile_id))
    diagnosis_applications = payload.diagnoses.convention_applications
    commitments: list[Tuple[str, ...]] = []
    program_digest = np.asarray(result.semantic_program_id, dtype=np.uint8)
    for diagnosis in range(MAX_DIAGNOSES):
        row_valid = valid[diagnosis]
        size = int(np.count_nonzero(row_valid))
        _require(
            int(count[diagnosis]) == size,
            "Physical Guard count does not match valid clauses",
        )
        if bool(diagnosis_valid[diagnosis]):
            _require(size > 0, "every diagnosis requires an exact Physical Guard")
        else:
            _require(size == 0, "padded diagnosis has Physical Guard clauses")
        row_commitments: list[str] = []
        exact_clauses: list[tuple[Any, ...]] = []
        for clause in range(MAX_DIAGNOSIS_GUARD_CLAUSES):
            if not bool(row_valid[clause]):
                _require(
                    not bool(np.any(application_valid[diagnosis, clause]))
                    and not bool(np.any(application_values[diagnosis, clause]))
                    and not bool(np.any(card_valid[diagnosis, clause]))
                    and not bool(np.any(domains[diagnosis, clause]))
                    and not bool(proven[diagnosis, clause])
                    and int(evidence[diagnosis, clause]) == -1
                    and int(profile[diagnosis, clause]) == 0,
                    "Physical Guard padding is not canonical",
                )
                continue
            _require(
                bool(proven[diagnosis, clause]),
                "Physical Guard clause lacks an exact feasibility proof",
            )
            _require(
                int(evidence[diagnosis, clause]) == result_evidence
                and int(profile[diagnosis, clause]) == result_profile,
                "Physical Guard coordinate differs from the result coordinate",
            )
            expected_valid = np.asarray(
                diagnosis_applications.valid[diagnosis],
                dtype=bool,
            )
            expected_values = np.asarray(
                diagnosis_applications.applicable[diagnosis],
                dtype=bool,
            )
            _require(
                bool(
                    np.array_equal(
                        application_valid[diagnosis, clause],
                        expected_valid,
                    )
                )
                and bool(
                    np.array_equal(
                        application_values[diagnosis, clause],
                        expected_values,
                    )
                ),
                "Physical Guard application assignment differs from its diagnosis",
            )
            for card in range(MAX_CARDS):
                domain = int(domains[diagnosis, clause, card])
                if bool(card_valid[diagnosis, clause, card]):
                    _identity_mask(domain, name="Physical Guard identity domain")
                else:
                    _require(
                        domain == 0,
                        "Physical Guard padded card domain is not zero",
                    )
            exact_clauses.append(
                (
                    tuple(
                        bool(value) for value in application_values[diagnosis, clause]
                    ),
                    tuple(bool(value) for value in card_valid[diagnosis, clause]),
                    tuple(int(value) for value in domains[diagnosis, clause]),
                )
            )
            row_commitments.append(
                _clause_commitment(
                    guard,
                    diagnosis=diagnosis,
                    clause=clause,
                    program_digest=program_digest,
                )
            )
        _require(
            len(exact_clauses) == len(set(exact_clauses)),
            "one diagnosis repeats an exact Physical Guard clause",
        )
        commitments.append(tuple(sorted(row_commitments)))
    return tuple(commitments)


def _materialize_card_beliefs(card_notes: Any) -> Tuple[CardBelief, ...]:
    """Materialize exact reason-separated card masks without formulas."""

    reason_fields = (
        ("play", card_notes.play_identity_mask),
        ("ready-play", card_notes.ready_play_identity_mask),
        ("waiting-play", card_notes.waiting_play_identity_mask),
        ("five-save", card_notes.five_save_identity_mask),
        ("two-save", card_notes.two_save_identity_mask),
        ("critical-save", card_notes.critical_save_identity_mask),
        ("prompt", card_notes.prompt_identity_mask),
        ("finesse", card_notes.finesse_identity_mask),
        ("good-touch", card_notes.good_touch_identity_mask),
        ("trash", card_notes.trash_identity_mask),
    )
    beliefs = [
        CardBelief(
            stable_card_id=int(card_notes.stable_card_id[slot]),
            candidate_identity_mask=int(card_notes.candidate_identity_mask[slot]),
            reason_identity_masks=tuple(
                CardBeliefReason(reason=reason, identity_mask=int(masks[slot]))
                for reason, masks in reason_fields
                if int(masks[slot]) != 0
            ),
        )
        for slot, valid in enumerate(card_notes.valid)
        if bool(valid)
    ]
    return tuple(sorted(beliefs))


def _materialize_play_connections(
    play_connections: Any,
) -> Tuple[MaterializedPlayConnection, ...]:
    """Materialize complete connections with ordered prerequisites."""

    connections = []
    for row, valid in enumerate(play_connections.valid):
        if not bool(valid):
            continue
        prerequisite_count = int(play_connections.prerequisite_count[row])
        connections.append(
            MaterializedPlayConnection(
                source_transition=int(play_connections.source_transition_index[row]),
                available_from_boundary=int(
                    play_connections.available_from_boundary[row]
                ),
                provenance_id=int(play_connections.provenance_id[row]),
                focus_card_id=int(play_connections.focus_card_id[row]),
                focus_identity_mask=int(play_connections.focus_identity_mask[row]),
                prerequisites=tuple(
                    CardIdentityRequirement(
                        stable_card_id=int(
                            play_connections.prerequisite_card_ids[row, index]
                        ),
                        identity_mask=int(
                            play_connections.prerequisite_identity_masks[row, index]
                        ),
                    )
                    for index in range(prerequisite_count)
                ),
            )
        )
    return tuple(sorted(connections))


def _materialize_obligations(
    obligations: Any,
) -> Tuple[MaterializedConnectionObligation, ...]:
    """Materialize complete obligations with ordered candidate state."""

    materialized = []
    for row, valid in enumerate(obligations.valid):
        if not bool(valid):
            continue
        candidate_count = int(obligations.candidate_count[row])
        materialized.append(
            MaterializedConnectionObligation(
                kind=_enum_label(ObligationKind, int(obligations.kind[row])),
                owner_player=int(obligations.owner_player[row]),
                source_transition=int(obligations.source_transition_index[row]),
                available_from_boundary=int(obligations.available_from_boundary[row]),
                provenance_id=int(obligations.provenance_id[row]),
                focus_card_id=int(obligations.focus_card_id[row]),
                focus_identity_mask=int(obligations.focus_identity_mask[row]),
                candidates=tuple(
                    CardIdentityRequirement(
                        stable_card_id=int(obligations.candidate_card_ids[row, index]),
                        identity_mask=int(
                            obligations.candidate_identity_masks[row, index]
                        ),
                    )
                    for index in range(candidate_count)
                ),
                current_candidate_index=int(obligations.current_candidate_index[row]),
            )
        )
    return tuple(sorted(materialized))


def _materialize_classifications(
    classification: Any,
) -> Tuple[MaterializedClassification, ...]:
    """Materialize only active final and rule-level classification claims."""

    materialized = []
    for action_id, valid in enumerate(classification.action_valid):
        if not bool(valid):
            continue
        final_follow = bool(classification.final_follow_mask[action_id])
        final_violation = bool(classification.final_violation_mask[action_id])
        if final_follow or final_violation:
            materialized.append(
                MaterializedClassification(
                    action_id=action_id,
                    classifier="hierarchy-resolved",
                    follow=final_follow,
                    violation=final_violation,
                )
            )
        for classifier_id in range(classification.rule_follow_mask.shape[0]):
            follow = bool(classification.rule_follow_mask[classifier_id, action_id])
            violation = bool(
                classification.rule_violation_mask[classifier_id, action_id]
            )
            if follow or violation:
                materialized.append(
                    MaterializedClassification(
                        action_id=action_id,
                        classifier=_enum_label(Classifier, classifier_id),
                        follow=follow,
                        violation=violation,
                    )
                )
    return tuple(sorted(materialized))


def _materialize_mistaken_actions(
    mistaken_actions: Any,
) -> Tuple[MaterializedMistakenAction, ...]:
    """Materialize the universal rule proofs shared by every diagnosis."""

    return tuple(
        sorted(
            MaterializedMistakenAction(
                transition_index=int(mistaken_actions.transition_index[row]),
                historical_actor=int(mistaken_actions.historical_actor[row]),
                action_id=int(mistaken_actions.action_id[row]),
                violating_classifiers=tuple(
                    _enum_label(Classifier, classifier_id)
                    for classifier_id, violated in enumerate(
                        mistaken_actions.rule_violation_mask[row]
                    )
                    if bool(violated)
                ),
            )
            for row, valid in enumerate(mistaken_actions.valid)
            if bool(valid)
        )
    )


def _materialize_semantic_values(
    classification: Any,
    *,
    active_only: bool,
) -> Tuple[MaterializedSemanticValue, ...]:
    """Materialize named focused meanings and semantic-evidence values."""

    values = []
    for action_id, valid in enumerate(classification.action_valid):
        if not bool(valid):
            continue
        for meaning_id in range(classification.focused_meaning_mask.shape[1]):
            active = bool(classification.focused_meaning_mask[action_id, meaning_id])
            if active or not active_only:
                values.append(
                    MaterializedSemanticValue(
                        action_id=action_id,
                        category="focused-meaning",
                        name=_enum_label(FocusedMeaning, meaning_id),
                        active=active,
                    )
                )
        for evidence_id in range(classification.semantic_evidence_mask.shape[1]):
            active = bool(classification.semantic_evidence_mask[action_id, evidence_id])
            if active or not active_only:
                values.append(
                    MaterializedSemanticValue(
                        action_id=action_id,
                        category="semantic-evidence",
                        name=_enum_label(EvidenceFlag, evidence_id),
                        active=active,
                    )
                )
    return tuple(sorted(values))


def _materialize_applications(
    applications: Any,
    diagnosis_id: int,
) -> Tuple[MaterializedConventionApplication, ...]:
    """Materialize complete named source-backed application declarations."""

    materialized = []
    for application_id in range(applications.valid.shape[1]):
        if not bool(applications.valid[diagnosis_id, application_id]):
            continue
        materialized.append(
            MaterializedConventionApplication(
                source_transition=int(
                    applications.source_transition_index[diagnosis_id, application_id]
                ),
                historical_actor=int(
                    applications.historical_actor[diagnosis_id, application_id]
                ),
                outer_observer=int(
                    applications.outer_observer[diagnosis_id, application_id]
                ),
                rule=_enum_label(
                    HSMApplicationRule,
                    int(applications.rule_id[diagnosis_id, application_id]),
                ),
                meaning=_enum_label(
                    HSMApplicationMeaning,
                    int(applications.meaning_id[diagnosis_id, application_id]),
                ),
                subject_kind=_enum_label(
                    HSMApplicationSubjectKind,
                    int(applications.subject_kind[diagnosis_id, application_id]),
                ),
                subject_id=int(applications.subject_id[diagnosis_id, application_id]),
                provenance_id=int(
                    applications.provenance_id[diagnosis_id, application_id]
                ),
                applicable=bool(applications.applicable[diagnosis_id, application_id]),
            )
        )
    return tuple(sorted(materialized))


def _semantic_signature(draft: _MaterializedDiagnosisDraft) -> tuple[Any, ...]:
    """Return the exact semantic tuple used for host diagnosis identity."""

    return (
        draft.applications,
        draft.card_beliefs,
        draft.play_connections,
        draft.connection_obligations,
        draft.classifications,
        draft.semantic_values,
    )


def _signature_bytes(signature: tuple[Any, ...]) -> bytes:
    """Encode one exact semantic tuple for stable diagnosis labels."""

    return json.dumps(
        _dto_primitive(signature),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def _application_consensus(
    drafts: Tuple[_MaterializedDiagnosisDraft, ...],
) -> Tuple[MaterializedConventionApplication, ...]:
    """Return every declaration true in every exact diagnosis."""

    if not drafts:
        return ()
    by_coordinate: dict[tuple[Any, ...], list[bool]] = {}
    templates: dict[tuple[Any, ...], MaterializedConventionApplication] = {}
    for draft in drafts:
        for application in draft.applications:
            coordinate = (
                application.source_transition,
                application.historical_actor,
                application.outer_observer,
                application.rule,
                application.meaning,
                application.subject_kind,
                application.subject_id,
                application.provenance_id,
            )
            templates[coordinate] = application
            by_coordinate.setdefault(coordinate, []).append(application.applicable)
    return tuple(
        sorted(
            MaterializedConventionApplication(
                source_transition=template.source_transition,
                historical_actor=template.historical_actor,
                outer_observer=template.outer_observer,
                rule=template.rule,
                meaning=template.meaning,
                subject_kind=template.subject_kind,
                subject_id=template.subject_id,
                provenance_id=template.provenance_id,
                applicable=True,
            )
            for coordinate, template in templates.items()
            if len(by_coordinate[coordinate]) == len(drafts)
            and all(by_coordinate[coordinate])
        )
    )


def _classification_arrays(table: Any) -> tuple[np.ndarray, ...]:
    """Return classification semantic arrays in stable combination order."""

    return (
        np.asarray(table.final_follow_mask, dtype=bool),
        np.asarray(table.final_violation_mask, dtype=bool),
        np.asarray(table.rule_follow_mask, dtype=bool),
        np.asarray(table.rule_violation_mask, dtype=bool),
        np.asarray(table.focused_meaning_mask, dtype=bool),
        np.asarray(table.semantic_evidence_mask, dtype=bool),
    )


def _validate_aggregate_and_consensus(
    payload: HSMFullDiagnosticPayload,
    *,
    diagnosis_indices: list[int],
    action_valid: np.ndarray,
    num_players: int,
    evidence_boundary: int,
) -> None:
    """Recompute every aggregate/consensus claim from correlated diagnoses."""

    diagnoses = payload.diagnoses
    result = payload.result
    consensus = payload.consensus
    _validate_card_notes(
        diagnoses.card_notes,
        prefix=(MAX_DIAGNOSES,),
        name="diagnoses.card_notes",
    )
    _validate_play_connections(
        diagnoses.play_connections,
        prefix=(MAX_DIAGNOSES,),
        name="diagnoses.play_connections",
        evidence_boundary=evidence_boundary,
    )
    _validate_obligations(
        diagnoses.obligations,
        prefix=(MAX_DIAGNOSES,),
        name="diagnoses.obligations",
        evidence_boundary=evidence_boundary,
        num_players=num_players,
    )
    _validate_classification(
        diagnoses.action_classification,
        prefix=(MAX_DIAGNOSES,),
        name="diagnoses.action_classification",
        action_valid=action_valid,
    )
    _validate_card_notes(consensus.card_notes, prefix=(), name="consensus.card_notes")
    _validate_play_connections(
        consensus.play_connections,
        prefix=(),
        name="consensus.play_connections",
        evidence_boundary=evidence_boundary,
    )
    _validate_obligations(
        consensus.obligations,
        prefix=(),
        name="consensus.obligations",
        evidence_boundary=evidence_boundary,
        num_players=num_players,
    )
    _validate_classification(
        consensus.action_classification,
        prefix=(),
        name="consensus.action_classification",
        action_valid=action_valid,
    )

    diagnosis_classifications = [
        _classification_arrays(_numeric_row(diagnoses.action_classification, diagnosis))
        for diagnosis in diagnosis_indices
    ]
    axes = tuple(
        np.stack(
            [classification[index] for classification in diagnosis_classifications],
            axis=0,
        )
        for index in range(6)
    )
    aggregate_expected = (
        np.all(axes[0], axis=0),
        np.any(axes[1], axis=0),
        np.all(axes[2], axis=0),
        np.any(axes[3], axis=0),
        np.any(axes[4], axis=0),
        np.any(axes[5], axis=0),
    )
    consensus_expected = tuple(np.all(axis, axis=0) for axis in axes)
    _require(
        all(
            np.array_equal(actual, expected)
            for actual, expected in zip(
                _classification_arrays(result.action_classification),
                aggregate_expected,
                strict=True,
            )
        ),
        "aggregate action classifications do not recompute from diagnoses",
    )
    _require(
        all(
            np.array_equal(actual, expected)
            for actual, expected in zip(
                _classification_arrays(consensus.action_classification),
                consensus_expected,
                strict=True,
            )
        ),
        "consensus action classifications do not recompute from diagnoses",
    )
    _require(
        bool(np.asarray(result.action_classification.available))
        == all(
            bool(np.asarray(diagnoses.action_classification.available[index]))
            for index in diagnosis_indices
        )
        == bool(np.asarray(consensus.action_classification.available)),
        "classification availability differs across correlated projections",
    )

    diagnosis_card_notes = [
        _numeric_row(diagnoses.card_notes, diagnosis) for diagnosis in diagnosis_indices
    ]
    valid_rows = [np.asarray(notes.valid, dtype=bool) for notes in diagnosis_card_notes]
    stable_rows = [
        np.asarray(notes.stable_card_id, dtype=np.int8)
        for notes in diagnosis_card_notes
    ]
    _require(
        all(np.array_equal(valid_rows[0], row) for row in valid_rows[1:])
        and all(np.array_equal(stable_rows[0], row) for row in stable_rows[1:]),
        "diagnoses disagree on current Stable Card rows",
    )
    _require(
        np.array_equal(np.asarray(result.card_notes.valid), valid_rows[0])
        and np.array_equal(np.asarray(consensus.card_notes.valid), valid_rows[0])
        and np.array_equal(
            np.asarray(result.card_notes.stable_card_id),
            stable_rows[0],
        )
        and np.array_equal(
            np.asarray(consensus.card_notes.stable_card_id),
            stable_rows[0],
        ),
        "aggregate/consensus Stable Card rows differ from diagnoses",
    )
    mask_fields = (
        "candidate_identity_mask",
        "play_identity_mask",
        "ready_play_identity_mask",
        "waiting_play_identity_mask",
        "five_save_identity_mask",
        "two_save_identity_mask",
        "critical_save_identity_mask",
        "prompt_identity_mask",
        "finesse_identity_mask",
        "good_touch_identity_mask",
        "trash_identity_mask",
    )
    for field in mask_fields:
        rows = np.stack(
            [
                np.asarray(getattr(notes, field), dtype=np.uint32)
                for notes in diagnosis_card_notes
            ],
            axis=0,
        )
        union = np.bitwise_or.reduce(rows, axis=0)
        intersection = np.bitwise_and.reduce(rows, axis=0)
        _require(
            np.array_equal(np.asarray(getattr(result.card_notes, field)), union),
            f"aggregate card-note field {field} does not recompute from diagnoses",
        )
        _require(
            np.array_equal(
                np.asarray(getattr(consensus.card_notes, field)),
                intersection,
            ),
            f"consensus card-note field {field} does not recompute from diagnoses",
        )

    def validate_correlated_table(
        diagnosis_table: Any,
        aggregate_table: Any,
        consensus_table: Any,
        *,
        table_name: str,
        row_count: int,
        mask_fields: tuple[str, ...],
        metadata_fields: tuple[str, ...],
    ) -> None:
        """Recompute one aligned fixed-row semantic output table."""

        valid_rows = np.stack(
            [
                np.asarray(diagnosis_table.valid[index], dtype=bool)
                for index in diagnosis_indices
            ],
            axis=0,
        )
        aggregate_valid = np.any(valid_rows, axis=0)
        universally_valid = np.all(valid_rows, axis=0)
        _require(
            np.array_equal(
                np.asarray(aggregate_table.valid, dtype=bool),
                aggregate_valid,
            ),
            f"aggregate {table_name} validity does not recompute from diagnoses",
        )
        _require(
            np.array_equal(
                np.asarray(consensus_table.valid, dtype=bool),
                universally_valid,
            ),
            f"consensus {table_name} validity does not recompute from diagnoses",
        )
        for field in metadata_fields:
            rows = np.stack(
                [
                    np.asarray(getattr(diagnosis_table, field)[index])
                    for index in diagnosis_indices
                ],
                axis=0,
            )
            trailing_axes = (1,) * (rows.ndim - 2)
            diagnosis_active = valid_rows.reshape(
                (len(diagnosis_indices), row_count) + trailing_axes
            )
            first_valid_diagnosis = np.argmax(valid_rows, axis=0)
            reference = rows[first_valid_diagnosis, np.arange(row_count)]
            _require(
                bool(
                    np.all(
                        np.where(
                            diagnosis_active,
                            rows == reference[None, ...],
                            True,
                        )
                    )
                ),
                f"diagnoses disagree on {table_name} metadata {field}",
            )
            aggregate_active = aggregate_valid.reshape((row_count,) + trailing_axes)
            consensus_active = universally_valid.reshape((row_count,) + trailing_axes)
            _require(
                bool(
                    np.all(
                        np.where(
                            aggregate_active,
                            np.asarray(getattr(aggregate_table, field)) == reference,
                            True,
                        )
                    )
                )
                and bool(
                    np.all(
                        np.where(
                            consensus_active,
                            np.asarray(getattr(consensus_table, field)) == reference,
                            True,
                        )
                    )
                ),
                f"aggregate/consensus {table_name} metadata {field} drifted",
            )
        for field in mask_fields:
            rows = np.stack(
                [
                    np.asarray(
                        getattr(diagnosis_table, field)[index],
                        dtype=np.uint32,
                    )
                    for index in diagnosis_indices
                ],
                axis=0,
            )
            trailing_axes = (1,) * (rows.ndim - 2)
            diagnosis_active = valid_rows.reshape(
                (len(diagnosis_indices), row_count) + trailing_axes
            )
            union = np.bitwise_or.reduce(
                np.where(diagnosis_active, rows, np.uint32(0)),
                axis=0,
            )
            intersection = np.bitwise_and.reduce(rows, axis=0)
            aggregate_active = aggregate_valid.reshape((row_count,) + trailing_axes)
            consensus_active = universally_valid.reshape((row_count,) + trailing_axes)
            union = np.where(aggregate_active, union, np.uint32(0))
            intersection = np.where(
                consensus_active,
                intersection,
                np.uint32(0),
            )
            _require(
                np.array_equal(
                    np.asarray(getattr(aggregate_table, field)),
                    union,
                ),
                f"aggregate {table_name} mask {field} does not recompute",
            )
            _require(
                np.array_equal(
                    np.asarray(getattr(consensus_table, field)),
                    intersection,
                ),
                f"consensus {table_name} mask {field} does not recompute",
            )

    validate_correlated_table(
        diagnoses.play_connections,
        result.play_connections,
        consensus.play_connections,
        table_name="Play Connections",
        row_count=MAX_CONNECTIONS,
        mask_fields=(
            "focus_identity_mask",
            "prerequisite_identity_masks",
        ),
        metadata_fields=(
            "source_transition_index",
            "available_from_boundary",
            "provenance_id",
            "focus_card_id",
            "prerequisite_count",
            "prerequisite_card_ids",
        ),
    )
    validate_correlated_table(
        diagnoses.obligations,
        result.obligations,
        consensus.obligations,
        table_name="obligations",
        row_count=MAX_OBLIGATIONS,
        mask_fields=(
            "focus_identity_mask",
            "candidate_identity_masks",
        ),
        metadata_fields=(
            "source_transition_index",
            "available_from_boundary",
            "provenance_id",
            "kind",
            "owner_player",
            "focus_card_id",
            "candidate_count",
            "current_candidate_index",
            "candidate_card_ids",
        ),
    )


def _build_drafts(
    payload: HSMFullDiagnosticPayload,
    *,
    diagnosis_indices: list[int],
    commitments: tuple[Tuple[str, ...], ...],
) -> Tuple[_MaterializedDiagnosisDraft, ...]:
    """Build validated exact semantic drafts in device discovery order."""

    numeric = payload.diagnoses
    drafts = []
    for diagnosis in diagnosis_indices:
        drafts.append(
            _MaterializedDiagnosisDraft(
                applications=_materialize_applications(
                    numeric.convention_applications,
                    diagnosis,
                ),
                card_beliefs=_materialize_card_beliefs(
                    _numeric_row(numeric.card_notes, diagnosis)
                ),
                play_connections=_materialize_play_connections(
                    _numeric_row(numeric.play_connections, diagnosis)
                ),
                connection_obligations=_materialize_obligations(
                    _numeric_row(numeric.obligations, diagnosis)
                ),
                classifications=_materialize_classifications(
                    _numeric_row(numeric.action_classification, diagnosis)
                ),
                semantic_values=_materialize_semantic_values(
                    _numeric_row(numeric.action_classification, diagnosis),
                    active_only=False,
                ),
                clause_ids=commitments[diagnosis],
                evidence_boundary=int(payload.result.evidence_boundary),
                semantic_profile_id=int(payload.result.semantic_profile_id),
            )
        )
    signatures = tuple(_semantic_signature(draft) for draft in drafts)
    _require(
        len(signatures) == len(set(signatures)),
        "numeric diagnoses contain duplicate semantic signatures",
    )
    return tuple(drafts)


def validate_full_diagnostic_payload(
    payload: HSMFullDiagnosticPayload,
) -> Tuple[_MaterializedDiagnosisDraft, ...]:
    """Deeply validate one numeric full-diagnostic payload before publication.

    The validator covers exact shapes and dtypes, canonical padding and counts,
    enum/range constraints, application metadata, guard/application equality,
    result coordinates, duplicate signatures, and aggregate/consensus
    recomputation.  It returns the validated host drafts so materialization
    cannot accidentally decode an unchecked payload.
    """

    _require(
        isinstance(payload, HSMFullDiagnosticPayload),
        "host materialization requires HSMFullDiagnosticPayload",
    )
    evidence, num_players, action_valid = _validate_result(payload)
    diagnoses = payload.diagnoses
    count = _scalar(diagnoses.count, name="diagnoses.count", dtype="int32")
    valid = _array(
        diagnoses.valid,
        name="diagnoses.valid",
        shape=(MAX_DIAGNOSES,),
        dtype="bool",
    )
    diagnosis_indices = [index for index in range(MAX_DIAGNOSES) if bool(valid[index])]
    _require(
        count == len(diagnosis_indices), "diagnosis count does not match valid rows"
    )
    _require(count > 0, "successful full diagnostic contains no diagnoses")
    _validate_applications(
        diagnoses.convention_applications,
        diagnosis_valid=valid,
        evidence_boundary=evidence,
        num_players=num_players,
    )
    commitments = _validate_guards(payload, diagnosis_valid=valid)
    _validate_aggregate_and_consensus(
        payload,
        diagnosis_indices=diagnosis_indices,
        action_valid=action_valid,
        num_players=num_players,
        evidence_boundary=evidence,
    )
    return _build_drafts(
        payload,
        diagnosis_indices=diagnosis_indices,
        commitments=commitments,
    )


def _validate_numeric_failure(outcome: HSMFullDiagnosticOutcome) -> None:
    """Validate the selected typed failure before exposing it to host code."""

    failure = outcome.failure
    category = _scalar(failure.category, name="failure.category", dtype="uint8")
    phase = _scalar(failure.phase, name="failure.phase", dtype="uint8")
    _enum_label(HSMEvaluationFailureCategory, category)
    _enum_label(HSMEvaluationPhase, phase)
    generation = _scalar(
        failure.generation_id,
        name="failure.generation_id",
        dtype="uint32",
    )
    target = _scalar(
        failure.target_boundary,
        name="failure.target_boundary",
        dtype="int16",
    )
    evidence = _scalar(
        failure.evidence_boundary,
        name="failure.evidence_boundary",
        dtype="int16",
    )
    topology = _scalar(failure.topology_id, name="failure.topology_id", dtype="uint8")
    perspective = _scalar(
        failure.perspective_player,
        name="failure.perspective_player",
        dtype="int8",
    )
    _require(generation > 0, "typed failure generation must be nonzero")
    _require(
        0 <= target <= evidence <= MAX_TRANSITIONS,
        "typed failure boundaries are invalid",
    )
    _require(2 <= topology <= 5, "typed failure topology is invalid")
    _require(0 <= perspective < topology, "typed failure perspective is invalid")
    _array(
        failure.capacity_manifest_id,
        name="failure.capacity_manifest_id",
        shape=(32,),
        dtype="uint8",
    )
    program = _array(
        failure.semantic_program_id,
        name="failure.semantic_program_id",
        shape=(32,),
        dtype="uint8",
    )
    _require(
        tuple(int(value) for value in program)
        == tuple(int(value) for value in canonical_semantic_program_digest()),
        "typed failure has an unknown semantic-program identity",
    )
    _scalar(
        failure.semantic_profile_id,
        name="failure.semantic_profile_id",
        dtype="uint8",
    )
    _array(
        failure.legal_action_mask,
        name="failure.legal_action_mask",
        shape=(MAX_ACTIONS,),
        dtype="bool",
    )


def materialize_full_diagnostic_outcome(
    outcome: HSMFullDiagnosticOutcome,
) -> MaterializedHSMFullDiagnostic:
    """Select and materialize exactly one success or raise its typed failure."""

    _require(
        isinstance(outcome, HSMFullDiagnosticOutcome),
        "host materialization requires HSMFullDiagnosticOutcome",
    )
    success = bool(
        _array(
            outcome.success_valid,
            name="outcome.success_valid",
            shape=(),
            dtype="bool",
        )
    )
    failure = bool(
        _array(
            outcome.failure_valid,
            name="outcome.failure_valid",
            shape=(),
            dtype="bool",
        )
    )
    _require(success != failure, "full-diagnostic outcome is not mutually exclusive")
    if failure:
        _validate_numeric_failure(outcome)
        raise HSMNumericEvaluationFailure(outcome.failure)
    return materialize_full_diagnostic(outcome.success)


def materialize_full_diagnostic(
    payload: HSMFullDiagnosticPayload,
) -> MaterializedHSMFullDiagnostic:
    """Validate and decode one numeric payload into canonical host DTOs."""

    drafts = validate_full_diagnostic_payload(payload)
    ordered = tuple(sorted(drafts, key=_semantic_signature))
    signatures = tuple(_semantic_signature(draft) for draft in ordered)
    diagnoses = []
    for draft, signature in zip(ordered, signatures, strict=True):
        digest = hashlib.sha256(_signature_bytes(signature)).hexdigest()
        diagnoses.append(
            MaterializedHSMDiagnosis(
                label=f"hsm-diagnosis:{digest}",
                physical_guard=MaterializedPhysicalGuard(
                    clause_ids=draft.clause_ids,
                    evidence_boundary=draft.evidence_boundary,
                    semantic_profile_id=draft.semantic_profile_id,
                ),
                applications=draft.applications,
                card_beliefs=draft.card_beliefs,
                play_connections=draft.play_connections,
                connection_obligations=draft.connection_obligations,
                classifications=draft.classifications,
                semantic_values=draft.semantic_values,
            )
        )
    consensus = payload.consensus
    draft_tuple = tuple(ordered)
    return MaterializedHSMFullDiagnostic(
        generation_id=int(payload.result.generation_id),
        target_boundary=int(payload.result.target_boundary),
        evidence_boundary=int(payload.result.evidence_boundary),
        perspective_player=int(payload.result.perspective_player),
        semantic_program_id=CANONICAL_SEMANTIC_PROGRAM_ID,
        semantic_profile_id=int(payload.result.semantic_profile_id),
        mistaken_actions=_materialize_mistaken_actions(payload.result.mistaken_actions),
        aggregate_action_classifications=_materialize_classifications(
            payload.result.action_classification
        ),
        diagnoses=tuple(diagnoses),
        consensus=MaterializedHSMConsensus(
            applications=_application_consensus(draft_tuple),
            card_beliefs=_materialize_card_beliefs(consensus.card_notes),
            play_connections=_materialize_play_connections(consensus.play_connections),
            connection_obligations=_materialize_obligations(consensus.obligations),
            classifications=_materialize_classifications(
                consensus.action_classification
            ),
            semantic_values=_materialize_semantic_values(
                consensus.action_classification,
                active_only=True,
            ),
        ),
    )
