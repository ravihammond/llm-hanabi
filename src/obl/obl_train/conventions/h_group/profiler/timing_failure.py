"""Own stable Selected Rollout Timing failure vocabulary and diagnostics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

MAX_FAILURE_MESSAGE_CHARACTERS = 512
MAX_DIAGNOSTIC_FACT_CHARACTERS = 256


class TimingFailureGroup(str, Enum):
    """Closed timing-owned failure categories."""

    CORPUS_HISTORY = "corpus_history"
    ROLLOUT_RUNTIME = "rollout_runtime"
    SHARED_SUPERVISION = "shared_supervision"


class TimingFailureCode(str, Enum):
    """Stable failure codes for every fatal timing owner."""

    CORPUS_INVALID = "CORPUS_INVALID"
    HISTORY_INVALID = "HISTORY_INVALID"
    ILLEGAL_ACTION = "ILLEGAL_ACTION"
    TERMINAL_CHRONOLOGY = "TERMINAL_CHRONOLOGY"
    HISTORY_DIVERGENCE = "HISTORY_DIVERGENCE"
    CALLBACK_PROTOCOL = "CALLBACK_PROTOCOL"
    CALLBACK_MASK = "CALLBACK_MASK"
    HSM_RUNTIME = "HSM_RUNTIME"
    ROLLOUT_RUNTIME = "ROLLOUT_RUNTIME"
    SYNCHRONIZATION = "SYNCHRONIZATION"
    START_FAILURE = "START_FAILURE"
    MALFORMED_PROTOCOL = "MALFORMED_PROTOCOL"
    TIMEOUT = "TIMEOUT"
    STREAM_CAPTURE_LIMIT = "STREAM_CAPTURE_LIMIT"
    WORKER_CRASH = "WORKER_CRASH"
    UNEXPECTED_EXIT = "UNEXPECTED_EXIT"
    CLEANUP_FAILURE = "CLEANUP_FAILURE"

    @property
    def group(self) -> TimingFailureGroup:
        """Return the one timing-owned category for this stable code."""

        if self in {
            self.CORPUS_INVALID,
            self.HISTORY_INVALID,
            self.ILLEGAL_ACTION,
            self.TERMINAL_CHRONOLOGY,
            self.HISTORY_DIVERGENCE,
        }:
            return TimingFailureGroup.CORPUS_HISTORY
        if self in {
            self.CALLBACK_PROTOCOL,
            self.CALLBACK_MASK,
            self.HSM_RUNTIME,
            self.ROLLOUT_RUNTIME,
            self.SYNCHRONIZATION,
        }:
            return TimingFailureGroup.ROLLOUT_RUNTIME
        return TimingFailureGroup.SHARED_SUPERVISION


def _bounded_fact(value: Any) -> str:
    """Encode one diagnostic fact deterministically within its public bound."""

    try:
        rendered = json.dumps(
            value,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (RecursionError, TypeError, ValueError):
        rendered = f"<{type(value).__name__}>"
    if len(rendered) > MAX_DIAGNOSTIC_FACT_CHARACTERS:
        return rendered[: MAX_DIAGNOSTIC_FACT_CHARACTERS - 1] + "…"
    return rendered


@dataclass(frozen=True)
class TimingDiagnostic:
    """Known public coordinates and one expected-versus-observed fact."""

    game_index: int | None = None
    game_seed: int | None = None
    timed_turn: int | None = None
    action: int | None = None
    fact: str | None = None
    expected: str | None = None
    observed: str | None = None

    @classmethod
    def from_facts(
        cls,
        *,
        game_index: int | None = None,
        game_seed: int | None = None,
        timed_turn: int | None = None,
        action: int | None = None,
        fact: str | None = None,
        expected: Any = None,
        observed: Any = None,
    ) -> TimingDiagnostic:
        """Bound arbitrary comparison values at the timing-owned boundary."""

        coordinates = (game_index, game_seed, timed_turn, action)
        if any(value is not None and type(value) is not int for value in coordinates):
            raise TypeError("timing diagnostic coordinates must be integers")
        if any(value is not None and value < 0 for value in coordinates):
            raise ValueError("timing diagnostic coordinates must be nonnegative")
        bounded_fact = None if fact is None else fact[:64]
        return cls(
            game_index=game_index,
            game_seed=game_seed,
            timed_turn=timed_turn,
            action=action,
            fact=bounded_fact,
            expected=None if expected is None else _bounded_fact(expected),
            observed=None if observed is None else _bounded_fact(observed),
        )

    def structured(self) -> dict[str, int | str]:
        """Omit unavailable facts while retaining a closed field set."""

        return {key: value for key, value in asdict(self).items() if value is not None}

    @classmethod
    def from_structured(cls, value: object) -> TimingDiagnostic:
        """Revalidate one worker-provided diagnostic without expanding it."""

        if not isinstance(value, dict) or not set(value) <= set(
            cls.__dataclass_fields__
        ):
            raise ValueError("timing failure diagnostic is malformed")
        coordinates = ("game_index", "game_seed", "timed_turn", "action")
        if any(
            field in value and (type(value[field]) is not int or value[field] < 0)
            for field in coordinates
        ):
            raise ValueError("timing failure diagnostic coordinates are malformed")
        text_fields = ("fact", "expected", "observed")
        if any(
            field in value
            and (
                not isinstance(value[field], str)
                or len(value[field]) > MAX_DIAGNOSTIC_FACT_CHARACTERS
            )
            for field in text_fields
        ):
            raise ValueError("timing failure diagnostic facts are malformed")
        if "fact" in value and len(value["fact"]) > 64:
            raise ValueError("timing failure diagnostic fact label is malformed")
        return cls(**value)


class SelectedRolloutTimingError(ValueError):
    """Fatal semantic or runtime defect before supervised projection."""

    def __init__(
        self,
        code: TimingFailureCode,
        message: str,
        *,
        diagnostic: TimingDiagnostic | None = None,
    ) -> None:
        """Retain a stable code and bounded useful public message."""

        self.code = TimingFailureCode(code)
        self.group = self.code.group
        self.message = message[:MAX_FAILURE_MESSAGE_CHARACTERS]
        self.diagnostic = diagnostic
        super().__init__(self.message)
