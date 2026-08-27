"""Shared import-light primitives for strict parallel-v2 evidence validation."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import parallel_v2_evidence_contract as contract


def exact_integer(value: Any, *, positive: bool = False) -> bool:
    """Recognize exact JSON integers while rejecting Booleans."""

    return type(value) is int and (not positive or value > 0)


def finite_number(value: Any, *, nonnegative: bool = False) -> bool:
    """Recognize finite JSON numbers while rejecting Booleans."""

    valid = type(value) in (int, float) and math.isfinite(value)
    return valid and (not nonnegative or value >= 0)


def sha256_digest(value: Any) -> bool:
    """Recognize one lowercase SHA-256 digest."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def json_exact(left: Any, right: Any) -> bool:
    """Compare JSON values in the canonical byte domain, including exact types."""

    return contract.json_exact(left, right)


def rendered_json(value: Any) -> bytes | None:
    """Render one worker JSON file exactly, or return ``None`` if malformed."""

    try:
        return contract.canonical_bytes(value) + b"\n"
    except (TypeError, ValueError):
        return None


def rendered_jsonl(rows: Any) -> bytes | None:
    """Render an exact canonical JSONL stream, or reject a non-list value."""

    if not isinstance(rows, list):
        return None
    try:
        return b"".join(contract.canonical_bytes(row) + b"\n" for row in rows)
    except (TypeError, ValueError):
        return None


def digest_and_length(data: bytes | None) -> tuple[str | None, int | None]:
    """Return a SHA-256/length pair for exact retained bytes."""

    if data is None:
        return None, None
    return hashlib.sha256(data).hexdigest(), len(data)


def adjacent_over_budget(samples: Any, budget: Any) -> bool | None:
    """Derive the two-consecutive-sample RSS termination condition."""

    if not exact_integer(budget, positive=True) or not isinstance(samples, list):
        return None
    if not all(exact_integer(value, positive=True) for value in samples):
        return None
    return any(
        left > budget and right > budget
        for left, right in zip(samples, samples[1:])
    )
