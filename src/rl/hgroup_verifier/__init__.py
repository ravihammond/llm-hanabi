"""Shared read-only approval location without loading replay or presentation."""

from pathlib import Path

# Discovery and capture safeguards resolve the same authoritative repository root.
APPROVED_DIRECTORY = (
    Path(__file__).resolve().parents[3]
    / "tests/src/rl/hgroup_verifier/approved"
)
