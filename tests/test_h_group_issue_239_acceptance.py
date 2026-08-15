"""Executable final-acceptance evidence for issue #239 and PRD #227."""

from __future__ import annotations

import hashlib

from scripts import generate_h_group_issue_239_architecture_record as architecture


def test_final_architecture_record_is_complete_and_current() -> None:
    """The committed record is a deterministic projection of every hard gate."""

    generated = architecture.render()
    committed = architecture.REPORT.read_text(encoding="utf-8")

    assert hashlib.sha256(committed.encode()).digest() == hashlib.sha256(
        generated.encode()
    ).digest(), "regenerate the issue #239 final architecture record"
    for heading in (
        "## Final folder tree",
        "## Module responsibility and interface map",
        "## Complete import dependency graph",
        "## Complete physical line-count report",
        "## Public-export inventory",
        "## Former giant-owner disposition",
        "## Complete zero-residue inventory",
        "## Independent evidence and retained authority adapters",
        "## Integrated two-path trace",
        "## Eleven-slice validation matrix",
        "## Final acceptance",
    ):
        assert heading in generated
    assert "Zero unresolved dispositions." in generated
    assert "No known in-scope cleanup remains." in generated
    assert "UNRESOLVED" not in generated
