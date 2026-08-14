"""Regression coverage for issue #228's generated executable evidence."""

from __future__ import annotations

import ast

from scripts import generate_h_group_issue_228_architecture_report as architecture
from scripts import generate_h_group_issue_228_line_report as line_report
from scripts import generate_h_group_issue_228_replay_inventory as replay_inventory
from scripts import generate_h_group_issue_228_zero_residue as zero_residue


def _run_twice(generator, output) -> str:
    """Run one generator twice and require byte-identical output."""

    generator.OUTPUT = output
    generator.main()
    first = output.read_bytes()
    generator.main()
    assert output.read_bytes() == first
    return first.decode("utf-8")


def test_issue_228_evidence_is_deterministic_and_hard_gated(
    tmp_path,
    monkeypatch,
) -> None:
    """All four reports regenerate twice through their executable gates."""

    reports = {}
    for name, generator in (
        ("architecture", architecture),
        ("line", line_report),
        ("replay", replay_inventory),
        ("residue", zero_residue),
    ):
        output = tmp_path / f"{name}.md"
        monkeypatch.setattr(generator, "OUTPUT", output)
        reports[name] = _run_twice(generator, output)

    assert "Contracted domain graph: zero cycles" in reports["architecture"]
    assert "Hard gates: every affected file is at most 1,000" in reports["line"]
    assert "Exact affected production scope" in reports["replay"]
    assert "Zero unresolved dispositions" in reports["residue"]
    assert "UNRESOLVED obsolete adapter" not in reports["residue"]
    assert "select_chop_slot | compatibility-re-export" in reports["residue"]
    assert "select_focus_slot | compatibility-re-export" in reports["residue"]
    assert "UNRESOLVED replay compatibility re-export" not in reports["residue"]


def test_physical_limits_are_independently_reconciled() -> None:
    """Independently count affected physical files and every callable."""

    paths = line_report._affected_files()
    boundary_only = line_report._boundary_only_consumers()
    assert set(line_report._changed_files()) == set(paths) | set(boundary_only)
    assert set(paths).isdisjoint(boundary_only)
    assert all(line_report._is_boundary_only_consumer(path) for path in boundary_only)
    assert paths
    for path in paths:
        source = path.read_text(encoding="utf-8")
        assert len(source.splitlines()) <= 1000, path
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                size = (node.end_lineno or node.lineno) - node.lineno + 1
                assert size <= 300, (path, node.name, size)
                if size > 200:
                    relative = path.relative_to(line_report.PACKAGE).as_posix()
                    assert (relative, node.name) in line_report.REVIEWS


def test_replay_compatibility_reexports_are_classified_and_rejected() -> None:
    """A non-owner cannot preserve a replay symbol through ``__all__``."""

    path = "src/obl/obl_train/conventions/h_group/focused_clues.py"
    surfaces = zero_residue._surfaces(
        path,
        "from .replay import select_chop_slot\n"
        "__all__ = ['select_chop_slot']\n",
    )
    compatibility_surface = zero_residue.Surface(
        path=path,
        kind="compatibility-re-export",
        name="select_chop_slot",
        line=2,
        first="first",
        last="last",
        existed_at_base=False,
    )

    assert (
        compatibility_surface.kind,
        compatibility_surface.name,
        compatibility_surface.line,
    ) in surfaces
    assert zero_residue._is_replay_slice_surface(compatibility_surface)
    assert zero_residue._disposition(
        compatibility_surface,
        {(path, "compatibility-re-export", "select_chop_slot")},
        {path},
    ) == "UNRESOLVED replay compatibility re-export"
