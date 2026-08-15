"""Regression coverage for issue #228's compatibility-surface detector."""

from __future__ import annotations

from scripts import generate_h_group_issue_228_zero_residue as zero_residue


def test_replay_compatibility_reexports_are_classified_and_rejected() -> None:
    """A non-owner cannot preserve a replay symbol through ``__all__``."""

    path = "src/obl/obl_train/conventions/h_group/focused_clues.py"
    surfaces = zero_residue._surfaces(
        path,
        "from .replay import select_chop_slot\n" "__all__ = ['select_chop_slot']\n",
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
    assert (
        zero_residue._disposition(
            compatibility_surface,
            {(path, "compatibility-re-export", "select_chop_slot")},
            {path},
        )
        == "UNRESOLVED replay compatibility re-export"
    )
