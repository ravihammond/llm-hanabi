"""Regression coverage for issue #228's generated architecture evidence."""

from __future__ import annotations

from scripts import generate_h_group_issue_228_zero_residue as generator

_ISSUE_FIXED_POINT = "2f0c002a81a0edbe6f3d6c976a06e19277625831"


def test_zero_residue_inventory_uses_immutable_issue_fixed_point(
    tmp_path, monkeypatch
) -> None:
    """Moving the shared branch ref cannot change the audited source baseline."""

    output = tmp_path / "zero-residue.md"
    monkeypatch.setattr(generator, "OUTPUT", output)

    generator.main()

    report = output.read_text(encoding="utf-8")
    assert f"fixed point `{_ISSUE_FIXED_POINT}`" in report
    assert (
        "| `src/obl/obl_train/conventions/h_group/__init__.py:3` "
        "`.contract: FollowViolation` | import | `2f0c002a81a0` /"
    ) in report
    assert (
        "`JAXMARLHSMAdapter` | adapter | `2f0c002a81a0` /"
    ) in report
    assert "retained real Game Authority adapter; sole owner" in report
    assert (
        "`src/obl/obl_train/conventions/h_group/solver/action_plan.py` | "
        "module |"
    ) in report
    assert "deleted; no compatibility surface remains" in report
    assert "## Semantic hard gates" in report
    assert "normalization, replay preparation, exact semantic traversal" in report
    assert "UNRESOLVED" not in report
