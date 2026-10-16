"""Keep the workflow audit faithful to actual module dependencies."""

import pytest

from tests.src.rl.conventions.h_group import hsm_workflow_test_support as support


@pytest.mark.parametrize(
    ("source", "expected"),
    (("from . import sibling\n", {"sample.sibling"}),
     ("from . import SharedValue\n", {"sample"})),
    ids=("sibling-module", "facade-symbol"))
def test_package_import_distinguishes_submodule_and_export(
        tmp_path, monkeypatch, source, expected):
    """Resolve a sibling directly while retaining genuine facade dependencies.

    Args:
        tmp_path: Temporary physical source tree for the audit input.
        monkeypatch: Point the test auditor at this independent source tree.
        source: A sibling-module import or an exported-symbol import.
        expected: Independently specified module dependency set.
    """
    # Only the filesystem boundary moves; the actual AST resolver stays intact.
    package = tmp_path / "src" / "sample"
    package.mkdir(parents=True)
    feature = package / "feature.py"
    feature.write_text(source)
    monkeypatch.setattr(support, "REPO_ROOT", tmp_path)
    modules = {"sample", "sample.feature", "sample.sibling"}

    # Relative sibling imports cannot invent a dependency on all public exports.
    assert support._import_targets(feature, modules) == expected
