"""Regenerate checked-in HSM capacity manifests and coverage reports."""

from pathlib import Path

from obl.obl_train.conventions.h_group.manifests import (
    render_capacity_manifest_artifact,
    render_capacity_manifest_coverage_report,
)


def main() -> None:
    """Write canonical generated artifacts under docs/reference."""

    reference = Path("docs/reference")
    reference.joinpath("hsm-capacity-manifests.json").write_text(
        render_capacity_manifest_artifact(),
        encoding="utf-8",
    )
    reference.joinpath("hsm-capacity-manifest-coverage.json").write_text(
        render_capacity_manifest_coverage_report(),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
