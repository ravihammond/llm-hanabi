from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def _example_config_paths() -> list[Path]:
    """List the existing Live examples in their established scenario order.

    Returns:
        Ordered paths for the existing Live configuration scenarios.
    """

    # Keep scenario ordering stable so each later assertion reads the same example.
    return [
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_local_random_bot.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "pregame_table_local_random_bot.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_remote_human.yaml",
    ]


def test_hanabi_live_example_configs_are_minimal_and_loadable() -> None:
    """Check retained examples and their session configuration."""

    # Load retained examples before checking their schema and session-specific settings.
    config_paths = _example_config_paths()

    for path in config_paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert {"mode", "players"} <= set(config)
        assert set(config) <= {"mode", "game", "players"}
        assert config["mode"] in {"single_game", "pregame_table"}
        assert len(config["players"]) >= 2

    pregame = yaml.safe_load(config_paths[1].read_text(encoding="utf-8"))
    assert pregame["mode"] == "pregame_table"
    assert "game_index" not in pregame["game"]

    remote = yaml.safe_load(config_paths[2].read_text(encoding="utf-8"))
    assert {"human": "remote"} in remote["players"]


def test_hanabi_live_docs_and_configs_use_current_player_and_tunnel_forms() -> None:
    """Check current player configuration and tunnel terminology.
    """

    # Scan active guidance and examples before checking the supported tunnel contract.
    checked_paths = [
        *sorted((REPO_ROOT / "configs" / "hanabi_live").glob("*.yaml")),
    ]
    legacy_player_phrases = [
        "roster:",
        "type: bot",
        "model_path",
        "builtin://random",
    ]
    active_tunnel_paths = [
        *sorted(
            path
            for path in (REPO_ROOT / "docs").rglob("*.md")
            if not _is_superseded_adr(path)
        ),
        *sorted((REPO_ROOT / "configs" / "hanabi_live").glob("*.yaml")),
    ]
    legacy_tunnel_phrases = [
        "ngrok authtoken",
        "ngrok_authtoken",
        "localhost" + ".run",
        "lhr" + ".life",
    ]

    for path in checked_paths:
        text = path.read_text(encoding="utf-8")
        for phrase in legacy_player_phrases:
            assert phrase not in text

    for path in active_tunnel_paths:
        text = path.read_text(encoding="utf-8").lower()
        for phrase in legacy_tunnel_phrases:
            assert phrase not in text

    adr = (
        (
            REPO_ROOT
            / "docs"
            / "adr"
            / "0011-remote-human-tunnel-uses-cloudflare-quick-tunnel.md"
        )
        .read_text(encoding="utf-8")
        .lower()
    )
    assert "cloudflare quick tunnel" in adr
    assert "cloudflared" in adr
    assert "sidecar" in adr


def test_hanabi_live_has_no_active_retired_tunnel_provider_artifacts() -> None:
    """Check that retired tunnel providers remain absent from active source.
    """

    # Check packaging and source separately so retired providers cannot reappear unnoticed.
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert '"ngrok"' not in pyproject
    assert not (REPO_ROOT / "src" / "hanabi_live" / "cloudflare_tunnel.py").exists()
    assert not (REPO_ROOT / "src" / "hanabi_live" / "ngrok_tunnel.py").exists()
    assert not (
        REPO_ROOT / "tests" / "src" / "hanabi_live" / "test_ngrok_tunnel.py"
    ).exists()
    retired_source_phrases = [
        "ngrok",
        "localhost" + ".run",
        "lhr" + ".life",
        "hanabi_live_tunnel_provider",
        "cloudflared_path",
    ]
    for path in sorted((REPO_ROOT / "src" / "hanabi_live").glob("*.py")):
        text = path.read_text(encoding="utf-8").lower()
        for phrase in retired_source_phrases:
            assert phrase not in text


def test_adr_index_has_contiguous_numbered_entries() -> None:
    """Check the ADR sequence and each indexed decision status.
    """

    # Read the numbered decisions, then match each status and title to its index row.
    adr_dir = REPO_ROOT / "docs" / "adr"
    adr_paths = sorted(
        path for path in adr_dir.glob("*.md") if path.name != "README.md"
    )
    numbers = [path.name.split("-", 1)[0] for path in adr_paths]
    index = (adr_dir / "README.md").read_text(encoding="utf-8")

    assert numbers == [f"{number:04d}" for number in range(1, len(numbers) + 1)]
    for path in adr_paths:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\nstatus: ")
        _, frontmatter_text, _ = text.split("---", 2)
        frontmatter = yaml.safe_load(frontmatter_text)
        status = frontmatter["status"]
        title = next(
            line.removeprefix("# ")
            for line in text.splitlines()
            if line.startswith("# ")
        )
        if status == "accepted":
            display_status = "Accepted"
        elif status == "superseded":
            display_status = f"Superseded by {frontmatter['superseded_by']}"
        else:
            display_status = (
                f"Superseded by {status.removeprefix('superseded by ADR-')}"
            )
        row_prefix = f"| [{path.name[:4]}]({path.name}) | "
        row = next(
            (line for line in index.splitlines() if line.startswith(row_prefix)),
            None,
        )
        assert row is not None
        assert row.endswith(f" | {title} |")
        indexed_status = row.removeprefix(row_prefix).split(" | ", 1)[0]
        assert indexed_status == display_status or indexed_status.startswith(
            f"{display_status};"
        )


def _is_superseded_adr(path: Path) -> bool:
    """Identify an ADR whose frontmatter marks the decision superseded.

    Args:
        path: Candidate documentation path.

    Returns:
        Whether this path is an ADR with a superseded status.
    """

    # Limit frontmatter parsing to ADR files before inspecting their status.
    adr_dir = REPO_ROOT / "docs" / "adr"
    if path.parent != adr_dir:
        return False
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return False
    _, frontmatter_text, _ = text.split("---", 2)
    frontmatter = yaml.safe_load(frontmatter_text)
    return str(frontmatter.get("status", "")).startswith("superseded")
