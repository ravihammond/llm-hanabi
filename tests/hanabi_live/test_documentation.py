from __future__ import annotations

from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DOC = REPO_ROOT / "docs" / "hanabi-live-research-workflow.md"


def test_research_workflow_docs_cover_issue_49_acceptance_criteria() -> None:
    text = WORKFLOW_DOC.read_text(encoding="utf-8")

    required_phrases = [
        "hanabi-live research workflow",
        "single_game",
        "Pregame Table",
        "Game Seed",
        "Seeded Initial Layout",
        "Deck Order",
        "Seat Order",
        "Roster Player",
        "Seat ID",
        "Roster-Player Join Link",
        "Saved Replay",
        "uv run hanabi-live doctor",
        "uv run hanabi-live play --config configs/hanabi_live/single_game_local_random_bot.yaml",
        "configs/hanabi_live/pregame_table_local_random_bot.yaml",
        "configs/hanabi_live/single_game_remote_human.yaml",
        "configs/hanabi_live/single_game_trained_model.yaml",
        "uv run hanabi-live replay open artifacts/hanabi-live/replays/single_game_0.json",
        "Docker",
        "ports",
        "missing Seat Order support",
        "ngrok",
        "bot startup",
        "invalid actions",
        "replay import/open failures",
        "Remote users must receive only Roster-Player Join Links",
    ]
    for phrase in required_phrases:
        assert phrase in text

    forbidden_phrases = [
        "public lobby workflow",
        "seat-scoped link",
        "seat-scoped links",
        "replay-by-seed",
        "HANABI_LIVE_ADMIN_TOKEN",
    ]
    for phrase in forbidden_phrases:
        assert phrase not in text


def test_hanabi_live_example_configs_are_minimal_and_loadable() -> None:
    config_paths = [
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_local_random_bot.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "pregame_table_local_random_bot.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_remote_human.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_trained_model.yaml",
    ]

    for path in config_paths:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert set(config) == {"mode", "game", "roster"}
        assert config["mode"] in {"single_game", "pregame_table"}
        assert len(config["roster"]) >= 2

    pregame = yaml.safe_load(config_paths[1].read_text(encoding="utf-8"))
    assert pregame["mode"] == "pregame_table"
    assert "game_index" not in pregame["game"]

    remote = yaml.safe_load(config_paths[2].read_text(encoding="utf-8"))
    assert any(
        player.get("type") == "human" and player.get("location") == "remote"
        for player in remote["roster"]
    )

    trained = yaml.safe_load(config_paths[3].read_text(encoding="utf-8"))
    assert any(
        player.get("type") == "bot"
        and player.get("model_path") == "/absolute/path/to/model-folder"
        for player in trained["roster"]
    )
