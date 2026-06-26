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
        "configs/hanabi_live/single_game_local_human_local_model_bot.yaml",
        "configs/hanabi_live/single_game_local_human_local_model_bot_seeded.yaml",
        "configs/hanabi_live/single_game_remote_human_local_model_bot.yaml",
        "configs/hanabi_live/single_game_remote_human_local_model_bot_seeded.yaml",
        "uv run hanabi-live replay open artifacts/hanabi-live/replays/single_game_0.json",
        "Docker",
        "ports",
        "missing Seat Order support",
        "Cloudflare Quick Tunnel",
        "Remote Human URL",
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


def test_doctor_docs_match_stack_behavior() -> None:
    """Doctor docs must describe only the checks run_doctor actually performs."""

    from hanabi_live.doctor import run_doctor

    result = run_doctor(
        layout_resolver=lambda seed: object(),
        source_classifier=lambda: ("installed-package", "/tmp/jaxmarl"),
    )
    assert "hanabi-live-stack: skipped" in result.lines

    text = WORKFLOW_DOC.read_text(encoding="utf-8")
    collapsed = " ".join(text.split())
    # Doctor resolves the seeded layout, reports JAXMARL, then checks the stack.
    assert "reports the active JAXMARL source" in collapsed
    assert "hanabi-live-stack: reachable" in collapsed


def test_vanilla_stack_manual_check_is_recorded() -> None:
    text = WORKFLOW_DOC.read_text(encoding="utf-8")

    required_phrases = [
        "Vanilla Hanabi.live Stack",
        "git submodule update --init third_party/hanabi-live",
        "make hanabi-live-compose-up",
        "docker compose --env-file configs/hanabi_live/hanabi-live.local.env -f docker-compose.hanabi-live.yml up -d --build",
        "http://127.0.0.1:1212",
        "Recorded manual playable check",
        "make hanabi-live-compose-down",
        "docker compose --env-file configs/hanabi_live/hanabi-live.local.env -f docker-compose.hanabi-live.yml down --remove-orphans -v",
    ]
    for phrase in required_phrases:
        assert phrase in text


def test_hanabi_live_example_configs_are_minimal_and_loadable() -> None:
    config_paths = [
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_local_random_bot.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "pregame_table_local_random_bot.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_remote_human.yaml",
        REPO_ROOT / "configs" / "hanabi_live" / "single_game_trained_model.yaml",
        REPO_ROOT
        / "configs"
        / "hanabi_live"
        / "single_game_local_human_local_model_bot.yaml",
        REPO_ROOT
        / "configs"
        / "hanabi_live"
        / "single_game_local_human_local_model_bot_seeded.yaml",
        REPO_ROOT
        / "configs"
        / "hanabi_live"
        / "single_game_remote_human_local_model_bot.yaml",
        REPO_ROOT
        / "configs"
        / "hanabi_live"
        / "single_game_remote_human_local_model_bot_seeded.yaml",
    ]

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

    trained = yaml.safe_load(config_paths[3].read_text(encoding="utf-8"))
    assert any(
        _model_path(player).endswith(
            "src/obl/obl_train/outputs/2026-06-16/06-16-12"
        )
        for player in trained["players"]
    )

    local_model = yaml.safe_load(config_paths[4].read_text(encoding="utf-8"))
    assert "game" not in local_model or "seed" not in local_model["game"]
    assert any(
        _model_path(player) == "src/obl/obl_train/outputs/2026-06-16/06-16-12"
        for player in local_model["players"]
    )

    seeded_local_model = yaml.safe_load(config_paths[5].read_text(encoding="utf-8"))
    assert seeded_local_model["game"]["seed"] == 1300
    assert any(
        _model_path(player) == "src/obl/obl_train/outputs/2026-06-16/06-16-12"
        for player in seeded_local_model["players"]
    )

    remote_model = yaml.safe_load(config_paths[6].read_text(encoding="utf-8"))
    assert "game" not in remote_model or "seed" not in remote_model["game"]
    assert remote_model["players"] == [
        {"human": "remote"},
        {"model": {"path": "src/obl/obl_train/outputs/2026-06-16/06-16-12"}},
    ]

    seeded_remote_model = yaml.safe_load(config_paths[7].read_text(encoding="utf-8"))
    assert seeded_remote_model["game"]["seed"] == 1300
    assert seeded_remote_model["players"] == [
        {"human": "remote"},
        {"model": {"path": "src/obl/obl_train/outputs/2026-06-16/06-16-12"}},
    ]


def test_hanabi_live_docs_and_configs_do_not_show_legacy_player_forms() -> None:
    checked_paths = [
        WORKFLOW_DOC,
        REPO_ROOT / "docs" / "hanabi-live-rcpo-play-plan.md",
        *sorted((REPO_ROOT / "configs" / "hanabi_live").glob("*.yaml")),
    ]
    legacy_player_phrases = [
        "roster:",
        "type: bot",
        "model_path",
        "builtin://random",
    ]
    legacy_tunnel_paths = [
        REPO_ROOT / "CONTEXT.md",
        *sorted((REPO_ROOT / "docs").rglob("*.md")),
        *sorted((REPO_ROOT / "configs" / "hanabi_live").glob("*.yaml")),
    ]
    legacy_tunnel_phrases = [
        "n" + "grok",
    ]

    for path in checked_paths:
        text = path.read_text(encoding="utf-8")
        for phrase in legacy_player_phrases:
            assert phrase not in text

    for path in legacy_tunnel_paths:
        assert "n" + "grok" not in path.as_posix()
        text = path.read_text(encoding="utf-8")
        for phrase in legacy_tunnel_phrases:
            assert phrase not in text


def test_hanabi_live_docs_show_player_override_forms() -> None:
    text = WORKFLOW_DOC.read_text(encoding="utf-8")

    required_phrases = [
        "--player2 random",
        "--player3 model.path=/models/override",
        "--player3 model=/models/override",
        "--player2 human.remote",
    ]
    for phrase in required_phrases:
        assert phrase in text


def test_hanabi_live_docs_explain_willflame_runtime_placement() -> None:
    text = WORKFLOW_DOC.read_text(encoding="utf-8")

    required_phrases = [
        "Willflame live play",
        "--runner native",
        "host-side Node subprocess",
        "--runner compose",
        "generated Compose override",
        "Research Bot Join Sessions",
        "admin token",
    ]
    for phrase in required_phrases:
        assert phrase in text


def _model_path(player: object) -> str:
    if isinstance(player, dict) and "model" in player:
        model = player["model"]
        if isinstance(model, dict):
            return str(model.get("path", ""))
        return str(model)
    return ""
