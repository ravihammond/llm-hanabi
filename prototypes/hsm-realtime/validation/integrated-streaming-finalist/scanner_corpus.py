"""Pure corpus decoding and exact resource-binding helper for the scanner."""

from __future__ import annotations

import json
from pathlib import Path


def read_actions(contract, rt, kind: str, seed: int, path: Path):
    """Decode one complete corpus game without assuming a repository path."""

    if kind not in {"preset", "max"}:
        raise ValueError(f"unsupported corpus kind {kind!r}")
    if type(seed) is not int or seed < 0:
        raise ValueError("corpus seed/index must be a nonnegative integer")
    consumed_bytes = path.read_bytes()
    consumed_sha256 = contract.sha256_bytes(consumed_bytes)
    canonical_sha256 = None
    if kind == "preset":
        canonical_sha256 = contract.sha256_file(contract.PRESET_CORPUS)
        if consumed_sha256 != canonical_sha256:
            raise ValueError("external preset corpus bytes differ from protected resource")
    payload = json.loads(consumed_bytes)
    if kind == "preset":
        if not isinstance(payload, list) or seed >= len(payload):
            raise ValueError(f"preset corpus has no game index {seed}")
        actions = payload[seed]
        metadata = {
            "case_id": f"{rt.trusted_preset_games.PRESET_GAME_CORPUS_ID}_game_{seed}",
            "game_index": seed,
            "game_seed": rt.trusted_preset_games.PRESET_GAME_RUN_SEED + seed,
            "corpus_id": rt.trusted_preset_games.PRESET_GAME_CORPUS_ID,
            "corpus_version": rt.trusted_preset_games.PRESET_GAME_CORPUS_VERSION,
            "protected_resource_sha256": canonical_sha256,
            "consumed_resource_matches_protected": True,
        }
    else:
        games = payload.get("games", []) if isinstance(payload, dict) else []
        match = next(
            (game for game in games if int(game.get("game_seed", -1)) == seed), None
        )
        if match is None:
            raise ValueError(f"maximum-history corpus has no game seed {seed}")
        actions = match.get("canonical_action_ids")
        metadata = {
            "case_id": match.get("case_id", f"max_history_seed_{seed}"),
            "game_seed": seed,
            "corpus_status": payload.get("status"),
            "expected_action_count": payload.get("expected_action_count"),
            "topology": payload.get("topology"),
        }
    if not isinstance(actions, list) or not actions:
        raise ValueError(f"{kind} seed {seed} has no action sequence")
    if any(type(action) is not int or action < 0 or action >= 48 for action in actions):
        raise ValueError(f"{kind} seed {seed} has malformed canonical actions")
    if kind == "max":
        complete = (
            len(actions) == 72
            and metadata["expected_action_count"] == 72
            and match.get("action_count") == 72
            and match.get("last_selected_boundary") == 71
            and match.get("final_transition_count") == 72
            and match.get("terminal") is True
        )
        if not complete:
            raise ValueError("maximum-history corpus game lacks its H=72 certificate")
    metadata.update(
        {
            "path": contract.path_label(path),
            "file_sha256": consumed_sha256,
            "action_count": len(actions),
            "canonical_action_ids": actions,
            "actions_sha256": contract.sha256_bytes(
                json.dumps(actions, separators=(",", ":")).encode()
            ),
        }
    )
    return actions, metadata
