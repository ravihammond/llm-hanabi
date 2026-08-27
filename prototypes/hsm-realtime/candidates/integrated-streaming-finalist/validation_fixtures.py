"""Authority-owned coordinates for finalist semantic validation.

This research helper replays every prefix through the raw JAXMARL authority,
the canonical archive, and the candidate's atomically adopted retained state.
It deliberately exposes no way to inject plans, fit bits, Source cuts, or
physical contexts into the selected-action seam.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from llm_hanabi.game_seed import (
    key_from_game_seed,
    runtime_key_from_game_seed,
)
from obl.obl_train.conventions.h_group.profiler.preset import acting_legal_actions
from obl.obl_train.conventions.h_group.profiler.transition import (
    accept_transition,
    validate_transition,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay


_HERE = Path(__file__).resolve().parent
_HSM_REALTIME = _HERE.parents[1]
_REPO = _HERE.parents[3]
_MAX_CORPUS = _HSM_REALTIME / "validation" / "max-history-corpus" / "corpus.json"
_INPUT_PATHS = {
    "candidate": _HERE / "integrated.py",
    "game_seed": _REPO / "src" / "llm_hanabi" / "game_seed.py",
    "game_seed_contract": _REPO / "src" / "llm_hanabi" / "game_seed_contract.py",
    "preset": _REPO
    / "src/obl/obl_train/conventions/h_group/profiler/preset.py",
    "transition": _REPO
    / "src/obl/obl_train/conventions/h_group/profiler/transition.py",
    "preset_loader": _REPO
    / "src/obl/obl_train/conventions/h_group/profiler/trusted_preset_games.py",
    "preset_corpus": _REPO
    / "src/obl/obl_train/conventions/h_group/profiler/data/preset_game_corpus_v1.json",
    "max_corpus": _MAX_CORPUS,
}
_EXPECTED_HASHES = {
    "candidate": "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088",
    "game_seed": "c109caa1fa9fc1f9c493c0e18b040028bbe6eb566fbc8a84610ca579142e3d58",
    "game_seed_contract": "60a54602f54f70516f9d822609aee3f7829f98b536a738a11c234285a5efc58e",
    "preset": "27be6f997d997979c6dfc78aad0873dda355d5a7f7234c7058c4bb7c39e522ae",
    "transition": "4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283",
    "preset_loader": "05308364eb70f3b31f9705ecded3fc82ae6de010cd8e2c874404752c702afdcd",
    "preset_corpus": "126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e",
    "max_corpus": "f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1",
}


def _verify_inputs() -> None:
    """Reject drift in every direct authority-fixture input."""

    mismatches = []
    for name, path in _INPUT_PATHS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != _EXPECTED_HASHES[name]:
            mismatches.append(f"{name}: expected {_EXPECTED_HASHES[name]}, got {actual}")
    if mismatches:
        raise ImportError("authority fixture input drift: " + "; ".join(mismatches))


def _load_candidate():
    """Load the pinned finalist source without package mutation."""

    name = "integrated_streaming_finalist_authority_candidate"
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(getattr(existing, "__file__", "")).resolve() != _INPUT_PATHS[
            "candidate"
        ].resolve():
            raise ImportError(f"module name {name} has a substituted owner")
        return existing
    spec = importlib.util.spec_from_file_location(name, _INPUT_PATHS["candidate"])
    if spec is None or spec.loader is None:
        raise ImportError("cannot load pinned integrated finalist")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_inputs()
integrated = _load_candidate()


class _AuthoritySequence(NamedTuple):
    """One checked action vector and optional archived-actor metadata."""

    actions: tuple[int, ...]
    actors: tuple[int, ...] | None


class AuthorityCoordinate(NamedTuple):
    """Immutable selected boundary owned by raw authority and archive replay."""

    kind: str
    seed: int
    boundary: int
    mcvp_enabled: bool
    environment: Any
    replay: CanonicalReplay
    authority_state: Any
    lane: Any
    incoming_state: Any
    empty_state: Any
    selected_action: jax.Array
    raw_legal_mask: jax.Array
    accepted_prefix: jax.Array
    transition_certificates: tuple[Any, ...]


def _max_history_sequence(seed: int) -> _AuthoritySequence:
    """Load one fully bounded maximum-history entry with schema checks."""

    payload = json.loads(_MAX_CORPUS.read_text())
    topology = payload.get("topology", {})
    if payload.get("status") != "AUTHORITY_VALIDATED_MAX_HISTORY_CORPUS":
        raise ValueError("maximum-history corpus status is not authoritative")
    if topology != {"num_players": 5, "hand_size": 4}:
        raise ValueError("maximum-history corpus topology drifted")
    for game in payload.get("games", ()):
        if int(game.get("game_seed", -1)) != seed:
            continue
        actions = tuple(int(value) for value in game["canonical_action_ids"])
        records = tuple(game["transitions"])
        actors = tuple(int(record["actor"]) for record in records)
        boundaries = tuple(int(record["boundary"]) for record in records)
        valid = (
            len(actions) == 72
            and int(game["action_count"]) == 72
            and int(game["last_selected_boundary"]) == 71
            and len(records) == 72
            and boundaries == tuple(range(72))
        )
        if not valid:
            raise ValueError("maximum-history entry violates fixed capacities")
        if actions != tuple(int(record["action_id"]) for record in records):
            raise ValueError("maximum-history action and transition rows disagree")
        return _AuthoritySequence(actions, actors)
    raise ValueError(f"maximum-history corpus has no seed {seed}")


def _preset_sequence(seed: int) -> _AuthoritySequence:
    """Load one packaged preset and bind game index to public seed."""

    games = load_trusted_preset_games(seed + 1)
    game = games[seed]
    if game.game_index != seed or game.game_seed != seed:
        raise ValueError("preset index, seed, and requested coordinate disagree")
    return _AuthoritySequence(tuple(map(int, game.canonical_action_ids)), None)


def _sequence(kind: str, seed: int, boundary: int) -> _AuthoritySequence:
    """Select one supported corpus and reject out-of-capacity boundaries."""

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if type(boundary) is not int or not 0 <= boundary <= 71:
        raise ValueError("selected boundary must be an integer in [0, 71]")
    if kind == "preset":
        value = _preset_sequence(seed)
    elif kind == "max_history":
        value = _max_history_sequence(seed)
    else:
        raise ValueError("kind must be 'preset' or 'max_history'")
    if boundary >= len(value.actions):
        raise ValueError("selected boundary has no corpus-selected action")
    return value


def _initial_authority(seed: int):
    """Create matching raw authority, replay archive, and runtime RNG."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    environment = jaxmarl.make("hanabi", num_agents=5)
    reset_key = key_from_game_seed(seed)
    _, authority_state = environment.reset(reset_key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(reset_key),
        authority_state=authority_state,
    )
    return environment, replay, authority_state, lane, runtime_key_from_game_seed(seed)


def _require_pre_validation(validation, step: int, actor: int | None) -> None:
    """Fail before adoption when authority, actor, action, or chronology differs."""

    required = (
        "physical_actor_valid",
        "roster_mapping_valid",
        "action_in_range",
        "authority_action_legal",
        "chronology_valid",
    )
    for name in required:
        if not bool(getattr(validation, name)):
            raise ValueError(f"authority validation failed at B{step}: {name}")
    if int(validation.pre_transition_count) != step:
        raise ValueError(f"archive coordinate mismatch at B{step}")
    if actor is not None and int(validation.acting_roster_player) != actor:
        raise ValueError(f"corpus acting-roster player mismatch at B{step}")


def _require_acceptance(evidence, step: int) -> None:
    """Require every prefix transition to advance both owners exactly once."""

    required = (
        "accepted",
        "physical_actor_valid",
        "roster_mapping_valid",
        "action_in_range",
        "authority_action_legal",
        "chronology_valid",
        "post_actor_valid",
        "authority_advanced_once",
        "archive_advanced_once",
        "same_action_archived",
        "terminal_state_matches",
        "archive_consistent",
    )
    for name in required:
        if not bool(getattr(evidence, name)):
            raise ValueError(f"accepted transition failed at B{step}: {name}")
    if bool(evidence.returned_episode):
        raise ValueError(f"corpus terminated before selected B{step + 1}")


def _adopt_prefix_step(
    environment, replay, authority_state, lane, rng, state, action, profile, step, actor
):
    """Evaluate, validate, accept, and atomically adopt one prefix transition."""

    selected = jnp.asarray(action, dtype=jnp.int8)
    validation = validate_transition(environment, authority_state, lane, selected)
    _require_pre_validation(validation, step, actor)
    semantic = integrated.evaluate_selected_action_jit(
        lane, selected, state, mcvp_enabled=profile
    )
    if not bool(semantic.valid_input):
        raise ValueError(f"candidate rejected authority-valid prefix B{step}")
    if int(semantic.state.observed_boundary) != step:
        raise ValueError(f"candidate retained state did not adopt B{step}")
    accepted = accept_transition(
        environment,
        replay,
        authority_state=authority_state,
        hsm_lane=lane,
        rng=rng,
        action_id=selected,
    )
    _require_acceptance(accepted.evidence, step)
    return accepted, semantic.state


def _require_target_coordinate(coordinate, sequence: _AuthoritySequence) -> None:
    """Check target legality, topology, action width, and retained cursor."""

    selected = coordinate.selected_action
    validation = validate_transition(
        coordinate.environment,
        coordinate.authority_state,
        coordinate.lane,
        selected,
    )
    actor = None if sequence.actors is None else sequence.actors[coordinate.boundary]
    _require_pre_validation(validation, coordinate.boundary, actor)
    acting_actor, legal = acting_legal_actions(
        coordinate.environment, coordinate.authority_state
    )
    request, _ = integrated._request_and_boundary(
        coordinate.lane, mcvp_enabled=coordinate.mcvp_enabled
    )
    expected_observed = coordinate.boundary - 1
    valid = (
        int(acting_actor) == int(validation.acting_roster_player)
        and legal.shape == (int(request.action_count),)
        and bool(legal[int(selected)])
        and int(request.target_boundary) == coordinate.boundary
        and int(coordinate.lane.archive.transition_count) == coordinate.boundary
        and int(coordinate.incoming_state.observed_boundary) == expected_observed
        and int(coordinate.incoming_state.generation_id)
        == int(coordinate.lane.archive.generation_id)
        and int(coordinate.incoming_state.root_count)
        == integrated._SHAPE.history.target_bound + 1
    )
    if not valid:
        raise ValueError("target coordinate, capacity, or retained cursor mismatch")


def build_coordinate(
    kind: str, seed: int, boundary: int, *, mcvp_enabled: bool
) -> AuthorityCoordinate:
    """Build one authority-legal selected coordinate with paired retained state."""

    if type(mcvp_enabled) is not bool:
        raise ValueError("MCVP profile must be one executable-static bool")
    sequence = _sequence(kind, seed, boundary)
    environment, replay, authority, lane, rng = _initial_authority(seed)
    state = integrated.initialize_state(lane)
    certificates = []
    for step, action in enumerate(sequence.actions[:boundary]):
        actor = None if sequence.actors is None else sequence.actors[step]
        accepted, state = _adopt_prefix_step(
            environment,
            replay,
            authority,
            lane,
            rng,
            state,
            action,
            mcvp_enabled,
            step,
            actor,
        )
        authority, lane, rng = (
            accepted.authority_state,
            accepted.hsm_lane,
            accepted.rng,
        )
        certificates.append(accepted.evidence)
    _, legal = acting_legal_actions(environment, authority)
    coordinate = AuthorityCoordinate(
        kind,
        seed,
        boundary,
        mcvp_enabled,
        environment,
        replay,
        authority,
        lane,
        state,
        integrated.initialize_state(lane),
        jnp.asarray(sequence.actions[boundary], dtype=jnp.int8),
        legal,
        jnp.asarray(sequence.actions[:boundary], dtype=jnp.int8),
        tuple(certificates),
    )
    _require_target_coordinate(coordinate, sequence)
    return coordinate
