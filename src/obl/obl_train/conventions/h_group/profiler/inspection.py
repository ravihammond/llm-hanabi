"""Raw-authority replay and one-call Boundary Catalogue Inspection."""

from __future__ import annotations

from functools import partial
from time import perf_counter
from typing import Any, Callable

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.hanabi_render import (
    format_card_identity,
    format_profiler_game_state,
    iter_seats,
)

from ..authority import _project_physical_truth
from ..hierarchy import RuleKind
from ..machine import HSM, _evaluate_actions_profiled
from ..topology import Topology
from ..types import NUM_IDENTITIES, CardNoteKind, HSMState
from .configuration import ProfilerConfig
from .execution import compile_selected_step
from .report import BoundaryReport

_PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")
_COLOR_NAMES = ("Red", "Yellow", "Green", "White", "Blue")
_CARD_NOTE_LABELS = (
    (CardNoteKind.GROUNDED, "Grounded"),
    (CardNoteKind.GOOD_TOUCH, "Good Touch"),
    (CardNoteKind.PLAY, "Play"),
    (CardNoteKind.PROMPT, "Prompt"),
    (CardNoteKind.FINESSE, "Finesse"),
    (CardNoteKind.FIVE_SAVE, "5 Save"),
    (CardNoteKind.TWO_SAVE, "2 Save"),
    (CardNoteKind.CRITICAL_SAVE, "Critical Save"),
    (CardNoteKind.TRASH, "Trash"),
)


def _batch(value: Any) -> Any:
    """Add one game batch axis to an authority state."""

    return jax.tree.map(lambda item: item[None], value)


def _acting_legal(environment: Any, state: Any) -> tuple[int, int, jax.Array]:
    """Return acting seat, acting roster player, and its legal mask."""

    seat = int(jnp.argmax(state.cur_player_idx))
    roster_player = int(state.seat_order[seat])
    legal = environment.get_legal_moves(state)[environment.agents[roster_player]]
    return seat, roster_player, legal.astype(jnp.bool_)


def _environment_actions(
    environment: Any, acting_roster_player: int, action_id: int
) -> dict[str, jax.Array]:
    """Place one selected action on the authority's roster-player axis."""

    return {
        agent: jnp.asarray(
            action_id if player == acting_roster_player else environment.num_moves - 1,
            dtype=jnp.int32,
        )
        for player, agent in enumerate(environment.agents)
    }


def _replay_prefix(
    environment: Any,
    selected_step: Callable[..., Any],
    authority_state: Any,
    hsm_state: HSMState,
    actions: tuple[int, ...],
    rng: jax.Array,
) -> tuple[Any, HSMState, jax.Array]:
    """Replay a supplied real prefix through raw authority and selected HSM."""

    for turn, action_id in enumerate(actions):
        _, acting_roster, legal = _acting_legal(environment, authority_state)
        if not 0 <= action_id < environment.num_moves or not bool(legal[action_id]):
            raise ValueError(f"preset action {action_id} is illegal at turn {turn}")
        rng, step_key = jax.random.split(rng)
        _, after, _, done, _ = environment.step_env(
            step_key,
            authority_state,
            _environment_actions(environment, acting_roster, action_id),
        )
        update = selected_step(
            hsm_state,
            _batch(authority_state),
            _batch(after),
            jnp.asarray([action_id], dtype=jnp.int32),
            jnp.ones((1,), dtype=jnp.bool_),
            jnp.zeros((1,), dtype=jnp.bool_),
        )
        hsm_state = jax.block_until_ready(update.next_state)
        authority_state = after
        if bool(done["__all__"]) and turn + 1 != len(actions):
            raise ValueError("preset action prefix continues after terminal")
    return authority_state, hsm_state, rng


def _prepare_prefix(
    environment: Any,
    machine: HSM,
    authority_state: Any,
    hsm_state: HSMState,
    actions: tuple[int, ...],
    rng: jax.Array,
) -> tuple[Any, HSMState, jax.Array, float, float]:
    """Compile one selected step and execute the causal prefix warmly."""

    if not actions:
        return authority_state, hsm_state, rng, 0.0, 0.0
    compilation_started = perf_counter()
    selected_step = compile_selected_step(machine, hsm_state, _batch(authority_state))
    compilation = perf_counter() - compilation_started
    replay_started = perf_counter()
    authority_state, hsm_state, rng = _replay_prefix(
        environment,
        selected_step,
        authority_state,
        hsm_state,
        actions,
        rng,
    )
    return (
        authority_state,
        hsm_state,
        rng,
        compilation,
        perf_counter() - replay_started,
    )


def _compile_and_run_catalogue(
    topology: Topology,
    hsm_state: HSMState,
    authority_state: Any,
    action_ids: jax.Array,
    legal_mask: jax.Array,
) -> tuple[Any, float, float]:
    """Compile and execute the one full-action profiled catalogue."""

    executable = jax.jit(partial(_evaluate_actions_profiled, topology=topology))
    authority = _batch(authority_state)
    started = perf_counter()
    compiled = executable.lower(hsm_state, authority, action_ids, legal_mask).compile()
    compilation = perf_counter() - started
    started = perf_counter()
    profiled = jax.block_until_ready(
        compiled(hsm_state, authority, action_ids, legal_mask)
    )
    return profiled, compilation, perf_counter() - started


def _state_bytes(state: HSMState) -> int:
    """Return physical bytes in one game lane of persistent HSM state."""

    return sum(
        int(leaf[0].size * leaf.dtype.itemsize) for leaf in jax.tree.leaves(state)
    )


def _identity_text(mask: int) -> str:
    """Render a packed Candidate Identity Mask compactly."""

    colors = ("R", "Y", "G", "W", "B")
    identities = [
        f"{colors[index // 5]}{index % 5 + 1}"
        for index in range(NUM_IDENTITIES)
        if mask & (1 << index)
    ]
    return ",".join(identities)


def action_description(
    action_id: int,
    *,
    acting_seat: int,
    topology: Topology,
    player_names_by_seat: tuple[str, ...],
) -> str:
    """Translate one environment Action ID into the established reader label."""

    if action_id < topology.hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * topology.hand_size:
        return f"Play card {action_id - topology.hand_size}"
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    clue_index = action_id - (color_start if action_id < rank_start else rank_start)
    relative_target = clue_index // 5
    clue = (
        _COLOR_NAMES[clue_index % 5]
        if action_id < rank_start
        else str(clue_index % 5 + 1)
    )
    target = (acting_seat + relative_target + 1) % topology.num_players
    return f"Clue {clue} to {player_names_by_seat[target]}"


def _beliefs(
    environment: Any,
    authority_state: Any,
    hsm_state: HSMState,
    evidence: Any,
) -> tuple[dict[str, Any], ...]:
    """Format authoritative card notes with a host-only truth overlay."""

    physical_hands = _project_physical_truth(authority_state)
    rows = []
    for seat in range(environment.num_agents):
        for slot in range(environment.hand_size):
            card_id = int(hsm_state.hand_card_ids[0, seat, slot])
            if card_id < 0:
                continue
            masks = evidence.card_note_masks[0, seat, slot]
            notes = tuple(
                {
                    "label": label,
                    "identity_mask": int(masks[int(kind)]),
                    "possibilities": _identity_text(int(masks[int(kind)])),
                }
                for kind, label in _CARD_NOTE_LABELS
                if kind == CardNoteKind.GROUNDED or int(masks[int(kind)]) != 0
            )
            rows.append(
                {
                    "seat": seat,
                    "hand_slot": slot,
                    "physical": format_card_identity(
                        environment, physical_hands[seat, slot]
                    ),
                    "notes": notes,
                }
            )
    return tuple(rows)


def _player_rows(
    environment: Any,
    authority_state: Any,
    names_by_seat: tuple[str, ...],
) -> tuple[tuple[int, ...], tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Project physical-seat, roster-player, and authority-hand rows."""

    roster_by_seat = tuple(
        int(authority_state.seat_order[seat]) for seat in range(environment.num_agents)
    )
    players = tuple(
        {
            "name": names_by_seat[seat],
            "seat": seat,
            "roster_player": roster_by_seat[seat],
        }
        for seat in range(environment.num_agents)
    )
    physical_hands = _project_physical_truth(authority_state)
    hands = tuple(
        {
            "player_name": names_by_seat[seat],
            "seat": seat,
            "cards": tuple(
                {
                    "hand_slot": slot,
                    "physical_identity": format_card_identity(
                        environment, physical_hands[seat, slot]
                    ),
                }
                for slot in range(environment.hand_size)
            ),
        }
        for seat in range(environment.num_agents)
    )
    return roster_by_seat, players, hands


def _physical_turn_order(
    names_by_seat: tuple[str, ...], first_seat: int
) -> tuple[str, ...]:
    """Return display names in physical play order from the reset starter."""

    return tuple(
        names_by_seat[seat] for seat in iter_seats(len(names_by_seat), first_seat)
    )


def _status(label: str, established: bool | None) -> dict[str, Any]:
    """Return one named action-detail fact."""

    return {"label": label, "established": established}


def _discard_explanations(
    action_id: int,
    evidence: Any,
    rule_follows: tuple[bool, ...],
    rule_violations: tuple[bool, ...],
) -> tuple[dict[str, Any], ...]:
    """Return uniform target and priority evidence for one discard."""

    trash_row = int(RuleKind.TRASH_BEFORE_CHOP)
    early_row = int(RuleKind.EARLY_GAME)
    trash_applies = rule_follows[trash_row] or rule_violations[trash_row]
    early_applies = rule_follows[early_row] or rule_violations[early_row]
    return (
        {
            "heading": "Target",
            "facts": (
                _status("Known trash", bool(evidence.known_trash[0, action_id])),
                _status("Chop", bool(evidence.chop[0, action_id])),
            ),
        },
        {
            "heading": "Priority",
            "facts": (
                _status(
                    "Trash before chop",
                    rule_follows[trash_row] if trash_applies else None,
                ),
                _status(
                    "Play/clue before first chop",
                    rule_follows[early_row] if early_applies else None,
                ),
            ),
        },
    )


def _play_explanation(
    action_id: int, evidence: Any, acting_seat: int, hand_size: int
) -> dict[str, Any]:
    """Explain a play using current meanings and accepted Good Touch evidence."""

    slot = action_id - hand_size
    notes = evidence.card_note_masks[0, acting_seat, slot]
    facts = (
        _status("Direct", bool(evidence.play_ready[0, acting_seat, slot])),
        _status("Prompt", bool(notes[int(CardNoteKind.PROMPT)])),
        _status("Finesse", bool(notes[int(CardNoteKind.FINESSE)])),
        _status("Good Touch", bool(evidence.good_touch_playable[0, action_id])),
    )
    return {"heading": "Meaning", "facts": facts}


def _action_explanations(
    action_id: int,
    evidence: Any,
    rule_follows: tuple[bool, ...],
    rule_violations: tuple[bool, ...],
    *,
    acting_seat: int,
    topology: Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Project retained evidence into the established action detail rows."""

    if action_id < topology.hand_size:
        return (
            _discard_explanations(action_id, evidence, rule_follows, rule_violations),
            (),
        )
    if action_id < 2 * topology.hand_size:
        return (
            (_play_explanation(action_id, evidence, acting_seat, topology.hand_size),),
            (),
        )
    return _clue_explanations(
        action_id, evidence, rule_follows, acting_seat, topology, authority_hands
    )


def _clue_focus(
    action_id: int,
    evidence: Any,
    acting_seat: int,
    topology: Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> dict[str, str]:
    """Describe the retained clue focus using the physical truth overlay."""

    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    base = color_start if action_id < rank_start else rank_start
    recipient = (acting_seat + (action_id - base) // 5 + 1) % topology.num_players
    focus_slot = int(evidence.focus_slot[0, action_id])
    physical = authority_hands[recipient]["cards"][focus_slot]["physical_identity"]
    return {"label": f"Card {focus_slot} ({physical})"}


def _clue_explanations(
    action_id: int,
    evidence: Any,
    rule_follows: tuple[bool, ...],
    acting_seat: int,
    topology: Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Project retained clue meanings, connections, and principle checks."""

    relationships = tuple(
        _status(label, bool(getattr(evidence, field)[0, action_id]))
        for label, field in (
            ("Direct", "direct_route"),
            ("Prompt", "prompt_route"),
            ("Finesse", "finesse_route"),
        )
    )
    explanations = (
        {
            "heading": "Focus",
            "facts": (
                _clue_focus(
                    action_id, evidence, acting_seat, topology, authority_hands
                ),
            ),
        },
        {
            "heading": "Meaning",
            "facts": tuple(
                _status(label, bool(getattr(evidence, field)[0, action_id]))
                for label, field in (
                    ("Play", "play_meaning"),
                    ("5 Save", "five_save_meaning"),
                    ("2 Save", "two_save_meaning"),
                    ("Critical Save", "critical_save_meaning"),
                )
            ),
        },
        {"heading": "Play via", "facts": relationships},
        {
            "heading": "Checks",
            "facts": (
                _status("Good Touch", rule_follows[int(RuleKind.GOOD_TOUCH)]),
                _status("Save Principle", rule_follows[int(RuleKind.SAVE_PRINCIPLE)]),
            ),
        },
    )
    return explanations, relationships


def _action_rows(
    profiled: Any,
    legal: jax.Array,
    *,
    acting_seat: int,
    topology: Topology,
    names_by_seat: tuple[str, ...],
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    """Transfer same-call classification and explanation evidence to host rows."""

    result = jax.device_get(profiled.result)
    evidence = jax.device_get(profiled.evidence)
    legal_host = np.asarray(legal, dtype=bool)
    rows = []
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    action_ids = [*range(color_start)]
    for recipient in range(topology.num_players - 1):
        action_ids.extend(
            range(color_start + 5 * recipient, color_start + 5 * (recipient + 1))
        )
        action_ids.extend(
            range(rank_start + 5 * recipient, rank_start + 5 * (recipient + 1))
        )
    for action_id in action_ids:
        if not legal_host[action_id]:
            continue
        rows.append(
            _action_row(
                action_id,
                result,
                evidence,
                acting_seat=acting_seat,
                topology=topology,
                names_by_seat=names_by_seat,
                authority_hands=authority_hands,
            )
        )
    return tuple(rows)


def _action_row(
    action_id: int,
    result: Any,
    evidence: Any,
    *,
    acting_seat: int,
    topology: Topology,
    names_by_seat: tuple[str, ...],
    authority_hands: tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    """Build one legal action row from classification and retained evidence."""

    rule_follows = tuple(map(bool, evidence.rule_follows[0, action_id]))
    rule_violations = tuple(map(bool, evidence.rule_violations[0, action_id]))
    explanations, relationships = _action_explanations(
        action_id,
        evidence,
        rule_follows,
        rule_violations,
        acting_seat=acting_seat,
        topology=topology,
        authority_hands=authority_hands,
    )
    return {
        "action_id": action_id,
        "description": action_description(
            action_id,
            acting_seat=acting_seat,
            topology=topology,
            player_names_by_seat=names_by_seat,
        ),
        "follows": bool(result.follows[0, action_id]),
        "violations": bool(result.violations[0, action_id]),
        "capacity_overflow": bool(evidence.capacity_overflow[0, action_id]),
        "rule_follows": rule_follows,
        "rule_violations": rule_violations,
        "known_trash": bool(evidence.known_trash[0, action_id]),
        "chop": bool(evidence.chop[0, action_id]),
        "focus_card_id": int(evidence.focus_card_id[0, action_id]),
        "focus_slot": int(evidence.focus_slot[0, action_id]),
        "direct_route": bool(evidence.direct_route[0, action_id]),
        "prompt_route": bool(evidence.prompt_route[0, action_id]),
        "finesse_route": bool(evidence.finesse_route[0, action_id]),
        "good_touch": bool(evidence.good_touch[0, action_id]),
        "save_principle": bool(evidence.save_principle[0, action_id]),
        "play_meaning": bool(evidence.play_meaning[0, action_id]),
        "five_save_meaning": bool(evidence.five_save_meaning[0, action_id]),
        "two_save_meaning": bool(evidence.two_save_meaning[0, action_id]),
        "critical_save_meaning": bool(evidence.critical_save_meaning[0, action_id]),
        "explanations": explanations,
        "relationships": relationships,
    }


def inspect_boundary(config: ProfilerConfig) -> BoundaryReport:
    """Replay one prefix and execute one all-action HSM catalogue call."""

    topology = Topology.standard(config.num_players)
    game_seed = config.seed + config.game_index
    initialization_started = perf_counter()
    environment = jaxmarl.make("hanabi", num_agents=config.num_players)
    _, authority_state = environment.reset(key_from_game_seed(game_seed))
    first_seat = int(jnp.argmax(authority_state.cur_player_idx))
    machine = HSM(topology)
    hsm_state = machine.initialize(_batch(authority_state))
    jax.block_until_ready(hsm_state)
    initialization = perf_counter() - initialization_started
    authority_state, hsm_state, _, selected_compilation, replay = _prepare_prefix(
        environment,
        machine,
        authority_state,
        hsm_state,
        config.preset_actions,
        runtime_key_from_game_seed(game_seed),
    )
    acting_seat, acting_roster, legal = _acting_legal(environment, authority_state)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal_mask = legal[None, :]
    profiled, catalogue_compilation, hsm_call = _compile_and_run_catalogue(
        topology, hsm_state, authority_state, action_ids, legal_mask
    )
    projection, host_projection = _project_boundary(
        config,
        topology,
        environment,
        authority_state,
        hsm_state,
        profiled,
        legal,
        first_seat,
        acting_seat,
    )
    timings = {
        "initialization": initialization,
        "selected_step_compilation": selected_compilation,
        "prefix_replay": replay,
        "catalogue_compilation": catalogue_compilation,
        "catalogue_hsm_call": hsm_call,
        "host_projection": host_projection,
        "rendering": 0.0,
    }
    return _boundary_report(
        config, topology, hsm_state, acting_seat, acting_roster, projection, timings
    )


def _project_boundary(
    config: ProfilerConfig,
    topology: Topology,
    environment: Any,
    authority_state: Any,
    hsm_state: HSMState,
    profiled: Any,
    legal: jax.Array,
    first_seat: int,
    acting_seat: int,
) -> tuple[dict[str, Any], float]:
    """Project catalogue evidence and authority facts into host report fields."""

    projection_started = perf_counter()
    names_by_seat = tuple(
        _PLAYER_NAMES[(seat - first_seat) % config.num_players]
        for seat in range(config.num_players)
    )
    roster_by_seat, players, authority_hands = _player_rows(
        environment, authority_state, names_by_seat
    )
    actions = _action_rows(
        profiled,
        legal,
        acting_seat=acting_seat,
        topology=topology,
        names_by_seat=names_by_seat,
        authority_hands=authority_hands,
    )
    rows = format_profiler_game_state(
        environment,
        authority_state,
        turn=config.turn,
        player_names=names_by_seat,
        first_seat=acting_seat,
    )
    beliefs = _beliefs(environment, authority_state, hsm_state, profiled.evidence)
    fields = {
        "player_names_by_seat": names_by_seat,
        "physical_turn_order": _physical_turn_order(names_by_seat, first_seat),
        "roster_player_by_seat": roster_by_seat,
        "players": players,
        "authority_hands": authority_hands,
        "game_state_rows": rows,
        "beliefs": beliefs,
        "actions": actions,
        "legal_action_count": int(np.asarray(legal, dtype=bool).sum()),
    }
    return fields, perf_counter() - projection_started


def _boundary_report(
    config: ProfilerConfig,
    topology: Topology,
    hsm_state: HSMState,
    acting_seat: int,
    acting_roster: int,
    projection: dict[str, Any],
    timings: dict[str, float],
) -> BoundaryReport:
    """Combine projected host fields with run metadata and measured timings."""

    return BoundaryReport(
        run_seed=config.seed,
        game_index=config.game_index,
        game_seed=config.seed + config.game_index,
        replay_boundary=config.turn,
        num_players=topology.num_players,
        hand_size=topology.hand_size,
        action_count=topology.action_count,
        turn=config.turn,
        played_actions=config.preset_actions,
        observer_seat=acting_seat,
        acting_seat=acting_seat,
        acting_roster_player=acting_roster,
        hsm_state_bytes=_state_bytes(hsm_state),
        existing_capacity_overflow=bool(hsm_state.capacity_overflow[0]),
        hsm_call_count=1,
        timings=timings,
        **projection,
    )
