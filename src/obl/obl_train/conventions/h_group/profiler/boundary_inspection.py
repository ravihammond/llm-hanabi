# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Replay real actions and build an HSM inspection report.

Use inspect_boundary to reach a point in a seeded game and check its legal
actions. The other helpers advance the game, measure the HSM call, and turn
its existing facts into player, card, and action rows for the report.
"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train import hanabi_render
from obl.obl_train.conventions.h_group import authority as authority_lib
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import profiler_evidence
from obl.obl_train.conventions.h_group import rule_hierarchy
from obl.obl_train.conventions.h_group.profiler import compilation
from obl.obl_train.conventions.h_group.profiler import configuration
from obl.obl_train.conventions.h_group.profiler import report
from obl.obl_train.conventions.h_group.profiler import runtime as runtime_lib

__all__ = ["inspect_boundary"]

_PLAYER_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily")
_COLOR_NAMES = ("Red", "Yellow", "Green", "White", "Blue")
_CARD_NOTE_LABELS = (
    (hsm_types.CardNoteKind.GROUNDED, "Grounded"),
    (hsm_types.CardNoteKind.GOOD_TOUCH, "Good Touch"),
    (hsm_types.CardNoteKind.PLAY, "Play"),
    (hsm_types.CardNoteKind.PROMPT, "Prompt"),
    (hsm_types.CardNoteKind.FINESSE, "Finesse"),
    (hsm_types.CardNoteKind.FIVE_SAVE, "5 Save"),
    (hsm_types.CardNoteKind.TWO_SAVE, "2 Save"),
    (hsm_types.CardNoteKind.CRITICAL_SAVE, "Critical Save"),
    (hsm_types.CardNoteKind.TRASH, "Trash"),
)


def batch(value: Any) -> Any:
    """Add a game dimension of size one to every state array.

    Visit each array in the given JAX tree and add a new first dimension.
    Keep the tree's structure so an unbatched game-engine state can be
    passed to an HSM call that expects a game batch.

    Args:
        value: An unbatched pytree whose leaves support array indexing.

    Returns:
        A pytree with the same structure and a leading dimension of one on
        each leaf.
    """
    return jax.tree.map(lambda item: item[None], value)


def acting_legal(environment: Any, state: Any) -> tuple[int, int, jax.Array]:
    """Find the actor's seat, roster number, and legal actions.

    Find the physical seat marked as current, then read that seat's roster
    player number. Use the corresponding game-engine agent name to fetch its
    legal moves and convert the mask to Boolean values.

    Args:
        environment: Hanabi game engine with roster-indexed agents and legal
            moves.
        state: Game-engine state without a batch dimension at the current
            boundary.

    Returns:
        A tuple (seat, roster_player, legal), containing physical Seat ID,
        roster player index, and a Boolean [actions] legality array.
    """
    seat = int(jnp.argmax(state.cur_player_idx))
    roster_player = int(state.seat_order[seat])
    legal = environment.get_legal_moves(state)[
        environment.agents[roster_player]
    ]
    return seat, roster_player, legal.astype(jnp.bool_)


def environment_actions(
    environment: Any,
    acting_roster_player: int | jax.Array,
    action_id: int | jax.Array,
) -> dict[str, jax.Array]:
    """Give the selected action to the acting roster player.

    Build the agent-name dictionary expected by the game engine. Put the
    selected action on the acting player's entry and NOOP on every other
    entry, keeping scalar or batched action shapes as given.

    Args:
        environment: Game engine exposing agent names and num_moves.
        acting_roster_player: Acting roster player index, scalar or [games]
            array.
        action_id: Selected action ID, scalar or matching [games] array.

    Returns:
        A dictionary from agent names to int32 action arrays in the
        broadcast input shape. Nonacting roster players receive the final
        NOOP action ID.
    """
    selected = jnp.asarray(action_id, dtype=jnp.int32)
    noop = jnp.asarray(environment.num_moves - 1, dtype=jnp.int32)
    return {
        agent: jnp.where(acting_roster_player == player, selected, noop)
        for player, agent in enumerate(environment.agents)
    }


def replay_prefix(
    environment: Any,
    selected_step: Callable[..., hsm_types.HSMUpdate],
    authority_state: Any,
    hsm_state: hsm_types.HSMState,
    actions: tuple[int, ...],
    rng: jax.Array,
    authority_step: Callable[..., Any] | None = None,
) -> tuple[Any, hsm_types.HSMState, jax.Array]:
    """Apply the given action history to the game and HSM.

    Reject a finished game or an illegal move before each action, then split
    the random key and step the game engine. Pass the before and after
    states to the selected HSM call, wait for its new state, and continue
    with that state. Reject any history that continues after terminal.

    Args:
        environment: Hanabi game engine used for legality and advancement.
        selected_step: Selected-action HSM operation for a size-one batch.
        authority_state: Game-engine state without a batch dimension before
            the given prefix.
        hsm_state: Matching HSM state with a leading size-one batch axis.
        actions: action IDs to apply in order.
        rng: Random key for the next game-engine step.
        authority_step: Optional compiled replacement for
            environment.step_env.

    Returns:
        A tuple (authority_state, hsm_state, rng) containing final unbatched
        authority, size-one batched convention state, and the next runtime
        key. The given state objects are not mutated.

    Raises:
        ValueError: An action is illegal or the prefix continues after
            terminal.
    """
    step = environment.step_env if authority_step is None else authority_step
    for index, action_id in enumerate(actions):
        turn = int(authority_state.turn)
        if bool(authority_state.terminal):
            raise ValueError("preset action prefix continues after terminal")
        _, acting_roster, legal = acting_legal(environment, authority_state)
        if not 0 <= action_id < environment.num_moves or not bool(
            legal[action_id]
        ):
            raise ValueError(
                f"preset action {action_id} is illegal at turn {turn}"
            )
        rng, step_key = jax.random.split(rng)
        _, after, _, done, _ = step(
            step_key,
            authority_state,
            environment_actions(environment, acting_roster, action_id),
        )
        update = selected_step(
            hsm_state,
            batch(authority_state),
            batch(after),
            jnp.asarray([action_id], dtype=jnp.int32),
            jnp.ones((1,), dtype=jnp.bool_),
            jnp.zeros((1,), dtype=jnp.bool_),
        )
        hsm_state = jax.block_until_ready(update.next_state)
        authority_state = after
        if bool(done["__all__"]) and index + 1 != len(actions):
            raise ValueError("preset action prefix continues after terminal")
    return authority_state, hsm_state, rng


def compile_and_run_catalogue(
    topology: game_topology.Topology,
    hsm_state: hsm_types.HSMState,
    authority_state: Any,
    action_ids: jax.Array,
    legal_mask: jax.Array,
    *,
    compiled: (
        Callable[..., profiler_evidence.ProfiledClassification] | None
    ) = None,
) -> tuple[
    profiler_evidence.ProfiledClassification,
    float,
    float,
    Callable[..., profiler_evidence.ProfiledClassification],
]:
    """Check the action list once and time the HSM call.

    Add the one-game batch dimension to the engine state. Compile the
    action-list evaluator if none was given, then run it and wait for the
    full result. Return the executable for reuse, with compilation and
    execution times kept separate.

    Args:
        topology: Statically compiled game layout.
        hsm_state: Current HSM state with a size-one batch axis.
        authority_state: Matching game-engine state without a batch
            dimension.
        action_ids: Complete action ID catalogue, shaped [1, actions].
        legal_mask: Authority legality with the same shape as action_ids.
        compiled: Optional cached callable compiled for these input shapes.

    Returns:
        A tuple (profiled, compilation_seconds, call_seconds, executable).
        ProfiledClassification contains classification and same-call
        evidence; compilation_seconds is zero for a given executable, and
        call_seconds includes waiting for its output. The executable can be
        reused with the same game layout, shapes, and dtypes.
    """
    authority = batch(authority_state)
    compilation_seconds = 0.0
    if compiled is None:
        started = time.perf_counter()
        compiled = compilation.compile_catalogue(
            topology, hsm_state, authority, action_ids, legal_mask
        )
        compilation_seconds = time.perf_counter() - started
    started = time.perf_counter()
    profiled = jax.block_until_ready(
        compiled(hsm_state, authority, action_ids, legal_mask)
    )
    return (
        profiled,
        compilation_seconds,
        time.perf_counter() - started,
        compiled,
    )


def state_bytes(state: hsm_types.HSMState) -> int:
    """Count the HSM array bytes used by one game.

    Read the first game in each HSM state array, multiply its item count by
    its dtype size, and add the totals. This measures stored array values;
    compiler objects and temporary calculation buffers are outside that sum.

    Args:
        state: Batched HSM state with at least one game and uniform leaf
            shapes across lanes.

    Returns:
        The summed byte size of lane zero's leaves, excluding Python
        objects, compiled executables, and temporary device allocations.
    """
    return sum(
        int(leaf[0].size * leaf.dtype.itemsize)
        for leaf in jax.tree.leaves(state)
    )


def _identity_text(mask: int) -> str:
    """Format an identity mask as a list of card names.

    Read the mask's set bits in color-then-rank order. Turn them into labels
    such as R1 and Y2 and join them with commas, giving an empty string when
    no identity bit is set.

    Args:
        mask: A 25-bit Candidate Identity Mask in color-major order.

    Returns:
        Compact labels such as R1,Y2 using R,Y,G,W,B color order and
        one-based displayed ranks; the empty mask produces an empty string.
    """
    colors = ("R", "Y", "G", "W", "B")
    identities = [
        f"{colors[index // 5]}{index % 5 + 1}"
        for index in range(hsm_types.NUM_IDENTITIES)
        if mask & (1 << index)
    ]
    return ",".join(identities)


def action_description(
    action_id: int,
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    player_names_by_seat: tuple[str, ...],
) -> str:
    """Describe an action using card slots and player names.

    Decode a discard or play into its hand slot. For a clue, decode the
    color or rank and relative recipient, translate that recipient to a
    physical seat, and look up the player's display name.

    Args:
        action_id: Discard, play, or clue action from the game layout's
            catalogue.
        acting_seat: Seat ID of the player choosing the action.
        topology: Game layout defining hand size and relative clue
            coordinates.
        player_names_by_seat: Display names indexed by physical Seat ID.

    Returns:
        A reader-facing label naming the hand slot or clue and its
        recipient.
    """
    if action_id < topology.hand_size:
        return f"Discard card {action_id}"
    if action_id < 2 * topology.hand_size:
        return f"Play card {action_id - topology.hand_size}"
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    clue_index = action_id - (
        color_start if action_id < rank_start else rank_start
    )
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
    hsm_state: hsm_types.HSMState,
    evidence: profiler_evidence.ProfilerEvidence,
) -> tuple[dict[str, Any], ...]:
    """Build the card-note rows shown in the report.

    Visit each present hand slot and read the HSM's existing note masks.
    Include Grounded even when empty, include other nonempty notes, and add
    the actual card identity only as a display label alongside the beliefs.

    Args:
        environment: Raw Hanabi environment defining players, hand size, and
            card labels.
        authority_state: Current game-engine state without a batch dimension
            supplying physical hand identities.
        hsm_state: Matching size-one batched HSM state identifying occupied
            slots.
        evidence: Same-boundary profiler evidence with per-card notes and
            Known Trash.

    Returns:
        A tuple of Python dictionaries for occupied slots in seat/slot
        order. Each contains seat, hand_slot, physical, notes, and
        known_trash; Grounded is always included and other empty notes are
        omitted.
    """
    physical_hands = authority_lib.project_physical_truth(authority_state)
    known_trash = jax.device_get(evidence.known_trash_by_card[0])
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
                if kind == hsm_types.CardNoteKind.GROUNDED
                or int(masks[int(kind)]) != 0
            )
            rows.append(
                {
                    "seat": seat,
                    "hand_slot": slot,
                    "physical": hanabi_render.format_card_identity(
                        environment, physical_hands[seat, slot]
                    ),
                    "notes": notes,
                    "known_trash": bool(known_trash[seat, slot]),
                }
            )
    return tuple(rows)


def _player_rows(
    environment: Any,
    authority_state: Any,
    names_by_seat: tuple[str, ...],
) -> tuple[
    tuple[int, ...], tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]
]:
    """Build player numbers and actual-hand rows for display.

    Read the roster number at each physical seat and pair it with the seat's
    display name. Separately read the actual hands and format each card
    identity for the report's game-state display.

    Args:
        environment: Raw Hanabi environment defining players, slots, and
            card labels.
        authority_state: Current game-engine state without a batch dimension
            with physical hands and Seat Order.
        names_by_seat: Display names indexed by physical Seat ID.

    Returns:
        A tuple (roster_by_seat, players, hands). The first item maps seats
        to roster player indices; the others contain player-coordinate rows
        and physical card rows, both ordered by seat.
    """
    roster_by_seat = tuple(
        int(authority_state.seat_order[seat])
        for seat in range(environment.num_agents)
    )
    players = tuple(
        {
            "name": names_by_seat[seat],
            "seat": seat,
            "roster_player": roster_by_seat[seat],
        }
        for seat in range(environment.num_agents)
    )
    physical_hands = authority_lib.project_physical_truth(authority_state)
    hands = tuple(
        {
            "player_name": names_by_seat[seat],
            "seat": seat,
            "cards": tuple(
                {
                    "hand_slot": slot,
                    "physical_identity": hanabi_render.format_card_identity(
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
    """List player names in turn order from the starting seat.

    Walk the physical seats from first_seat, wrapping around the player
    count. Return the corresponding names so the report shows turn order
    independently of the roster numbering.

    Args:
        names_by_seat: Display names indexed by physical Seat ID.
        first_seat: Physical Seat ID that should start the returned order.

    Returns:
        A tuple containing every name exactly once, wrapping at the final
        seat.
    """
    return tuple(
        names_by_seat[seat]
        for seat in hanabi_render.iter_seats(len(names_by_seat), first_seat)
    )


def _status(label: str, established: bool | None) -> dict[str, Any]:
    """Pair a fact label with its optional Boolean status.

    Build a new dictionary containing label and established. The text
    renderer later turns true, false, or None into the appropriate marker;
    this helper keeps the value as given.

    Args:
        label: Human-readable fact name.
        established: True or false for a resolved fact, or None for an
            unspecified status.

    Returns:
        A Python dictionary with label and established keys.
    """
    return {"label": label, "established": established}


def _discard_explanations(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
) -> tuple[dict[str, Any], ...]:
    """Build the recorded checks for a discard.

    Read whether the target is known Trash or Chop, whether it respects
    Trash Before Chop, and whether Early Game blocks it. Add the existing
    Finesse and Save availability flags as separate informational facts.

    Args:
        action_id: Canonical discard ID indexing the full action catalogue.
        evidence: Size-one-batch profiler evidence for that catalogue.

    Returns:
        A tuple of Target, Checks, and Blocked rows. Each row contains
        heading and facts; Finesse and Save availability are informational
        facts.
    """
    return (
        {
            "heading": "Target",
            "facts": (
                _status(
                    "Known trash", bool(evidence.known_trash[0, action_id])
                ),
                _status("Chop", bool(evidence.chop[0, action_id])),
            ),
        },
        {
            "heading": "Checks",
            "facts": (
                _status(
                    "Trash before chop",
                    bool(evidence.trash_before_chop[0, action_id]),
                ),
                _status(
                    "Early game",
                    bool(evidence.early_game_blocked[0, action_id]),
                ),
            ),
        },
        {
            "heading": "Blocked",
            "facts": (
                _status("Finesse", bool(evidence.finesse_available[0])),
                _status("Save", bool(evidence.save_available[0])),
            ),
        },
    )


def _play_explanation(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    acting_seat: int,
    hand_size: int,
) -> dict[str, Any]:
    """Build the recorded reasons for a play.

    Convert the action ID to a hand slot and read that card's ready Play,
    Prompt, and Finesse masks. Add the recorded Good Touch play flag and
    return these statuses under the Meaning heading.

    Args:
        action_id: Canonical play ID in [hand_size, 2 * hand_size).
        evidence: Size-one-batch profiler evidence for the complete
            catalogue.
        acting_seat: Physical Seat ID of the actor whose card is played.
        hand_size: Fixed number of hand slots in this game layout.

    Returns:
        A Meaning row with Direct, Prompt, Finesse, and Good Touch status
        facts.
    """
    slot = action_id - hand_size
    ready = evidence.ready_masks[0, acting_seat, slot]
    facts = (
        _status("Direct", bool(ready[0])),
        _status("Prompt", bool(ready[1])),
        _status("Finesse", bool(ready[2])),
        _status("Good Touch", bool(evidence.good_touch_playable[0, action_id])),
    )
    return {"heading": "Meaning", "facts": facts}


def _action_explanations(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    rule_follows: tuple[bool, ...],
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Choose the explanation builder for this action.

    Use the action ID range to choose discard, play, or clue explanations.
    Discards and plays have no clue-connection rows; clues return those rows
    separately as well as including them in their explanation.

    Args:
        action_id: Non-NOOP action ID in the complete catalogue.
        evidence: Size-one-batch evidence from the same catalogue
            evaluation.
        rule_follows: This action's Boolean Follow facts in RuleKind order.
        acting_seat: Physical Seat ID of the actor.
        topology: Hand size and relative clue-recipient layout.
        authority_hands: Physical-hand display rows from _player_rows,
            indexed by seat.

    Returns:
        A tuple (explanations, relationships) of Python row tuples.
        Relationships contain Direct, Prompt, and Finesse clue facts; plays
        and discards return an empty relationships tuple.
    """
    if action_id < topology.hand_size:
        return (
            _discard_explanations(action_id, evidence),
            (),
        )
    if action_id < 2 * topology.hand_size:
        return (
            (
                _play_explanation(
                    action_id, evidence, acting_seat, topology.hand_size
                ),
            ),
            (),
        )
    return _clue_explanations(
        action_id,
        evidence,
        rule_follows,
        acting_seat,
        topology,
        authority_hands,
    )


def _clue_focus(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    acting_seat: int,
    topology: game_topology.Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> dict[str, str]:
    """Label a clue's focus card in the displayed hand.

    Decode the clue's relative recipient and find that player's physical
    seat. Use the recorded focus slot to look up the actual card label in
    the display data, then combine its slot and label.

    Args:
        action_id: Legal color or rank clue ID with a valid kept focus slot.
        evidence: Size-one-batch evidence containing that action's
            focus_slot.
        acting_seat: Physical Seat ID of the clue giver.
        topology: Fixed game layout used to decode the clue recipient.
        authority_hands: Physical-hand display rows indexed by recipient
            seat and slot.

    Returns:
        A label dictionary naming the focus slot and its physical card
        identity. The overlay is used only for presentation.
    """
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    base = color_start if action_id < rank_start else rank_start
    recipient = (
        acting_seat + (action_id - base) // 5 + 1
    ) % topology.num_players
    focus_slot = int(evidence.focus_slot[0, action_id])
    physical = authority_hands[recipient]["cards"][focus_slot][
        "physical_identity"
    ]
    return {"label": f"Card {focus_slot} ({physical})"}


def _clue_checks(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    rule_follows: tuple[bool, ...],
) -> tuple[dict[str, Any], ...]:
    """Build the three recorded clue-check statuses.

    Read the Good Touch and Save Principle Follow bits for this action. Add
    the separately recorded Minimum Value bit and return all three labels in
    the order used by the report.

    Args:
        action_id: Canonical clue ID in the complete catalogue.
        evidence: Size-one-batch evidence containing Minimum Value for the
            clue.
        rule_follows: This action's Boolean Follow facts in RuleKind order.

    Returns:
        A tuple of labeled status dictionaries in Good Touch, Save
        Principle, and Minimum Value order.
    """
    return (
        _status(
            "Good Touch",
            rule_follows[int(rule_hierarchy.RuleKind.GOOD_TOUCH)],
        ),
        _status(
            "Save Principle",
            rule_follows[int(rule_hierarchy.RuleKind.SAVE_PRINCIPLE)],
        ),
        _status("Minimum Value", bool(evidence.minimum_value[0, action_id])),
    )


def _clue_explanations(
    action_id: int,
    evidence: profiler_evidence.ProfilerEvidence,
    rule_follows: tuple[bool, ...],
    acting_seat: int,
    topology: game_topology.Topology,
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Build a clue's focus, meanings, connections, and checks.

    Read the saved Direct, Prompt, and Finesse connection flags and the Play
    and Save meanings. Group them with the focus label and principle checks,
    and also return the connection facts as their own tuple.

    Args:
        action_id: Legal action ID for a color or rank clue.
        evidence: Size-one-batch evidence from the same catalogue
            evaluation.
        rule_follows: This action's Boolean Follow facts in RuleKind order.
        acting_seat: Physical Seat ID of the clue giver.
        topology: Fixed game layout used to decode the clue recipient.
        authority_hands: Physical-hand display rows indexed by seat.

    Returns:
        A tuple (explanations, relationships). Explanations contain Focus,
        Meaning, Play via, and Checks rows; relationships are the same
        Direct, Prompt, and Finesse facts included in Play via.
    """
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
            "facts": _clue_checks(action_id, evidence, rule_follows),
        },
    )
    return explanations, relationships


def _action_rows(
    profiled: profiler_evidence.ProfiledClassification,
    legal: jax.Array,
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    names_by_seat: tuple[str, ...],
    authority_hands: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    """Build report rows for the legal non-NOOP actions.

    Read the classification and explanation arrays into Python values, then
    visit discards, plays, and clues grouped by recipient. Skip illegal
    actions and build a Python row for each remaining action from the facts
    already calculated.

    Args:
        profiled: Complete-catalogue classification and evidence with a
            size-one batch.
        legal: Boolean game-engine legality shaped [actions], without a game
            axis.
        acting_seat: Physical Seat ID of the current actor.
        topology: Fixed hand and action counts.
        names_by_seat: Display names indexed by physical Seat ID.
        authority_hands: Physical-hand display rows indexed by seat.

    Returns:
        A tuple of legal non-NOOP action dictionaries: discards first, then
        plays, then color and rank clues grouped by relative recipient. The
        existing calculation is copied into Python values without checking
        the actions again.
    """
    result = jax.device_get(profiled.result)
    evidence = jax.device_get(profiled.evidence)
    legal_host = np.asarray(legal, dtype=bool)
    rows = []
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    action_ids = [*range(color_start)]
    for recipient in range(topology.num_players - 1):
        action_ids.extend(
            range(
                color_start + 5 * recipient, color_start + 5 * (recipient + 1)
            )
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


def _action_evidence(
    evidence: profiler_evidence.ProfilerEvidence, action_id: int
) -> dict[str, bool]:
    """Copy one action's saved flags into Python booleans.

    Read the listed overflow, discard, clue, and meaning fields at this
    action ID. Keep the field names as dictionary keys so the JSON report
    exposes the same facts used by its text explanations.

    Args:
        evidence: Size-one-batch evidence with complete-catalogue action
            axes.
        action_id: action ID indexing the evidence.

    Returns:
        A dictionary of discard, clue, overflow, and Minimum Value facts for
        the selected action, suitable for the structured Python report.
    """
    return {
        field: bool(getattr(evidence, field)[0, action_id])
        for field in (
            "capacity_overflow",
            "known_trash",
            "chop",
            "trash_before_chop",
            "early_game_blocked",
            "direct_route",
            "prompt_route",
            "finesse_route",
            "good_touch",
            "save_principle",
            "play_meaning",
            "five_save_meaning",
            "two_save_meaning",
            "critical_save_meaning",
            "minimum_value",
        )
    }


def _action_row(
    action_id: int,
    result: hsm_types.HSMClassification,
    evidence: profiler_evidence.ProfilerEvidence,
    *,
    acting_seat: int,
    topology: game_topology.Topology,
    names_by_seat: tuple[str, ...],
    authority_hands: tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    """Build one action's complete report row.

    Read the final Follow and Violation flags, per-rule flags, and focus
    coordinates. Add the action description, saved evidence, and formatted
    explanation groups to one dictionary for the legal-action list.

    Args:
        action_id: Legal non-NOOP action ID in the catalogue.
        result: Host classification arrays shaped [1, actions].
        evidence: Matching profiler facts in Python values from the same
            evaluation.
        acting_seat: Physical Seat ID of the current actor.
        topology: Hand size and relative clue-recipient layout.
        names_by_seat: Display names indexed by physical Seat ID.
        authority_hands: Physical-hand display rows indexed by seat.

    Returns:
        A Python dictionary containing the action description,
        classification, rule facts, focus coordinates, explanations, and
        relationship facts.
    """
    rule_follows = tuple(map(bool, evidence.rule_follows[0, action_id]))
    rule_violations = tuple(map(bool, evidence.rule_violations[0, action_id]))
    explanations, relationships = _action_explanations(
        action_id,
        evidence,
        rule_follows,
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
        **_action_evidence(evidence, action_id),
        "rule_follows": rule_follows,
        "rule_violations": rule_violations,
        "focus_card_id": int(evidence.focus_card_id[0, action_id]),
        "focus_slot": int(evidence.focus_slot[0, action_id]),
        "explanations": explanations,
        "relationships": relationships,
    }


def inspect_boundary(
    config: configuration.ProfilerConfig,
) -> report.BoundaryReport:
    """Replay the configured actions and inspect the resulting game.

    Create a runtime from the requested seed and player count. Advance it
    through every preset action, then inspect the resulting state once and
    return that report.

    Args:
        config: Profiler configuration supplying the initial Game Seed,
            topology, and preset_actions. The full prefix determines the
            actual inspected turn.

    Returns:
        A BoundaryReport from one catalogue evaluation after real authority
        and HSM advancement through the prefix.

    Raises:
        ValueError: The topology is unsupported, a prefix action is illegal,
            or the prefix continues after terminal.
    """
    runtime = runtime_lib.BoundaryRuntime(config)
    for action_id in config.preset_actions:
        runtime.advance(action_id)
    return runtime.inspect()


def project_boundary(
    config: configuration.ProfilerConfig,
    topology: game_topology.Topology,
    environment: Any,
    authority_state: Any,
    hsm_state: hsm_types.HSMState,
    profiled: profiler_evidence.ProfiledClassification,
    legal: jax.Array,
    first_seat: int,
    acting_seat: int,
) -> tuple[dict[str, Any], float]:
    """Build the display fields and time that work.

    Assign names from the starting seat, then build the player, actual-hand,
    legal-action, game-state, and card-note rows. Collect those Python
    values into a dictionary and return it with the elapsed formatting time.

    Args:
        config: Current boundary metadata.
        topology: Statically compiled game layout.
        environment: Hanabi game engine used to format public game facts.
        authority_state: Current game-engine state without a batch
            dimension.
        hsm_state: Matching HSM state with a size-one batch axis.
        profiled: Classification and evidence from the single catalogue
            call.
        legal: Unbatched game-engine legality for the acting player.
        first_seat: Seat ID of the reset starter, anchoring display names.
        acting_seat: Seat ID of the current player.

    Returns:
        A tuple (fields, seconds) containing the host field dictionary
        accepted by boundary_report and the measured projection duration.
    """
    projection_started = time.perf_counter()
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
    rows = hanabi_render.format_profiler_game_state(
        environment,
        authority_state,
        turn=config.turn,
        player_names=names_by_seat,
        first_seat=acting_seat,
    )
    beliefs = _beliefs(
        environment, authority_state, hsm_state, profiled.evidence
    )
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
    return fields, time.perf_counter() - projection_started


def boundary_report(
    config: configuration.ProfilerConfig,
    topology: game_topology.Topology,
    hsm_state: hsm_types.HSMState,
    acting_seat: int,
    acting_roster: int,
    projection: dict[str, Any],
    timings: dict[str, float],
) -> report.BoundaryReport:
    """Combine display fields with game details and timings.

    Read the configured seed, action history, actor, and game layout into a
    BoundaryReport. Add the HSM state size, stored overflow flag, and
    one-call count, then attach the given display fields and timing values.

    Args:
        config: Initial layout and inspected action-prefix metadata.
        topology: Statically compiled game layout.
        hsm_state: Inspected HSM state with a size-one batch axis.
        acting_seat: Seat ID of the current player.
        acting_roster: Corresponding roster player coordinate.
        projection: Host fields returned by project_boundary.
        timings: Durations in seconds for completed profiling stages.

    Returns:
        The complete boundary report, including capacity and work counters.
    """
    return report.BoundaryReport(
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
        hsm_state_bytes=state_bytes(hsm_state),
        existing_capacity_overflow=bool(hsm_state.capacity_overflow[0]),
        hsm_call_count=1,
        timings=timings,
        **projection,
    )
