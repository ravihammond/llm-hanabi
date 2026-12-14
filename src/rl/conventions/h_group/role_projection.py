# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read named duties from each clue without combining independent clues."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, hsm_types, provenance, record_geometry, support_lanes


class CandidateRows(NamedTuple):
    """Share original compatibility without weakening role qualification.

    Attributes:
        valid: Candidates qualified for active roles and supplier guarantees.
        positions: Current card positions for the original candidates.
        compatible: Original response membership before role qualification.
        original: Compatible enabled originals, including passed opportunities.
    """

    valid: jax.Array
    positions: jax.Array
    compatible: jax.Array
    original: jax.Array


def _original_candidates(
    routes, card_ids, readers, geometry=None, target_indices=None, *, include_original=False
):
    """Match original enabled positions against the requested reader domains.

    Args:
        routes: Original candidate IDs, enabled positions and response cursors.
        card_ids: Current stable card IDs [C].
        readers: Reader identity words per alternative and stage [L, S, C].
        geometry: Optional prepared positions and flags for this original
            record.
        target_indices: Optional current-card positions whose membership is
            requested; candidate readers still use the complete scope.
        include_original: Also return compatibility before the response cursor.

    Returns:
        Membership, response flags, positions and optionally original compatibility.
    """
    # Current hand positions locate enabled originals. A replacement never
    # inherits membership, and only the remaining window can respond now.
    ids = routes.candidate_ids
    if geometry is not None:
        ids = ids[..., : geometry.routes.positions.shape[-1]]
    # Prepared positions already locate originals. Only the generic path needs
    # every card to find them before returning the requested owner membership.
    requested = (card_ids if geometry is None or target_indices is None
                 else card_ids[target_indices])
    membership = (ids[..., None] == requested) & (ids[..., None] >= 0)
    if geometry is None:
        positions = jnp.argmax(membership, axis=-1)
        present = jnp.any(membership, axis=-1)
        position = jnp.arange(ids.shape[-1])
        enabled = ((routes.candidate_enabled[..., None] >> position) & 1) != 0
        valid = enabled & present
        if target_indices is not None:
            membership = membership[..., target_indices]
    else:
        positions = geometry.routes.positions.astype(jnp.int32)
        valid = (
            (geometry.routes.flags[..., None] >> jnp.arange(ids.shape[-1])) & 1
        ) != 0
    # Argmax always names an existing scope position, even for an absent card.
    # Avoid allocating bounds checks; the separate presence test rejects it.
    allowed = jnp.take_along_axis(
        readers, positions, -1, mode="promise_in_bounds"
    )
    valid &= (allowed & routes.stage_identity_masks[..., None]) != 0
    responding = record_geometry.response_membership(valid, routes.cursor)
    if include_original:
        return membership, responding, positions, valid
    return membership, responding, positions


def _candidate_rows(
    routes, card_ids, domains, windows, geometry=None, target_indices=None
):
    """Read compatible original candidates in their retained response order.

    Args:
        routes: One clue's bounded Play alternatives and ordered stages.
        card_ids: Current stable card IDs in this numerical scope [C].
        domains: Necessary card domains for each alternative [L, C].
        windows: Original reader domains for conditional windows [L, C].
        geometry: Optional prepared positions and flags for this original
            record.
        target_indices: Optional current-card positions whose membership is
            requested; compatibility still uses every original candidate.

    Returns:
        Membership, role validity, domains and the shared candidate packet.
    """
    # A replacement draw can never equal an original candidate ID. Conditional
    # windows read their original possibilities before local lane restrictions.
    readers = jnp.where(
        routes.conditional[..., None], windows[:, None], domains[:, None]
    )
    membership, compatible, positions, original = _original_candidates(
        routes, card_ids, readers, geometry, target_indices, include_original=True
    )
    # A conditional note still needs the whole original window. Only roles
    # require that this window has narrowed to a single responding candidate.
    one_candidate = jnp.sum(compatible, axis=-1) == 1
    valid = compatible & (~routes.conditional[..., None] | one_candidate[..., None])
    active = (routes.stage_roles != 0) & ~routes.done & ~routes.stage_retired
    valid &= active[..., None]
    candidate_domains = jnp.take_along_axis(
        domains[:, None], positions, -1, mode="promise_in_bounds"
    )
    return (membership, valid, candidate_domains,
            CandidateRows(valid, positions, compatible, original))


def _stage_words(
    routes,
    focus_id,
    card_ids,
    domains,
    windows,
    playable,
    target_indices=None,
    geometry=None,
):
    """Describe the roles and immediate replies of every original stage.

    Args:
        routes: One clue's ordered original Play requirements.
        focus_id: Original focus stable card ID.
        card_ids: Current stable card IDs [C].
        domains: Necessary card domains conditional on each alternative [L, C].
        windows: Original conditional-window reader domains [L, C].
        playable: Publicly playable identity word.
        target_indices: Optional current-card positions whose owner outputs are
            requested.
        geometry: Optional prepared positions and flags for this original
            record.

    Returns:
        Role words, readiness, first pending stages and the shared candidate rows.
    """
    # Waiting stages retain a role, but only the first pending stage can demand
    # the next response. Candidate order stays the original order from the clue.
    membership, valid, candidate_domains, candidates = _candidate_rows(
        routes, card_ids, domains, windows, geometry, target_indices
    )
    output_cards = (
        card_ids if target_indices is None else card_ids[target_indices]
    )
    active = (routes.stage_roles != 0) & ~routes.done & ~routes.stage_retired
    stage_count = active.shape[-1]
    stages = jnp.arange(stage_count)
    current = jnp.min(jnp.where(active, stages, stage_count), axis=-1)
    slots = jnp.arange(valid.shape[-1])
    first = jnp.min(jnp.where(valid, slots, valid.shape[-1]), axis=-1)
    mask = routes.stage_identity_masks[..., None]
    # Matching candidates name the same card, so they share its role. Combine
    # them before adding role channels instead of expanding both axes together.
    kind = jnp.where(
        output_cards == focus_id, 0, routes.stage_roles[..., None] - 1
    )
    role = jnp.any(membership & valid[..., None], axis=2)[..., None]
    role &= kind[..., None] == jnp.arange(6)
    role_words = provenance.union(jnp.where(role, mask[..., None], 0), 1)

    # A conditional identity alone is insufficient: the candidate's complete
    # local domain must satisfy the requested reply before readiness is granted.
    ready = valid & (slots == first[..., None])
    ready &= (stages == current[:, None])[..., None]
    ready &= (candidate_domains != 0) & ((candidate_domains & ~mask) == 0)
    responding = jnp.any(membership & ready[..., None], axis=2)[..., None]
    responding &= kind[..., None] == jnp.arange(3)
    ready_words = provenance.union(
        jnp.where(responding, (mask & playable)[..., None], 0), 1
    )
    return role_words, ready_words, current, candidates


def _save_words(saves, focus):
    """Give each Save alternative only its own named focus role.

    Args:
        saves: Stage-free original Save alternatives for one clue.
        focus: Current cards belonging to this clue's original focus [C].

    Returns:
        Save role words [S, C, 6] and empty response words [S, C, 3].
    """
    # A Save protects the original focus. It neither names a supplier nor grants
    # a response, even when a sibling Play interpretation contains a connection.
    named = saves.kinds[:, None, None] == jnp.arange(6)
    active = ~saves.retired[:, None, None] & focus[None, :, None]
    roles = jnp.where(named & active, saves.identity_masks[:, None, None], 0)
    ready = jnp.zeros(roles.shape[:-1] + (3,), jnp.uint32)
    return roles, ready


def _group_rows(
    routes,
    saves,
    focus_id,
    card_ids,
    domains,
    possible,
    windows,
    playable,
    target_indices=None,
    geometry=None,
):
    """Read original role and response words once for all local alternatives.

    Args:
        routes: One original clue's bounded Play alternatives.
        saves: Its separate stage-free Save alternatives.
        focus_id: Original focus stable card ID.
        card_ids: Current stable card IDs [C].
        domains: Play then Save domains from the common calculation [L + S, C].
        possible: Compatible original Play and Save alternatives [L + S].
        windows: Original readers in the same Play then Save order [L + S, C].
        playable: Public currently playable identity word.
        target_indices: Optional current-card positions whose owner outputs are
            requested.
        geometry: Optional prepared positions and flags for this original
            record.

    Returns:
        Role/response rows, the already-read original candidate packet, and
        each Play interpretation's first pending stage.
    """
    # A row describes only its own prescription. The consumer decides whether
    # that row establishes a shared duty or supplies a certified display witness.
    count = routes.identities.shape[0]
    row_roles, row_ready, stage, candidates = _stage_words(
        routes,
        focus_id,
        card_ids,
        domains[:count],
        windows[:count],
        playable,
        target_indices,
        geometry,
    )
    identity = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(routes.identities, 0).astype(jnp.uint32)
    )
    focus = (
        card_ids if target_indices is None else card_ids[target_indices]
    ) == focus_id
    # A departed focus keeps its original identity relationships, but no longer
    # asks another card to respond. Re-clue retirement alone does not end those
    # suppliers, so test physical presence rather than the focus-role flag.
    present = (focus_id >= 0) & jnp.any(card_ids == focus_id)
    # A possible reading retains its focus below, but its hypothetical stages
    # cannot prescribe responses or duties on other cards.
    allowed = present & routes.evidence_allowed
    row_roles = jnp.where(allowed[:, None, None], row_roles, 0)
    row_ready = jnp.where(allowed[:, None, None], row_ready, 0)
    active = possible[:count] & ~routes.retired
    focus_words = jnp.where(active[:, None] & focus[None], identity[:, None], 0)
    row_roles = row_roles.at[..., 0].set(row_roles[..., 0] | focus_words)
    row_ready = row_ready.at[..., 0].set(
        row_ready[..., 0]
        | jnp.where(
            stage[:, None] == routes.stage_roles.shape[-1], focus_words, 0
        )
    )
    save_roles, save_ready = _save_words(saves, focus)
    row_roles = jnp.concatenate((row_roles, save_roles), axis=0)
    row_ready = jnp.concatenate((row_ready, save_ready), axis=0)
    return row_roles, row_ready, candidates, stage


def _reduce_laws(row_roles, row_ready, focus, support, domains, possible):
    """Require supplier laws universally while retaining every focus meaning.

    Args:
        row_roles: Original per-alternative role words [L, C, 6].
        row_ready: Original per-alternative response words [L, C, 3].
        focus: Current cards matching this group's original focus [C].
        support: Shared pre-lane identity words [C].
        domains: Necessary local domains [L, C].
        possible: Compatible original alternative flags [L].

    Returns:
        Established role and response words, without diagnostic additions.
    """

    # Every compatible Save is also a counterexample to a supplier duty that
    # exists only in the Play alternatives. Named focus roles remain a union.
    rejected_roles = provenance.union(
        jnp.where(possible[:, None, None], domains[..., None] & ~row_roles, 0),
        0,
    )
    rejected_ready = provenance.union(
        jnp.where(possible[:, None, None], domains[..., None] & ~row_ready, 0),
        0,
    )
    roles = support[:, None] & ~rejected_roles
    ready = support[:, None] & ~rejected_ready
    focus_roles = provenance.union(
        jnp.where(possible[:, None, None], domains[..., None] & row_roles, 0), 0
    )
    roles = jnp.where(focus[:, None], focus_roles, roles)
    any_lane = jnp.any(possible)
    return jnp.where(any_lane, roles, 0), jnp.where(any_lane, ready, 0)


def _conditional_focus_waits(routes, ready, focus, possible, stage):
    """Recognize higher readings paired with an actually ready lower fallback.

    Args:
        routes: Original Play interpretations and their response progress.
        ready: Currently playable focus words for each Play interpretation.
        focus: Current cards belonging to this original held focus.
        possible: Surviving Play interpretation flags.
        stage: Already-computed first pending stage for each Play interpretation.

    Returns:
        Higher conditional-Finesse readings whose lower fallback permits play.
    """
    # The shared stage and immutable record label preserve the original pairing.
    # A finished route's end sentinel selects no stage and supplies no fallback.
    stage_count = routes.stage_roles.shape[-1]
    current = jnp.arange(stage_count) == stage[:, None]
    conditional = current & (routes.stage_roles == 3) & routes.conditional
    required = provenance.union(jnp.where(conditional, routes.stage_identity_masks, 0), -1)
    qualified = possible & ~routes.retired & routes.evidence_allowed & (required != 0)
    responding = provenance.union(jnp.where(focus[None], ready, 0), -1)
    lower = qualified & (routes.identity_masks == required) & ((responding & required) != 0)

    # Five record labels and four stages fit in one word. A keyed union avoids
    # comparing every lower reading with every higher reading or adding storage.
    labels = routes.record_ids.astype(jnp.int32)
    key = jnp.minimum(labels * stage_count + stage, 31).astype(jnp.uint32)
    bit = jnp.uint32(1) << key
    paired = provenance.union(jnp.where(lower, bit, 0), 0)
    higher = routes.identity_masks != required
    return qualified & higher & ((paired & bit) != 0)


def focus_play_facts(
    routes, saves, row_ready, focus, domains, possible, playable, stage
):
    """Separate optional waits from the existing focus readiness test.

    Args:
        routes: Original Play interpretations and their response progress.
        saves: Original Save interpretations and their role retirement.
        row_ready: Already-computed readiness for each original interpretation.
        focus: Current cards belonging to the original held focus.
        domains: Supported identity words in each local interpretation.
        possible: Surviving original interpretation flags.
        playable: Currently playable public identity word.
        stage: Already-computed first pending stage for each Play interpretation.

    Returns:
        Ready, blocking, and optional waiting words for this focus group.
    """
    # Original rows still decide readiness, including conditional windows. A
    # paired higher Finesse may wait without erasing the ready lower identity.
    no_save = jnp.zeros_like(saves.alive)
    active_play = jnp.concatenate((~routes.retired, no_save))
    pending = (routes.stage_roles == 2) & ~routes.done & ~routes.stage_retired
    ready = domains & jnp.where(active_play[:, None], row_ready[..., 0] & playable, 0)
    count = routes.identities.shape[0]
    retry = _conditional_focus_waits(
        routes, ready[:count], focus, possible[:count], stage)
    waiting = jnp.concatenate(((jnp.any(pending, -1) | retry) & ~routes.retired, no_save))
    # Split the same unready identities once into optional and blocking waits.
    unready = domains & ~ready
    optional = jnp.where(waiting[:, None], unready, 0)
    blocked = jnp.where(waiting[:, None], 0, unready)

    # Retired readings still counter readiness inside the current group. An
    # entirely superseded group contributes nothing to its replacement's facts.
    current = jnp.any(routes.alive & ~routes.retired) | jnp.any(saves.alive & ~saves.retired)
    included = possible[:, None] & focus[None] & current
    words = (provenance.union(jnp.where(included, masks, 0), 0)
             for masks in (ready, blocked, optional))
    return hsm_types.FocusPlayFacts(*words)


def _laws_from_rows(rows, focus, support, domains, possible):
    """Reduce already-read original rows without repeating candidate lookup.

    Args:
        rows: Original role and readiness arrays for the ten alternatives.
        focus: Current original focus flags.
        support: Shared supported words before selecting an alternative.
        domains: Necessary local domains for the original alternatives.
        possible: Current compatible original-alternative flags.

    Returns:
        Shared semantic roles and universally prescribed response words.
    """
    # Every compatible meaning must actually prescribe the response. A Save
    # remains a counterexample even when another meaning displays that reply.
    roles, ready = _reduce_laws(*rows, focus, support, domains, possible)
    shared_response = jnp.all(~possible[:, None, None] | (rows[1] != 0), axis=0)
    return roles, jnp.where(shared_response, ready, 0)


def group_laws(
    routes,
    saves,
    focus_id,
    card_ids,
    support,
    domains,
    possible,
    windows,
    playable,
):
    """Project this group's shared permissions from the original local rows.

    Args:
        routes: Original Play alternatives and response stages.
        saves: Original stage-free Save alternatives.
        focus_id: Original stable focus ID.
        card_ids: Current stable card IDs [C].
        support: Shared supported identity words [C].
        domains: Local Play-then-Save domains [L, C].
        possible: Compatible alternative flags [L].
        windows: Original conditional reader domains [L, C].
        playable: Publicly playable identity word.

    Returns:
        Semantic role words [C, 6] and response words [C, 3].
    """
    # Training and inspection read the same row laws; only inspection adds
    # certified witnesses without promoting those witnesses into permission.
    rows = _group_rows(
        routes, saves, focus_id, card_ids, domains, possible, windows, playable
    )
    return _laws_from_rows(
        rows[:2], card_ids == focus_id, support, domains, possible
    )


def _diagnostic_certificates(routes, card_ids, support, certified):
    """Recognize independently complete original Play supplier prescriptions.

    Args:
        routes: Original Play alternatives and their retained stage progress.
        card_ids: Current original card IDs [C].
        support: Shared support before this lane pins any identity [C].
        certified: Sufficient local certificates for Play then Save rows [L].

    Returns:
        Sufficient display-witness flags in the same alternative order.
    """
    # A certainly supplied original Play can witness an ambiguous candidate
    # stage. Conditional and blind stages need the existing local certificate.
    ids = routes.candidate_ids
    membership = (ids[..., None] == card_ids) & (ids[..., None] >= 0)
    words = provenance.union(jnp.where(membership, support, 0), -1)
    positions = jnp.arange(ids.shape[-1])
    enabled = ((routes.candidate_enabled[..., None] >> positions) & 1) != 0
    available = enabled & (positions >= routes.cursor[..., None])
    certain = available & (words != 0)
    certain &= (words & ~routes.stage_identity_masks[..., None]) == 0
    answered = routes.fulfilled_by
    discharged = routes.done & (answered >= 0)
    discharged &= jnp.any(enabled & (ids == answered[..., None]), -1)
    original_play = (routes.stage_roles == 1) & ~routes.conditional
    sufficient = (
        (routes.stage_roles == 0)
        | discharged
        | (original_play & certain.any(-1))
    )
    count = routes.identities.shape[0]
    # Independent certainty checks cannot promote an unqualified explanation.
    qualified = (certified[:count] | jnp.all(sufficient, -1))
    return certified.at[:count].set(qualified & routes.evidence_allowed)


def group_diagnostics(
    routes,
    saves,
    focus_id,
    card_ids,
    support,
    domains,
    possible,
    certified,
    windows,
    playable,
):
    """Add certified display meanings without changing semantic permissions.

    Args:
        routes: Original Play alternatives and response stages.
        saves: Separate original Save alternatives.
        focus_id: Original focus stable ID.
        card_ids: Current stable card IDs [C].
        support: Shared supported identities before local lane restrictions.
        domains: Necessary local domains [L, C].
        possible: Compatible alternative flags [L].
        certified: Existing sufficient local predicate certificates [L].
        windows: Original conditional response reader domains [L, C].
        playable: Publicly playable identity word.

    Returns:
        Diagnostic role and response words, including certified local witnesses.
    """
    # An existential witness explains a possible meaning; the shared reduction
    # still owns the stronger question of which response is actually required.
    rows = _group_rows(
        routes, saves, focus_id, card_ids, domains, possible, windows, playable
    )
    roles, ready = _reduce_laws(
        *rows[:2], card_ids == focus_id, support, domains, possible
    )
    witness = possible & _diagnostic_certificates(
        routes, card_ids, support, certified
    )
    permitted = jnp.where(witness[:, None], domains, jnp.uint32(0))
    return (
        roles | provenance.union(permitted[..., None] & rows[0], 0),
        ready | provenance.union(permitted[..., None] & rows[1], 0),
    )


def group_condition_words(
    routes, saves, focus_id, card_ids, support, domains, possible, windows, dead
):
    """Keep only later-response conditions established across a clue's lanes.

    Args:
        routes: One clue's original response windows and current progress.
        saves: Its separate alternatives, which impose no response conditions.
        focus_id: Original focus stable card ID.
        card_ids: Current stable card IDs [C].
        support: Shared supported identity words [C].
        domains: Necessary Play then Save domains [L + S, C].
        possible: Compatible Play and Save flags [L + S].
        windows: Original readers in the same Play then Save order [L + S, C].
        dead: Public permanently unusable identity word.

    Returns:
        Identity words [C, C] for each established target/blocker pair.
    """
    # Only the last compatible response depends on its nearest earlier blocker.
    # The first candidate and the focus's ordinary fallback gain no such note.
    count = routes.identities.shape[0]
    membership, valid, _ = _original_candidates(
        routes, card_ids, windows[:count, None]
    )
    positions = jnp.arange(valid.shape[-1])
    last = jnp.max(jnp.where(valid, positions, -1), axis=-1)
    previous = jnp.max(
        jnp.where(valid & (positions < last[..., None]), positions, -1), axis=-1
    )
    target = jnp.any(
        membership & (positions == last[..., None])[..., None], axis=-2
    )
    blocker = jnp.any(
        membership & (positions == previous[..., None])[..., None], axis=-2
    )
    active = (
        routes.conditional
        & ~routes.done
        & ~routes.stage_retired
        & (previous >= 0)
        & routes.evidence_allowed[:, None]
    )
    active &= (focus_id >= 0) & jnp.any(card_ids == focus_id)
    pairs = (
        target[..., :, None] & blocker[..., None, :] & active[..., None, None]
    )
    pairs &= (card_ids != focus_id)[None, None, :, None]
    words = provenance.union(
        jnp.where(pairs, routes.stage_identity_masks[..., None, None], 0), 1
    )
    empty_saves = jnp.zeros(
        (saves.identities.shape[0],) + words.shape[1:], jnp.uint32
    )
    words = jnp.concatenate((words, empty_saves), axis=0)

    # Reduce each actual target/blocker pair before asking whether any remains.
    # Merging blockers first would invent a shared condition from different rows.
    existing = jnp.any(possible[:, None, None] & (words != 0), axis=0)
    bad = provenance.union(
        jnp.where(possible[:, None, None], domains[..., None] & ~words, 0), 0
    )
    return jnp.where(existing, (support & ~dead)[:, None] & ~bad, 0)


def _condition_pairs(
    routes, focus_id, card_ids, windows, geometry=None, candidate_rows=None
):
    """Return each original stage's target, nearest blocker and identity word.

    Args:
        routes: Original Play alternatives and their unchanged response
            progress.
        focus_id: Stable ID of the original focus, or -1 for an unused record.
        card_ids: Current stable card IDs [C], with -1 for empty hand slots.
        windows: Original conditional-window words for each local alternative.
        geometry: Optional original group geometry with complete membership
            flags.
        candidate_rows: Optional original compatibility already read for roles.

    Returns:
        Current target/blocker positions and the active identity word per
        stage.
    """
    # The last compatible original waits for its nearest earlier blocker.
    original = routes.candidate_ids
    if geometry is not None:
        original = original[..., : geometry.routes.positions.shape[-1]]
    positions = jnp.arange(original.shape[-1])
    if candidate_rows is not None and geometry is not None:
        # Conditional stages share the same window readers as the role pass.
        # Keep its raw membership; singleton filtering would erase these pairs.
        current, valid = candidate_rows.positions, candidate_rows.compatible
    else:
        if geometry is None:
            lookup = support_lanes.current_positions(card_ids)
            indexed = lookup[jnp.maximum(original, 0)]
            current = jnp.maximum(indexed - 1, 0)
            enabled = ((routes.candidate_enabled[..., None] >> positions) & 1) != 0
            valid = enabled & (indexed > 0) & (original >= 0)
        else:
            current = geometry.routes.positions.astype(jnp.int32)
            valid = ((geometry.routes.flags[..., None] >> positions) & 1) != 0
        valid = record_geometry.response_membership(valid, routes.cursor)
        readers = jnp.take_along_axis(
            windows[:, None], current, -1, mode="promise_in_bounds"
        )
        valid &= (readers & routes.stage_identity_masks[..., None]) != 0
    last = jnp.max(jnp.where(valid, positions, -1), axis=-1)
    previous = jnp.max(
        jnp.where(valid & (positions < last[..., None]), positions, -1), axis=-1
    )
    target = jnp.take_along_axis(current, jnp.maximum(last, 0)[..., None], -1)[
        ..., 0
    ]
    blocker = jnp.take_along_axis(
        current, jnp.maximum(previous, 0)[..., None], -1
    )[..., 0]
    active = (
        routes.conditional
        & ~routes.done
        & ~routes.stage_retired
        & (previous >= 0)
        & routes.evidence_allowed[:, None]
    )
    active &= (focus_id >= 0) & jnp.any(card_ids == focus_id)
    active &= card_ids[target] != focus_id
    return target, blocker, jnp.where(active, routes.stage_identity_masks, 0)


def group_conditions(
    routes,
    saves,
    focus_id,
    card_ids,
    support,
    domains,
    possible,
    windows,
    dead,
    target_indices=None,
    geometry=None,
    candidate_rows=None,
):
    """Reduce complete original pairs to the compact training condition flags.

    Args:
        routes: Original Play routes and response progress.
        saves: Original stage-free Save alternatives.
        focus_id: Stable original focus ID.
        card_ids: Current stable card IDs [C].
        support: Shared supported identity words [C].
        domains: Local alternative domains [L, C].
        possible: Compatible alternative flags [L].
        windows: Original conditional response readers [L, C].
        dead: Publicly unusable identity word.
        target_indices: Optional current-card positions whose owner outputs are
            requested.
        geometry: Optional prepared positions and flags for this original
            record.
        candidate_rows: Optional original compatibility shared by the role pass.

    Returns:
        Boolean condition flags for requested targets, or all current cards
        when target_indices is None.
    """
    # Only original stage pairs can have a nonempty condition. Reduce the exact
    # same pair across all alternatives before projecting target existence.
    count = routes.identities.shape[0]
    target, blocker, stage_words = _condition_pairs(
        routes, focus_id, card_ids, windows[:count], geometry, candidate_rows
    )
    targets, blockers = target.reshape(-1), blocker.reshape(-1)
    same = (target[..., None] == targets) & (blocker[..., None] == blockers)
    words = provenance.union(jnp.where(same, stage_words[..., None], 0), 1)
    empty_saves = jnp.zeros(
        (saves.identities.shape[0], targets.shape[0]), jnp.uint32
    )
    words = jnp.concatenate((words, empty_saves), axis=0)
    existing = jnp.any(possible[:, None] & (words != 0), axis=0)
    bad = provenance.union(
        jnp.where(possible[:, None], domains[:, targets] & ~words, 0), 0
    )
    paired = jnp.where(existing, (support[targets] & ~dead) & ~bad, 0)
    requested = (
        jnp.arange(card_ids.shape[0])
        if target_indices is None
        else target_indices
    )
    return jnp.any((requested[:, None] == targets) & (paired != 0), -1)


def finish(roles, ready, support, good_touch, playable, dead):
    """Apply public retirement and independently established ordinary readiness.

    Args:
        roles: Independently combined group role words [..., 6].
        ready: Independently combined response words [..., 3].
        support: Current supported identity words [...].
        good_touch: Independent useful identity words [...].
        playable: Broadcastable public playable word.
        dead: Broadcastable permanently unusable identity word.

    Returns:
        Live role and readiness words in their original shapes.
    """
    # Public progress retires duties without erasing the identity facts that
    # produced them. An ordinary safe play can make its retained Play ready.
    roles = roles & ~dead[..., None]
    ready = ready & ~dead[..., None]
    ordinary = (support != 0) & ((support & ~playable) == 0)
    ordinary |= (good_touch != 0) & ((good_touch & ~playable) == 0)
    extra = jnp.where(ordinary, roles[..., 0] & playable, 0)
    return roles, ready.at[..., 0].set(ready[..., 0] | extra)


def _group_supplier_inputs(proof, sources, scope, visible_sources=None):
    """Prepare original qualification once before visiting the clue groups.

    Args:
        proof: Existing semantic reader dependencies.
        sources: Independent original and imported SELF source certificates.
        scope: Immutable masked scope inputs.
        visible_sources: Final supplier words and dependencies available to
            duplication, including observed Finesses and visible clue marks.

    Returns:
        Supplier qualifications, readers, and independently covered visible cards.
    """
    # The group loop gathers these existing card facts without qualifying the
    # same originals repeatedly or using a conditional lane's own identity pin.
    original = scope.raw & scope.ground
    known = duplicates._sources(
        original,
        scope.raw,
        scope.ground,
        scope.positive,
        scope.strong,
        scope.hidden,
        scope.owned,
        scope.dead,
    )
    promised = (
        scope.strong & ((scope.positive & original) != 0) & (original != 0)
    )
    promised &= (original & scope.dead) == 0
    playable = (original != 0) & ((original & ~scope.playable) == 0)
    eligible = duplicates.singleton(sources.masks)
    eligible &= (sources.masks & original) != 0
    pooled = jnp.where(eligible, sources.masks, 0)
    footprint = sources.dependencies | sources.readers
    readers = jnp.where(
        scope.owned[:, None], proof, scope.original_dependencies
    )
    readers |= footprint
    readers |= jnp.where(~scope.hidden[:, None], scope.bits, 0)
    # A visible source already eligible for duplication has spent its copy
    # outside the hidden capacity. Keep its evidence for the group to compare.
    masks, dependencies = ((pooled, sources.dependencies) if visible_sources is None
                           else visible_sources)
    covered = known | jnp.where(duplicates.singleton(masks), masks, 0)
    visible = jnp.where(scope.hidden, 0, covered & scope.ground)
    dependencies = jnp.where((known != 0)[:, None], 0, dependencies)
    return known, promised, playable, readers, pooled, footprint, visible, dependencies


def _group_readers(routes, focus, readers, scope, geometry):
    """Keep every original reader behind a group's proposed useful guarantee.

    Args:
        routes: Original Play routes with their unchanged candidate membership.
        focus: Stable ID of the clue's original focus.
        readers: Already qualified dependencies for each current card.
        scope: Current stable cards and their membership bits.
        geometry: Optional prepared original group geometry.

    Returns:
        The original supplier and focus readers plus their transitive evidence.
    """
    # Even excluded earlier attempts helped establish the remaining response.
    # Preserve their original IDs so a replacement or dependent target cannot
    # supply an apparently independent proof.
    if geometry is None:
        positions = jnp.arange(routes.candidate_ids.shape[-1])
        enabled = ((routes.candidate_enabled[..., None] >> positions) & 1) != 0
        originals = provenance.union(provenance.card_bits(jnp.where(
            enabled & (routes.stage_roles[..., None] != 0),
            routes.candidate_ids, -1,
        )), (0, 1, 2))
        originals |= provenance.card_bits(focus)
    else:
        originals = geometry.supplier_bits
    read = provenance.intersects(scope.bits, originals)
    return originals | provenance.union(jnp.where(read[:, None], readers, 0), 0)


def _fallback_prerequisites(routes, focus, active, possible, geometry, candidates,
                            visible):
    """Read ranks supplied by a surviving higher Finesse with a focus fallback.

    Args:
        routes: Original Play readings for this clue.
        focus: Original focus card ID.
        active: Live, unfinished stages with a useful singleton prerequisite.
        possible: Accepted, currently compatible Play and Save readings.
        geometry: Prepared original membership, or None for native records.
        candidates: Already gathered original stage membership and positions.
        visible: Independent visible sources usable by every target outside this proof.

    Returns:
        One word per Play reading containing its qualifying prerequisite ranks.
    """
    # A compatible unfinished stage already has a matching original supplier.
    # The identity check includes passed suppliers while its fallback is enabled.
    if geometry is None:
        fallback = record_geometry.has_enabled_focus_fallback(
            routes.candidate_ids, routes.candidate_enabled, routes.stage_roles,
            routes.conditional, focus)
    else:
        fallback = (geometry.routes.flags & record_geometry.FOCUS_FALLBACK_FLAG) != 0

    # Only a higher reading accounts for the rank through another card. The
    # lower reading already accounts for it through the focus itself.
    required = routes.stage_identity_masks
    higher = required < routes.identity_masks[:, None]
    admitted = possible[:routes.identities.shape[0]] & routes.evidence_allowed
    # If this original window can use a visible copy already credited by
    # duplication, charging the same promise to hidden capacity would spend it twice.
    supplied = (visible[candidates.positions] & required[..., None]) != 0
    covered = jnp.any(candidates.original & supplied, axis=-1)
    qualifies = active & higher & fallback & admitted[:, None] & ~covered
    return provenance.union(jnp.where(qualifies, required, 0), axis=-1)


def _group_guarantee(
    routes, saves, focus, possible, candidate_rows, qualified_inputs,
    scope, geometry=None):
    """Reduce one original group's useful identity promises without fixed donors.

    Args:
        routes: Existing five Play alternatives, with original progress flags.
        saves: Existing five stage-free Save alternatives.
        focus: Original stable focus ID.
        possible: Already-computed current ten-lane compatibility and acceptance.
        candidate_rows: Shared candidate packet retaining filtered role validity.
        qualified_inputs: Original qualifications prepared once per scope.
        scope: Current original unary, visibility and public-copy inputs.
        geometry: Optional original group geometry retaining every supplier
            reader.

    Returns:
        Common identity word and one conservative original-reader dependency pair.
    """
    # Use the existing source qualifier. A known or accepted all-live original
    # may qualify a conditioned supplier; an unknown Finesse never qualifies
    # merely because its own lane pins the desired identity.
    valid, positions = candidate_rows.valid, candidate_rows.positions
    known, promised, playable, readers, pooled, footprint, visible, dependencies = qualified_inputs
    full = jnp.uint32((1 << 25) - 1)
    focus_here = (scope.cards == focus) & (focus >= 0)
    required = routes.stage_identity_masks
    # A lane's own Fin pin carries this group's focus dependency or reader.
    # Gate the current-card pool before gathering original candidates, avoiding
    # a larger per-candidate dependency array with exactly the same proof rule.
    independent = ~provenance.intersects(footprint, provenance.card_bits(focus))
    known_candidates = (known | jnp.where(independent, pooled, 0))[positions]
    certain = (known_candidates & required[..., None]) != 0
    useful_candidates = promised[positions]
    playable_candidates = playable[positions]
    qualified = certain | useful_candidates
    qualified |= (routes.stage_roles == 1)[..., None] & playable_candidates
    qualified |= (routes.stage_roles == 2)[..., None]
    active = (routes.stage_roles != 0) & ~routes.done & ~routes.stage_retired
    active &= ~routes.retired[:, None] & duplicates.singleton(required)
    active &= focus_here.any()
    active &= (required & scope.dead) == 0
    guaranteed = active & valid.any(-1) & jnp.all(~valid | qualified, -1)
    evidence = _group_readers(routes, focus, readers, scope, geometry)
    members = provenance.intersects(scope.bits, evidence) & (scope.cards >= 0)
    all_hidden = ~jnp.any(members & ~scope.hidden)
    stages = provenance.union(jnp.where(guaranteed & all_hidden, required, 0), -1)
    # A visible proof can stand in for this group only when it is independent
    # of every outside target that would have been allowed to use the group.
    visible = jnp.where(provenance.intersects(dependencies, ~evidence), 0, visible)
    fallback = _fallback_prerequisites(
        routes, focus, active, possible, geometry, candidate_rows, visible)

    # Retired, removed and compatible Save meanings remain counterexamples.
    # A live current focus supplies only its own identity in its own lane.
    play_focus = jnp.where(
        ~routes.retired & focus_here.any(), routes.identity_masks, 0
    )
    save_focus = jnp.where(
        ~saves.retired & focus_here.any(), saves.identity_masks, 0
    )
    # Keep an unqualified lane in the universal check with no useful-copy
    # claim. Its possible focus meaning alone does not reserve a physical copy.
    play_words = jnp.where(routes.evidence_allowed, stages | fallback | play_focus, 0)
    words = jnp.concatenate((play_words, save_focus)) & ~scope.dead
    common = jax.lax.reduce(
        jnp.where(possible, words, full), full, jax.lax.bitwise_and, (0,)
    )
    common = jnp.where(possible.any(), common, jnp.uint32(0))

    # With visible readers, only the fallback's own rank may cross this
    # boundary. Every possible reading still had to account for it above.
    common &= jnp.where(all_hidden, full, provenance.union(fallback, axis=0))
    return common, evidence


def _merge_group_guarantee(previous, word, evidence):
    """Keep each identity's least-dependent proof across independent groups.

    Args:
        previous: Current common word and private dependency array [25,2].
        word: One original group's nonempty common identity guarantee.
        evidence: Original dependency pair [2], or one pair per identity [25,2].

    Returns:
        The same temporary packet after this chronological original group.
    """
    # Groups contribute independent certificates. No alternatives are multiplied.
    mask, proofs = previous
    identities = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    present = (word & identities) != 0
    cost = jax.lax.population_count(evidence).sum(-1)
    prior_cost = jax.lax.population_count(proofs).sum(-1)
    replace = present & (((mask & identities) == 0) | (cost < prior_cost))
    return mask | word, jnp.where(replace[:, None], evidence, proofs)
