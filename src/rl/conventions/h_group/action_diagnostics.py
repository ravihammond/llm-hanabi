# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Project canonical action explanations from already computed rule reasons."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import provenance
from .rule_hierarchy import RuleKind


ACTION_FACT_NAMES = (
    "known_playable", "focus_good_touch", "focus_bad_touch", "necessary_save_exception",
    "known_trash", "chop", "trash_before_chop", "direct_route", "prompt_route",
    "finesse_route", "good_touch", "good_touch_playable", "save_principle",
    "play_meaning", "five_save_meaning", "two_save_meaning", "critical_save_meaning",
    "minimum_value",
)


class ActionDiagnostics(NamedTuple):
    """Keep fixed-size explanation arrays only for explicitly inspected actions."""

    rule_follows: jax.Array
    rule_violations: jax.Array
    facts: jax.Array
    meaning_identities: jax.Array
    focus_card_ids: jax.Array
    focus_bad_touch_card_ids: jax.Array
    side_bad_touch_card_ids: jax.Array
    complete: jax.Array


def empty(shape, hand_size):
    """Allocate neutral explanation fields for requested or worker action axes.

    Args:
        shape: Leading action axes, normally [B, A] or one worker axis [B].
        hand_size: Static number of recipient slots.

    Returns:
        Empty complete diagnostics with absent stable-card references.
    """
    # Inactive actions are settled neutral facts, rather than unresolved work.
    return ActionDiagnostics(
        jnp.zeros(shape + (len(RuleKind),), jnp.bool_),
        jnp.zeros(shape + (len(RuleKind),), jnp.bool_),
        jnp.zeros(shape + (len(ACTION_FACT_NAMES),), jnp.bool_),
        jnp.zeros(shape + (5,), jnp.uint32),
        jnp.full(shape + (1,), -1, jnp.int32),
        jnp.full(shape + (1,), -1, jnp.int32),
        jnp.full(shape + (hand_size,), -1, jnp.int32),
        jnp.ones(shape, jnp.bool_))


def _columns(shape, names, values):
    """Pack named reasons into one stable public column ordering.

    Args:
        shape: Leading action or worker axes.
        names: Static ordered names or rule enums.
        values: Explicit provided reasons, with omitted columns neutral.

    Returns:
        Boolean facts on the supplied leading axes and ordered column axis.
    """
    # Missing reasons remain false; no generic heuristic supplies them.
    return jnp.stack([jnp.broadcast_to(values.get(name, False), shape)
                      for name in names], axis=-1)


def _finish(diagnostics, classification, active, incomplete=False):
    """Suppress inactive evidence and mark operationally incomplete questions.

    Args:
        diagnostics: Independent per-rule and action reasons.
        classification: Verdict and operational status from the same calculation.
        active: Publicly legal actions represented by this producer.
        incomplete: Receiver uncertainty, distinct from operational failure.

    Returns:
        Canonical diagnostic arrays with explicit consumed completeness.
    """
    # Failed calculations publish no invented proof. Neutral illegal rows still
    # have complete empty fields, matching the requested-action contract.
    complete = ~(classification.unresolved | classification.capacity_overflow)
    complete &= ~(active & incomplete)
    enabled = active & ~classification.capacity_overflow
    enabled &= ~(classification.unresolved & ~incomplete)
    return ActionDiagnostics(
        diagnostics.rule_follows & enabled[..., None],
        diagnostics.rule_violations & enabled[..., None],
        diagnostics.facts & enabled[..., None],
        jnp.where(enabled[..., None], diagnostics.meaning_identities, 0),
        jnp.where(enabled[..., None], diagnostics.focus_card_ids, -1),
        jnp.where(enabled[..., None], diagnostics.focus_bad_touch_card_ids, -1),
        jnp.where(enabled[..., None], diagnostics.side_bad_touch_card_ids, -1),
        complete)


def play(facts, classification, hand_size):
    """Expose the independent reasons already used to classify each play.

    Args:
        facts: Prepared original PlayFacts from the shared card-rule producer.
        classification: Frozen final play verdict and operational flags.
        hand_size: Static hand dimensions for empty clue references.

    Returns:
        Canonical play diagnostics without reading card identities again.
    """
    # Response reasons remain visible when another original duty vetoes a play.
    shape = facts.active.shape
    follow = {RuleKind.PLAY_RESPONSE: facts.ordinary | facts.prompt_alternative,
              RuleKind.PROMPT_RESPONSE: facts.prompt & ~facts.required,
              RuleKind.FINESSE_RESPONSE: facts.answers}
    violation = {RuleKind.PLAY_RESPONSE: ~facts.permission,
                 RuleKind.FINESSE_RESPONSE: facts.required & ~facts.answers}
    values = dict(known_playable=facts.known,
                  good_touch_playable=classification.follows & facts.good_playable)
    result = empty(shape, hand_size)._replace(
        rule_follows=_columns(shape, RuleKind, follow),
        rule_violations=_columns(shape, RuleKind, violation),
        facts=_columns(shape, ACTION_FACT_NAMES, values))
    return _finish(result, classification, facts.active, facts.incomplete)


def discard(facts, classification, available, hand_size):
    """Expose original discard ordering and its shared Early Game availability.

    Args:
        facts: Prepared original DiscardActionFacts.
        classification: Final discard verdict using the same facts.
        available: Completed permitted-alternative existence per game.
        hand_size: Static hand dimensions for empty clue references.

    Returns:
        Canonical discard diagnostics, including independent raw violations.
    """
    # A positive discard reason does not erase an Early Game or Finesse veto.
    shape = facts.active.shape
    follow = {RuleKind.DISCARD: facts.known | facts.chop}
    violation = {RuleKind.DISCARD: ~facts.priority,
                 RuleKind.EARLY_GAME: facts.early & available[:, None],
                 RuleKind.FINESSE_RESPONSE: facts.required}
    values = dict(known_trash=facts.known, chop=facts.chop,
                  trash_before_chop=facts.priority)
    result = empty(shape, hand_size)._replace(
        rule_follows=_columns(shape, RuleKind, follow),
        rule_violations=_columns(shape, RuleKind, violation),
        facts=_columns(shape, ACTION_FACT_NAMES, values))
    return _finish(result, classification, facts.active, facts.incomplete)


def _clue_stage_roles(play, words, focus):
    """Keep waiting labels supported by a surviving higher interpretation.

    Args:
        play: Original Play routes for each actual acting observer.
        words: Packed focus identities for those routes [B, L].
        focus: Original focus card IDs [B].

    Returns:
        Diagnostic stage roles with orphaned lower self-supply links omitted.
    """
    # A lower focus can share the higher reading's original response window.
    # Compare every ordered candidate, so a different window cannot sustain it.
    matching = (
        play.stage_identity_masks[:, :, :, None, None]
        == play.stage_identity_masks[:, None, None, :, :])
    matching &= jnp.all(
        play.candidate_ids[:, :, :, None, None, :]
        == play.candidate_ids[:, None, None, :, :, :], axis=-1)
    matching &= play.conditional[:, None, None, :, :]
    matching &= play.stage_roles[:, None, None, :, :] == 3
    matching &= play.alive[:, None, None, :, None]
    matching &= (
        play.identities[:, None, None, :, None]
        > play.identities[:, :, None, None, None])
    waiting = jnp.any(matching, axis=(-2, -1))

    # Preserve every stored relationship. Only its public label changes when
    # the higher reading failed and the focus supplies its own immediate rank.
    self_supply = play.conditional & (play.stage_roles == 3)
    self_supply &= play.stage_identity_masks == words[..., None]
    self_supply &= jnp.any(
        play.candidate_ids == focus[:, None, None, None], axis=-1)
    self_supply &= focus[:, None, None] >= 0
    return jnp.where(self_supply & ~waiting, 0, play.stage_roles)


def _clue_meanings(result, columns):
    """Project all compatible named alternatives before final rule precedence.

    Args:
        result: Shared bounded clue interpretation, before evidence admission.
        columns: Actual actor column in its prepared observer profile [B].

    Returns:
        Five identity words and three connection-category flags per action.
    """
    # Side Bad Touch or response priority can veto Follow while the clue still
    # has recognized meanings. Giver recognition, not final Follow, gates them.
    games = jnp.arange(columns.shape[0])
    play = jax.tree.map(lambda value: value[games, columns], result.connected.routes)
    save = jax.tree.map(lambda value: value[games, columns], result.saved.routes)
    recognized = (result.judgement.visible & result.judgement.recognized) != 0
    alive = play.alive & recognized[:, None]
    saved = save.alive & ~save.retired & recognized[:, None]
    words = jnp.uint32(1) << jnp.maximum(play.identities, 0).astype(jnp.uint32)
    save_words = jnp.uint32(1) << jnp.maximum(save.identities, 0).astype(jnp.uint32)
    slots = jnp.maximum(result.context.focus_slots[games, columns], 0)
    focus = result.context.clue.recipient_card_ids[games, slots]
    roles = _clue_stage_roles(play, words, focus)
    chained = jnp.any(roles != 0, -1)
    meanings = [provenance.union(jnp.where(alive & ~chained, words, 0), -1),
                provenance.union(jnp.where(alive & chained, words, 0), -1)]
    meanings.extend(provenance.union(jnp.where(saved & (save.kinds == kind), save_words, 0), -1)
                    for kind in (3, 4, 5))
    direct = jnp.any(alive & jnp.all(roles <= 1, -1), -1)
    prompt = jnp.any(alive & jnp.any(roles == 2, -1), -1)
    finesse = jnp.any(alive & jnp.any(roles == 3, -1), -1)
    return jnp.stack(meanings, -1), (direct, prompt, finesse)


def clue(result, hand_size):
    """Project canonical clue columns from the same local interpretation.

    Args:
        result: Shared interpretation used for classification and touch trust.
        hand_size: Static recipient hand size.

    Returns:
        Diagnostic arrays for one candidate per queued game.
    """
    # Observer columns are numerical positions; the actor remains an actual seat.
    context, touch, judge = result.context, result.touch, result.judgement
    columns = jnp.argmax(context.observer_ids == context.clue.giver[:, None], -1)
    games = jnp.arange(columns.shape[0])
    shape = columns.shape
    focus_bad = touch.focus_bad[games, columns]
    follow = {RuleKind.FOCUSED_CLUE: judge.focused_follow, RuleKind.GOOD_TOUCH: judge.good_touch,
              RuleKind.SAVE_PRINCIPLE: judge.protection}
    violation = {RuleKind.FOCUSED_CLUE: judge.focused_violation, RuleKind.FINESSE_RESPONSE: judge.required,
                 RuleKind.GOOD_TOUCH: judge.bad_touch}
    meanings, (direct, prompt, finesse) = _clue_meanings(result, columns)
    values = dict(focus_good_touch=touch.valid[games, columns] & ~focus_bad,
        focus_bad_touch=focus_bad, necessary_save_exception=judge.exception,
        direct_route=direct, prompt_route=prompt, finesse_route=finesse, good_touch=judge.good_touch,
        save_principle=judge.protection, play_meaning=(meanings[..., 0] | meanings[..., 1]) != 0,
        five_save_meaning=meanings[..., 2] != 0, two_save_meaning=meanings[..., 3] != 0,
        critical_save_meaning=meanings[..., 4] != 0, minimum_value=result.minimum_value)
    slots = jnp.maximum(context.focus_slots[games, columns], 0)
    focus = context.clue.recipient_card_ids[games, slots, None]
    sides = jnp.where(touch.side_bad_slots[games, columns], context.clue.recipient_card_ids, -1)
    diagnostic = ActionDiagnostics(_columns(shape, RuleKind, follow),
        _columns(shape, RuleKind, violation), _columns(shape, ACTION_FACT_NAMES, values),
        meanings, focus, jnp.where(focus_bad[:, None], focus, -1), sides,
        jnp.ones(shape, jnp.bool_))
    return _finish(diagnostic, result.classification, context.clue.active, judge.incomplete)


def merge(left, right):
    """Join disjoint action-kind projections without changing their rule reasons.

    Args:
        left: Diagnostics for one set of canonical action kinds.
        right: Diagnostics for a disjoint set of action kinds on the same axes.

    Returns:
        Combined diagnostics with absent references and completeness preserved.
    """
    # Boolean and identity words union; -1 references select their real partner.
    return ActionDiagnostics(left.rule_follows | right.rule_follows,
        left.rule_violations | right.rule_violations, left.facts | right.facts,
        left.meaning_identities | right.meaning_identities,
        jnp.maximum(left.focus_card_ids, right.focus_card_ids),
        jnp.maximum(left.focus_bad_touch_card_ids, right.focus_bad_touch_card_ids),
        jnp.maximum(left.side_bad_touch_card_ids, right.side_bad_touch_card_ids),
        left.complete & right.complete)
