# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep counterfactual interpretations until real public clues disprove them."""

import gc
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import batching
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import variant_retention
from tests.src.rl.conventions.h_group import test_actor_raw_family as actor_cases


class _RetentionGrounding(NamedTuple):
    """Supply the original card support and public premises consumed by retention.

    Attributes:
        program: Original bank, physical cards and public unusable identities.
        observer_domains: Complete original SELF support on semantic coordinates.
    """

    program: hsm_types.GroundingProgram
    observer_domains: jax.Array


class _RetentionViews(NamedTuple):
    """Provide the original classification fields read by the retention boundary.

    Attributes:
        variant_live: Original SELF interpretations with complete witnesses.
        capacity_overflow: Original incomplete interpretation flags.
        subject_player: Acting seat for each original observer interpretation.
        public_fireworks: Original public played heights by observer.
        public_discards: Original discarded-copy counts by observer.
        grounding: Original supported identities and exact physical premises.
    """

    variant_live: jax.Array
    capacity_overflow: jax.Array
    subject_player: jax.Array
    public_fireworks: jax.Array
    public_discards: jax.Array
    grounding: _RetentionGrounding


class _RetentionWork(NamedTuple):
    """Keep the consumed classification data on its original game/observer axes.

    Attributes:
        views: Original complete or explicitly incomplete interpretation data.
    """

    views: _RetentionViews

    @property
    def shape(self):
        """Read the static shape of this single-action classification.

        Returns:
            Original game count, one action, and the supplied observer count.
        """
        # Shape metadata follows the arrays through the canonical game map.
        games, variants = self.views.variant_live.shape
        return games, 1, variants


def _original_work(state, transition, physical):
    """Record independently known SELF witnesses before either real clue.

    Args:
        state: Original controlled grammar with Alice's dormant fourth row.
        transition: Real clue events retaining the original literal knowledge.
        physical: Original physical hand identities for both games.

    Returns:
        The component's original classification inputs without performing a
        complete action classification or replacing the retention calculation.
    """
    # Bob holds the only R5. Alice's Y5 row is live, while her R5 row is dormant.
    live = jnp.asarray([[True, True, True, False]] * 2)
    owners = state.variant_outer[:, :4].astype(jnp.int32)
    domains = transition.prior_owner_identity_masks[jnp.arange(2)[:, None], owners]
    domains &= state.variant_guard_masks[:, :4]
    domains = jnp.where(live[..., None], domains, jnp.uint32(0))
    grounding = _RetentionGrounding(
        hsm_types.GroundingProgram(state, physical, jnp.zeros((2,), jnp.uint32)),
        jnp.concatenate((domains, jnp.zeros_like(domains)), axis=-1),
    )
    # These clues change no public stack or discard count; the original board
    # is empty. Every current observer inspects Cathy's real action.
    return _RetentionWork(_RetentionViews(
        live, jnp.zeros_like(live), jnp.full((2, 4), 2, jnp.int32),
        jnp.zeros((2, 4, 5), jnp.int8), jnp.zeros((2, 4, 25), jnp.int8), grounding,
    ))


def _retention_inputs(environment, topology, before, state):
    """Advance actual Yellow and Red clues against the same original grammar.

    Args:
        environment: Real fixed-seat three-player Hanabi engine.
        topology: Matching static game dimensions.
        before: Complete original engine boundary with controlled literal knowledge.
        state: Original meanings including Alice's dormant R5 interpretation.

    Returns:
        Original banks, consumed classification data, real public transitions
        and the engine's independent legality flags for the selected clues.
    """
    # An independently known Cathy's R1 belongs to the dormant interpretation.
    # Pruning that interpretation must remove its membership as well as its guard.
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 2, 0],
        identity_mask=jnp.asarray([1], jnp.uint32), variant_bits=jnp.asarray([8], jnp.uint32),
        requires_useful_copy=False,
    )
    state, before = jax.tree.map(lambda value: jnp.concatenate((value, value)), (state, before))
    selected = jnp.asarray([16, 15], jnp.int32)
    # Cathy names Yellow to Bob in game zero and Red to Bob in game one.
    legal = jax.vmap(environment.get_legal_moves)(before)['agent_2'][jnp.arange(2), selected]
    actions = {f'agent_{seat}': selected if seat == 2 else jnp.full((2,), topology.noop_action_id)
               for seat in range(3)}
    _, after, _, _, _ = jax.vmap(environment.step_env)(
        jax.random.split(jax.random.PRNGKey(7), 2), before, actions,
    )
    transition = authority_lib.project_public_transition(
        state, before, after, selected, legal.astype(jnp.bool_), topology,
    )
    physical = identity_masks.pack_membership(
        before.player_hands.reshape(state.hand_card_ids.shape + (25,)) != 0,
    )
    return state, _original_work(state, transition, physical), transition, legal


def _check_retention(result, original):
    """Require the known clue difference across every persistent output field.

    Args:
        result: Banks returned by the real public retention operation.
        original: Original controlled grammar before the real public clues.
    """
    # Yellow does not distinguish R5 from B5 in Bob's hand. Red proves R5,
    # leaving no physical copy for Alice's R5 interpretation in any owner frame.
    expected = original.replace(
        variant_outer=original.variant_outer.at[1, 3].set(-1),
        variant_guard_masks=original.variant_guard_masks.at[1, 3].set(0),
        good_touch_variant_bits=original.good_touch_variant_bits.at[1].set(0),
    )
    for observed, wanted in zip(jax.tree.leaves(result), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(observed, wanted)


@pytest.mark.jax
def test_real_clues_keep_counterfactual_views_until_every_owner_disproves_them():
    """Keep independent original meanings and preserve incomplete-proof baselines."""
    environment = jaxmarl.make('hanabi', num_agents=3, shuffle_player_order=False)
    machine, before, original = actor_cases._raw_actor_family_boundary()
    state, work, transition, legal = jax.jit(lambda boundary, bank: _retention_inputs(
        environment, machine.topology, boundary, bank,
    ))(before, original)
    np.testing.assert_array_equal(legal, True)
    np.testing.assert_array_equal(transition.owner_identity_masks[:, 1, 0], [(1 << 4) | (1 << 24), 1 << 4])
    np.testing.assert_array_equal(transition.next_hand_card_ids, state.hand_card_ids)
    assert int(jnp.count_nonzero(state.good_touch_variant_bits[0])) == 1
    assert int(jnp.bitwise_or.reduce(state.good_touch_variant_bits[0])) == 8

    # The real transition is ready; its setup executable is no longer needed.
    # Release that cache before tracing the separate retention calculation.
    jax.clear_caches()
    gc.collect()
    lowered = jax.jit(lambda *values: batching.map_games(
        variant_retention.retain_possible_variants, *values,
    )).lower(state, work, transition)
    # Release disposable setup and tracing data before compiling this same public
    # operation. Its actual bank dimensions, inputs and answer checks are retained.
    jax.clear_caches()
    gc.collect()
    operation = lowered.compile()
    result = jax.block_until_ready(operation(state, work, transition))
    _check_retention(result, state)

    reverse = operation(*jax.tree.map(lambda value: value[::-1], (state, work, transition)))
    for observed, original in zip(jax.tree.leaves(reverse), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(observed, original[::-1])

    # An incomplete old observer proof cannot authorize deletion or introduce
    # sticky game overflow. The other game's completed result stays independent.
    incomplete = work._replace(views=work.views._replace(
        capacity_overflow=work.views.capacity_overflow.at[1, 3].set(True),
    ))
    retained = jax.block_until_ready(operation(state, incomplete, transition))
    for observed, original in zip(jax.tree.leaves(retained), jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(observed, original)
