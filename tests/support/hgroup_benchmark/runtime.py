"""Drive the public tracker with genuine environment states and public actions."""

from functools import partial
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np

from rl.game import game_seed
from rl.game.authority_state import normalize_authority
from rl.conventions.h_group import HSM, game_topology, profiler_evidence


class Operations(NamedTuple):
    """Hold the same public operation signatures for cold and warmed runs."""

    initialize: object
    selected: object
    inspection: object
    directory: Path


def operations():
    """Prepare the canonical tracker's public operations.

    Returns:
        Uncalled jitted public initialization, selected update and inspection.

    """
    # Measurements and production import exactly the same tracker owner.
    topology = game_topology.Topology.standard(5)
    machine = HSM(topology)
    inspect = partial(profiler_evidence.evaluate_catalogue_profiled, topology=topology)
    return Operations(jax.jit(machine.initialize), jax.jit(machine.step_selected),
                      jax.jit(inspect), Path(profiler_evidence.__file__).parent)


def batch_authority(authority):
    """Add the public HSM game axis to an already normalized real authority.

    Args:
        authority: One typed unbatched JAXMARL authority.

    Returns:
        The same state with a leading singleton game dimension.
    """
    # This adapter reshapes public inputs; it never constructs card knowledge.
    return jax.tree.map(lambda value: value[None], authority)


def public_histories():
    """Read only seeds and public selected IDs, then append fixed terminal moves.

    Returns:
        Three dictionaries with seed, action tuple and protected-prefix length.
    """
    # Recorded snapshots, decks and semantic answers never enter the tracker.
    directory = Path(__file__).resolve().parents[2] / "src/rl/hgroup_verifier/approved/games"
    histories = []
    for seed, extension in enumerate((4, 4, 0)):
        matches = list(directory.glob(f"{seed}-5-*.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one public history for seed {seed}, found {len(matches)}")
        actions = tuple(int(action) for action in json.loads(matches[0].read_text())["actions"])
        histories.append(dict(seed=seed, actions=actions + (extension,), protected=len(actions)))
    if sum(len(history["actions"]) for history in histories) != 154:
        raise ValueError("The required three complete public histories must contain 154 moves.")
    return histories


class AuthorityDriver:
    """Advance JAXMARL alone, retaining its canonical seat-to-roster mapping."""

    def __init__(self, seed=0):
        """Create reusable physical operations and reset one seeded game.

        Args:
            seed: Public environment seed.
        """
        # One environment executable is shared by all games in this measurement.
        self.environment = jaxmarl.make("hanabi", num_agents=5)
        self.step = jax.jit(self.environment.step_env)
        self.reset(seed)

    def reset(self, seed):
        """Start a new physical game without recompiling topology.

        Args:
            seed: Public seed used by the unchanged environment reset.
        """
        # The environment creates the deck; no recorded card layout is supplied.
        _, state = self.environment.reset(game_seed.key_from_game_seed(seed))
        self.authority = normalize_authority(state)
        self.rng = game_seed.runtime_key_from_game_seed(seed)

    def actor_roster(self):
        """Resolve the current physical seat to its action-dictionary player.

        Returns:
            Acting roster index, respecting the environment seat permutation.
        """
        # Seat order remains an environment fact rather than a fixed identity map.
        actor = int(np.argmax(self.authority.cur_player_idx))
        return int(self.authority.seat_order[actor])

    def legal_mask(self):
        """Read the actual actor's canonical legality from the real environment.

        Returns:
            Boolean canonical action legality for the current actor.
        """
        # The HSM never substitutes convention approval for physical legality.
        roster = self.actor_roster()
        legal = self.environment.get_legal_moves(self.authority)
        return legal[self.environment.agents[roster]].astype(jnp.bool_)

    def advance(self, action):
        """Advance one legal public action with NOOP for all nonacting players.

        Args:
            action: Public canonical selected action ID.

        Returns:
            Real normalized next authority, without automatic environment reset.
        """
        # Reject invalid benchmark trajectories before they can contaminate timing.
        if bool(self.authority.terminal) or not bool(self.legal_mask()[action]):
            raise ValueError(f"Illegal benchmark action {action}")
        roster = self.actor_roster()
        noop = self.environment.num_moves - 1
        actions = {agent: jnp.asarray(action if index == roster else noop, jnp.int32)
                   for index, agent in enumerate(self.environment.agents)}
        self.rng, key = jax.random.split(self.rng)
        _, next_state, _, _, _ = self.step(key, self.authority, actions)
        self.authority = normalize_authority(next_state)
        jax.block_until_ready(self.authority)
        return self.authority


class JaxRuntime:
    """Time complete public selected updates through the next prepared boundary."""

    def __init__(self, executable, driver=None):
        """Bind already compiled public operations to one real environment.

        Args:
            executable: Public compiled operations, reused across all seeds.
            driver: Optional already prepared physical environment.
        """
        # The only persistent semantic state is the public HSM return value.
        self.executable = executable
        self.driver = driver or AuthorityDriver()
        self.legal = jnp.asarray([True])
        self.reset_mask = jnp.asarray([False])
        self.reset(0)

    def reset(self, seed):
        """Initialize a fresh tracker from the real seeded authority.

        Args:
            seed: Public seed for the next independently replayed game.
        """
        # Initialization sits outside per-turn timing.
        self.driver.reset(seed)
        self.before = batch_authority(self.driver.authority)
        self.state = jax.block_until_ready(self.executable.initialize(self.before))

    def advance(self, action):
        """Include environment advancement and all observer updates in one turn.

        Args:
            action: Public canonical selected action.

        Returns:
            Synchronous HSMUpdate with original verdict and next ready state.
        """
        # Authority before/after are actual environment transitions.
        after = batch_authority(self.driver.advance(action))
        result = self.executable.selected(self.state, self.before, after,
            jnp.asarray([action], jnp.int32), self.legal, self.reset_mask)
        jax.block_until_ready(result)
        self.state, self.before = result.next_state, after
        return result
