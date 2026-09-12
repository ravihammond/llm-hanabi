# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep a profiler game open for repeated actions and inspections.

Create BoundaryRuntime for a Game Seed, call advance for each real action,
and call inspect to get the current report. The object keeps its compiled
HSM calls for reuse; warmup prepares those calls ahead of time.
"""

from collections.abc import Callable
import dataclasses
import time

import jax
import jax.numpy as jnp
import jaxmarl

from llm_hanabi import game_seed
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import profiler_evidence
from obl.obl_train.conventions.h_group import semantic_model
from obl.obl_train.conventions.h_group.profiler import boundary_inspection
from obl.obl_train.conventions.h_group.profiler import compilation
from obl.obl_train.conventions.h_group.profiler import configuration
from obl.obl_train.conventions.h_group.profiler import report


class BoundaryRuntime:
    """Keep one profiler game, its HSM state, and its compiled calls.

    Keep the current game state, random key, and played actions on the
    instance. Advancing changes that stored state; inspecting reads it and
    moves the pending setup timings into the next report.

    Attributes:
        config: Seed, player count, and other initial profiler settings.
        topology: Fixed player, hand, and action counts.
        environment: Hanabi game engine for this player count.
        authority: Current game-engine state without a batch dimension.
        first_seat: Starting seat, used to assign display names.
        machine: The same HSM used by training.
        state: Current HSM state with a game dimension of size one.
        rng: Random key for the next game-engine step.
        played_actions: All real action IDs already applied to this game.
        action_ids: Complete action list shaped [1, actions].
    """

    def __init__(self, config: configuration.ProfilerConfig) -> None:
        """Create the game and HSM state before any actions.

        Build the game layout, reset the game engine with seed + game_index,
        and initialize the HSM from that deal. Save the starting seat and
        next random key, record setup time, and leave the reusable calls
        uncompiled.

        Args:
            config: Initial settings. The Game Seed is seed + game_index;
                the player count selects the standard layout. Construction
                does not replay config.preset_actions.

        Raises:
            ValueError: The player count is unsupported by standard Hanabi.
        """
        started = time.perf_counter()
        self.config = config
        self.topology = game_topology.Topology.standard(config.num_players)
        self.environment = jaxmarl.make("hanabi", num_agents=config.num_players)
        seed = config.seed + config.game_index
        _, self.authority = self.environment.reset(
            game_seed.key_from_game_seed(seed)
        )
        self.first_seat = int(jnp.argmax(self.authority.cur_player_idx))
        self.machine = semantic_model.HSM(self.topology)
        self.state = jax.block_until_ready(
            self.machine.initialize(boundary_inspection.batch(self.authority))
        )
        self.rng = game_seed.runtime_key_from_game_seed(seed)
        self.played_actions: tuple[int, ...] = ()
        self.action_ids = jnp.arange(
            self.topology.action_count, dtype=jnp.int32
        )[None]
        self._selected_step: Callable[..., hsm_types.HSMUpdate] | None = None
        self._catalogue: (
            Callable[..., profiler_evidence.ProfiledClassification] | None
        ) = None
        self._authority_step = None
        self._timings = {
            "initialization": time.perf_counter() - started,
            "selected_step_compilation": 0.0,
            "prefix_replay": 0.0,
            "catalogue_compilation": 0.0,
        }

    @property
    def terminal(self) -> bool:
        """Check whether the current game has finished.

        Read the game engine's terminal flag and convert it to a Python
        Boolean. This property checks the state already held by the runtime
        and does not advance the game.

        Returns:
            True if the game engine says this game has finished; otherwise
            false.
        """
        return bool(self.authority.terminal)

    def _prepare_selected(self) -> None:
        """Compile the selected-action call if it is missing.

        Check whether the runtime already has a compiled selected step. If
        it does not, compile one for the current state shapes and add the
        time taken to the pending compilation counter.
        """
        if self._selected_step is None:
            started = time.perf_counter()
            self._selected_step = compilation.compile_selected_step(
                self.machine,
                self.state,
                boundary_inspection.batch(self.authority),
            )
            self._timings["selected_step_compilation"] += (
                time.perf_counter() - started
            )

    def warmup(
        self, progress: Callable[[str, str], None] | None = None
    ) -> None:
        """Prepare the HSM and game-engine calls for reuse.

        Compile any missing selected-step, action-list, and game-engine
        calls using the current shapes. Add their costs to the pending
        report timings and, when given a callback, announce the start and
        end of each newly compiled stage.

        Args:
            progress: Optional progress(stage, status) callback. The stage
                strings are selected, catalogue, and authority; status is
                running or done. Already compiled stages do not call it.
        """
        if self._selected_step is None:
            if progress:
                progress("selected", "running")
            self._prepare_selected()
            if progress:
                progress("selected", "done")
        _, roster, legal = boundary_inspection.acting_legal(
            self.environment, self.authority
        )
        if self._catalogue is None:
            if progress:
                progress("catalogue", "running")
            started = time.perf_counter()
            self._catalogue = compilation.compile_catalogue(
                self.topology,
                self.state,
                boundary_inspection.batch(self.authority),
                self.action_ids,
                legal[None],
            )
            self._timings["catalogue_compilation"] += (
                time.perf_counter() - started
            )
            if progress:
                progress("catalogue", "done")
        if self._authority_step is None:
            if progress:
                progress("authority", "running")
            started = time.perf_counter()
            actions = boundary_inspection.environment_actions(
                self.environment, roster, 0
            )
            self._authority_step = (
                jax.jit(self.environment.step_env)
                .lower(self.rng, self.authority, actions)
                .compile()
            )
            self._timings["initialization"] += time.perf_counter() - started
            if progress:
                progress("authority", "done")

    def advance(self, action_id: int) -> None:
        """Play one action and save the resulting states.

        Prepare the selected-step call, then ask replay_prefix to apply this
        action to the game and HSM. Replace the runtime's states and random
        key, append the action ID to its history, and add the replay time to
        the pending report.

        Args:
            action_id: The action ID to play for the current actor.

        Raises:
            ValueError: The action is illegal or the game has already
                finished.
        """
        self._prepare_selected()
        started = time.perf_counter()
        self.authority, self.state, self.rng = (
            boundary_inspection.replay_prefix(
                self.environment,
                self._selected_step,
                self.authority,
                self.state,
                (action_id,),
                self.rng,
                self._authority_step,
            )
        )
        self.played_actions += (action_id,)
        self._timings["prefix_replay"] += time.perf_counter() - started

    def inspect(self) -> report.BoundaryReport:
        """Build a report for the current game without advancing it.

        Read the actor and legal actions, then run the HSM action list with
        a cached or newly compiled call. Build the display fields, attach
        setup and execution timings, clear the pending counters, and return
        the completed report.

        Returns:
            A new Python report with the current game facts, card notes,
            legal-action decisions, and timings. Every call runs the action
            list once, including repeated calls at the same game state.
        """
        seat, roster, legal = boundary_inspection.acting_legal(
            self.environment, self.authority
        )
        profiled, compilation_seconds, duration, self._catalogue = (
            boundary_inspection.compile_and_run_catalogue(
                self.topology,
                self.state,
                self.authority,
                self.action_ids,
                legal[None],
                compiled=self._catalogue,
            )
        )
        config = dataclasses.replace(
            self.config,
            turn=len(self.played_actions),
            preset_actions=self.played_actions,
        )
        projection, host_duration = boundary_inspection.project_boundary(
            config,
            self.topology,
            self.environment,
            self.authority,
            self.state,
            profiled,
            legal,
            self.first_seat,
            seat,
        )
        timings = {
            **self._timings,
            "catalogue_compilation": self._timings["catalogue_compilation"]
            + compilation_seconds,
            "catalogue_hsm_call": duration,
            "host_projection": host_duration,
            "rendering": 0.0,
        }
        self._timings = dict.fromkeys(self._timings, 0.0)
        return boundary_inspection.boundary_report(
            config, self.topology, self.state, seat, roster, projection, timings
        )
