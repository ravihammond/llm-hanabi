"""Incremental raw-authority execution shared by standalone and session runs."""

from dataclasses import replace
from time import perf_counter
from typing import Callable

import jax
import jax.numpy as jnp
import jaxmarl

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed

from ..machine import HSM
from ..topology import Topology
from . import inspection
from .configuration import ProfilerConfig
from .execution import compile_catalogue
from .report import BoundaryReport


class BoundaryRuntime:
    """Own one current game state and its reusable compiled profiler operations."""

    def __init__(self, config: ProfilerConfig) -> None:
        """Initialize at boundary zero using the configured layout and topology."""
        started = perf_counter()
        self.config = config
        self.topology = Topology.standard(config.num_players)
        self.environment = jaxmarl.make("hanabi", num_agents=config.num_players)
        seed = config.seed + config.game_index
        _, self.authority = self.environment.reset(key_from_game_seed(seed))
        self.first_seat = int(jnp.argmax(self.authority.cur_player_idx))
        self.machine = HSM(self.topology)
        self.state = jax.block_until_ready(
            self.machine.initialize(inspection._batch(self.authority))
        )
        self.rng = runtime_key_from_game_seed(seed)
        self.played_actions: tuple[int, ...] = ()
        self.action_ids = jnp.arange(self.topology.action_count, dtype=jnp.int32)[None]
        self._selected = None
        self._catalogue = None
        self._authority_step = None
        self._timings = {
            "initialization": perf_counter() - started,
            "selected_step_compilation": 0.0,
            "prefix_replay": 0.0,
            "catalogue_compilation": 0.0,
        }

    @property
    def terminal(self) -> bool:
        """Return whether raw authority has completed this game."""
        return bool(self.authority.terminal)

    def _prepare_selected(self) -> None:
        """Compile selected advancement once when the workflow needs it."""
        if self._selected is None:
            started = perf_counter()
            self._selected = inspection.compile_selected_step(
                self.machine, self.state, inspection._batch(self.authority)
            )
            self._timings["selected_step_compilation"] += perf_counter() - started

    def warmup(self, progress: Callable[[str, str], None] | None = None) -> None:
        """Prepare both HSM operations and authority stepping before session work.

        Args:
            progress: Optional callback receiving stage and status for new
                compilations. Cached operations do not emit progress.
        """
        if self._selected is None:
            if progress:
                progress("selected", "running")
            self._prepare_selected()
            if progress:
                progress("selected", "done")
        _, roster, legal = inspection._acting_legal(self.environment, self.authority)
        if self._catalogue is None:
            if progress:
                progress("catalogue", "running")
            started = perf_counter()
            self._catalogue = compile_catalogue(
                self.topology,
                self.state,
                inspection._batch(self.authority),
                self.action_ids,
                legal[None],
            )
            self._timings["catalogue_compilation"] += perf_counter() - started
            if progress:
                progress("catalogue", "done")
        if self._authority_step is None:
            if progress:
                progress("authority", "running")
            started = perf_counter()
            actions = inspection._environment_actions(self.environment, roster, 0)
            self._authority_step = (
                jax.jit(self.environment.step_env)
                .lower(self.rng, self.authority, actions)
                .compile()
            )
            self._timings["initialization"] += perf_counter() - started
            if progress:
                progress("authority", "done")

    def advance(self, action_id: int) -> None:
        """Apply one prescribed real transition and retain its current HSM state."""
        self._prepare_selected()
        started = perf_counter()
        self.authority, self.state, self.rng = inspection._replay_prefix(
            self.environment,
            self._selected,
            self.authority,
            self.state,
            (action_id,),
            self.rng,
            self._authority_step,
        )
        self.played_actions += (action_id,)
        self._timings["prefix_replay"] += perf_counter() - started

    def inspect(self) -> BoundaryReport:
        """Inspect the current boundary once and return an independent host report."""
        seat, roster, legal = inspection._acting_legal(self.environment, self.authority)
        profiled, compilation, duration, self._catalogue = (
            inspection._compile_and_run_catalogue(
                self.topology,
                self.state,
                self.authority,
                self.action_ids,
                legal[None],
                compiled=self._catalogue,
            )
        )
        config = replace(
            self.config,
            turn=len(self.played_actions),
            preset_actions=self.played_actions,
        )
        projection, host_duration = inspection._project_boundary(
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
            + compilation,
            "catalogue_hsm_call": duration,
            "host_projection": host_duration,
            "rendering": 0.0,
        }
        self._timings = dict.fromkeys(self._timings, 0.0)
        return inspection._boundary_report(
            config, self.topology, self.state, seat, roster, projection, timings
        )
