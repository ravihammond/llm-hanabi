# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep a profiler game open for repeated actions and inspections.

Create BoundaryRuntime for a Game Seed, call advance for each real action,
and call inspect to get the current report. The object keeps its compiled
HSM calls for reuse; warmup prepares those calls ahead of time.
"""

from collections.abc import Callable
import dataclasses
import functools

import jax
import jax.numpy as jnp
import jaxmarl

from rl.game import game_seed as seed_contract
from rl.game.authority_state import normalize_authority
from rl.hsm_profiler import performance
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import semantic_model
from rl.conventions.h_group.work_counts import ProfiledUpdate
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import compilation
from rl.hsm_profiler import configuration
from rl.hsm_profiler import report
from rl.hsm_profiler import snapshot as snapshot_lib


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

    def __init__(
        self, config: configuration.ProfilerConfig, *, measure: bool = True
    ) -> None:
        """Create a seeded game and retain operations for its fixed topology.

        Args:
            config: Game coordinates and profiler settings. Construction does
                not replay its preset actions.
            measure: Whether to collect profiler timings and state byte counts.
                Capture and verification disable these measurements.

        Raises:
            ValueError: The player count or resolved Game Seed is unsupported.
        """
        # Topology and compiled operations belong to the runtime, across game resets.
        self._measure = measure
        self._performance = (
            performance.PerformanceMetrics(config.num_players) if measure else None
        )
        started = self._clock()
        self.config = config
        self.topology = game_topology.Topology.standard(config.num_players)
        self.environment = jaxmarl.make("hanabi", num_agents=config.num_players)
        self.machine = semantic_model.HSM(self.topology)
        self.action_ids = jnp.arange(self.topology.action_count, dtype=jnp.int32)[None]
        self._initialize = None
        self._selected_step: (
            Callable[..., hsm_types.HSMUpdate | ProfiledUpdate] | None
        ) = None
        self._catalogue: (
            Callable[..., profiler_evidence.ProfiledClassification] | None
        ) = None
        self._authority_step = None
        self._reset_state(config.seed + config.game_index)
        self._timings["initialization"] = self._clock() - started

    def _clock(self, enabled: bool = True) -> float:
        """Read the common profiler clock only for an enabled measurement.

        Args:
            enabled: Whether the current operation should record its duration.

        Returns:
            A measurement time, or zero without reading the clock.
        """
        # One gate keeps capture free of timing calls throughout its lifecycle.
        return boundary_inspection.measurement_time(self._measure and enabled)

    def _reset_state(self, game_seed: int) -> None:
        """Initialize fresh authority, convention state and history for a seed.

        Args:
            game_seed: Valid public Game Seed generating the actual layout.
        """
        started = self._clock()
        _, authority = self.environment.reset(
            seed_contract.key_from_game_seed(game_seed)
        )
        authority = normalize_authority(authority)
        batched = boundary_inspection.batch(authority)
        # Initialization shares the same compiled shape across every later seed.
        if self._initialize is None:
            self._initialize = self._compile(
                "initialize", lambda: compilation.compile_initialize(self.machine, batched),
            )
        self.state = (
            self._performance.run_initialization(self._initialize, batched)
            if self._performance is not None
            else jax.block_until_ready(self._initialize(batched))
        )
        self.authority = authority
        self.first_seat = int(jnp.argmax(authority.cur_player_idx))
        self.rng = seed_contract.runtime_key_from_game_seed(game_seed)
        self.played_actions: tuple[int, ...] = ()
        self._timings = dict.fromkeys(
            (
                "initialization",
                "selected_step_compilation",
                "prefix_replay",
                "catalogue_compilation",
            ),
            0.0,
        )
        self._timings["initialization"] = self._clock() - started

    def reset(self, game_seed: int) -> None:
        """Start a fresh game while preserving every compiled operation.

        Args:
            game_seed: Public seed generating the new actual game layout.

        Raises:
            ValueError: The Game Seed is outside the supported range.
        """
        # Reset runtime state before publishing the new reproduction coordinates.
        self._reset_state(game_seed)
        if self._performance is not None:
            self._performance.reset_turns()
        self.config = dataclasses.replace(
            self.config, seed=game_seed, game_index=0, turn=0, preset_actions=()
        )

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
        # Authority owns completion; reading it never changes this game.
        return bool(self.authority.terminal)

    def _prepare_selected(self) -> None:
        """Compile the selected-action call if it is missing.

        Check whether the runtime already has a compiled selected step. If
        it does not, compile one for the current state shapes and add the
        time taken to the pending compilation counter.
        """
        # A real action needs this executable only once for the fixed topology.
        if self._selected_step is None:
            started = self._clock()
            self._selected_step = self._compile(
                "selected",
                functools.partial(
                    compilation.compile_selected_step,
                    self.machine,
                    self.state,
                    boundary_inspection.batch(self.authority),
                    profile_work=self._measure,
                ),
            )
            self._timings["selected_step_compilation"] += self._clock() - started

    def _prepare_catalogue(self, *, measure: bool = True) -> None:
        """Compile the complete action catalogue once for this runtime.

        Args:
            measure: Whether this caller requests compilation timing.
        """
        # A pure snapshot requests the same executable without measuring setup.
        if self._catalogue is None:
            started = self._clock(measure)
            _, _, legal = boundary_inspection.acting_legal(
                self.environment, self.authority
            )
            self._catalogue = self._compile(
                "catalogue",
                functools.partial(
                    compilation.compile_catalogue,
                    self.topology,
                    self.state,
                    boundary_inspection.batch(self.authority),
                    legal[None],
                ),
                measure=measure,
            )
            self._timings["catalogue_compilation"] += self._clock(measure) - started

    def _compile(self, stage: str, build: Callable, *, measure: bool = True):
        """Collect setup diagnostics around an already required compilation.

        Args:
            stage: Initializer, selected, catalogue, or combined compilation identity.
            build: Zero-argument operation preparing the real executable.
            measure: Whether this call permits operational measurements.

        Returns:
            The unchanged compilation result.
        """
        # Capture shares compilation without consulting clocks or memory analysis.
        if measure and self._performance is not None:
            return self._performance.compile(stage, build)
        return build()

    def _prepare_authority(self) -> None:
        """Compile a reusable raw authority transition for this topology."""
        # Example values determine shapes only; no action is played by compilation.
        if self._authority_step is None:
            started = self._clock()
            actions = boundary_inspection.environment_actions(self.environment, 0, 0)
            self._authority_step = (
                jax.jit(self.environment.step_env)
                .lower(self.rng, self.authority, actions)
                .compile()
            )
            self._timings["initialization"] += self._clock() - started

    def _prepare_boundary(self, progress) -> None:
        """Install both startup operations only after their compilers finish.

        Args:
            progress: Optional caller-thread compilation progress callback.
        """
        # The same immutable boundary determines both executable signatures.
        _, _, legal = boundary_inspection.acting_legal(self.environment, self.authority)
        prepared = self._compile(
            "combined",
            functools.partial(
                compilation.compile_boundary,
                self.machine,
                self.state,
                boundary_inspection.batch(self.authority),
                legal[None],
                clock=self._clock,
                progress=progress,
                profile_work=self._measure,
            ),
        )
        self._selected_step, self._catalogue = prepared.selected, prepared.catalogue
        self._timings["selected_step_compilation"] += prepared.selected_seconds
        self._timings["catalogue_compilation"] += prepared.catalogue_seconds

    def warmup(self, progress: Callable[[str, str], None] | None = None) -> None:
        """Prepare missing operations and retain them across seed resets.

        Args:
            progress: Optional callback receiving each newly compiled operation's
                name and its running/done status. Already prepared operations
                emit no progress events.
        """
        # A new worker prepares both required operations before their first use.
        if self._selected_step is None and self._catalogue is None:
            self._prepare_boundary(progress)
        # Partially prepared and reset runtimes retain their existing operations.
        stages = (
            ("selected", "_selected_step", self._prepare_selected),
            ("catalogue", "_catalogue", self._prepare_catalogue),
            ("authority", "_authority_step", self._prepare_authority),
        )
        for stage, attribute, prepare in stages:
            if getattr(self, attribute) is None:
                if progress:
                    progress(stage, "running")
                prepare()
                if progress:
                    progress(stage, "done")

    def advance(self, action_id: int) -> dict[str, bool]:
        """Play one real action and return its already-computed semantic verdict.

        Args:
            action_id: Non-NOOP Canonical Action ID selected by the acting player.

        Returns:
            Proved Follow and Violation flags from the selected-action HSM call,
            with an unresolved field only when the verdict remains unsettled.

        Raises:
            ValueError: The action is illegal, NOOP, or follows game-over.
            RuntimeError: Unmeasured replay cannot represent its convention state.
        """
        # Both selected and authority operations are prepared once and reused.
        self._prepare_selected()
        self._prepare_authority()
        selected_step = self._selected_step
        if self._performance is not None:
            selected_step = functools.partial(self._performance.run_turn, selected_step)
        started = self._clock()
        self.authority, update, self.rng = boundary_inspection.advance_action(
            self.environment,
            selected_step,
            self.authority,
            self.state,
            action_id,
            self.rng,
            self._authority_step,
        )
        self.state = update.next_state
        self.played_actions += (int(action_id),)
        self._timings["prefix_replay"] += self._clock() - started
        if not self._measure:
            self._require_capacity(update.capacity_overflow)
        # Missing proof must survive replay without changing complete records.
        return {
            "follows": bool(update.follows[0]),
            "violations": bool(update.violations[0]),
            **({"unresolved": True} if bool(update.unresolved[0]) else {}),
        }

    def _require_capacity(self, overflow: jax.Array) -> None:
        """Reject an operationally incomplete result before producing expectations.

        Args:
            overflow: Capacity Overflow flags from the current shared operation.

        Raises:
            RuntimeError: Current or retained convention state exceeded capacity.
        """
        # Capacity is an execution failure, never part of the reviewed convention data.
        if bool(self.state.capacity_overflow[0]) or bool(jnp.any(overflow)):
            raise RuntimeError("HSM capacity overflow prevents semantic capture")

    def snapshot(self) -> dict:
        """Read canonical semantic facts without formatting or measurements.

        Returns:
            Complete semantic data for the current acting-player boundary.

        Raises:
            ValueError: The game has no remaining decision boundary.
            RuntimeError: Convention state exceeded its available capacity.
        """
        # Compile only when needed, then inspect the same forward HSM as training.
        if self.terminal:
            raise ValueError("cannot inspect a decision boundary after game-over")
        _, _, legal = boundary_inspection.acting_legal(self.environment, self.authority)
        authority = boundary_inspection.batch(self.authority)
        self._prepare_catalogue(measure=False)
        profiled = jax.block_until_ready(
            self._catalogue(self.state, authority, legal[None])
        )
        self._require_capacity(profiled.result.capacity_overflow)
        return self._project_snapshot(profiled, legal)

    def _project_snapshot(self, profiled, legal) -> dict:
        """Project an already completed catalogue through the canonical adapter.

        Args:
            profiled: Classification and evidence from one shared HSM call.
            legal: Current acting-player authority legality.

        Returns:
            JSON-ready semantic facts without operational metadata.
        """
        # Inspection and capture share this projection of the completed facts.
        return snapshot_lib.project_snapshot(
            self.authority,
            self.state,
            profiled,
            legal,
            len(self.played_actions),
        )

    def _take_timings(
        self, compilation_seconds: float, duration: float, host_duration: float
    ) -> dict[str, float]:
        """Consume pending setup timings into one completed report.

        Args:
            compilation_seconds: Newly completed catalogue compilation duration.
            duration: Current catalogue evaluation duration.
            host_duration: Current presentation preparation duration.

        Returns:
            Completed measurements, with zeros when profiling was disabled.
        """
        # Reset pending counters only after their values belong to this report.
        timings = {
            **self._timings,
            "catalogue_compilation": self._timings["catalogue_compilation"]
            + compilation_seconds,
            "catalogue_hsm_call": duration,
            "host_projection": host_duration,
            "rendering": 0.0,
        }
        self._timings = dict.fromkeys(self._timings, 0.0)
        return timings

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
        # Keep the measured terminal pathway on the same compiled classifier.
        self._prepare_catalogue()
        seat, roster, legal = boundary_inspection.acting_legal(
            self.environment, self.authority
        )
        profiled, compilation_seconds, duration, self._catalogue = (
            boundary_inspection.compile_and_run_catalogue(
                self.topology,
                self.state,
                self.authority,
                legal[None],
                compiled=self._catalogue,
                measure=self._measure,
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
            measure=self._measure,
        )
        timings = self._take_timings(compilation_seconds, duration, host_duration)
        completed = boundary_inspection.boundary_report(
            config,
            self.topology,
            self.state,
            seat,
            roster,
            projection,
            timings,
            measure=self._measure,
        )
        return self._attach_performance(completed)

    def _attach_performance(self, completed: report.BoundaryReport):
        """Attach an independent operational snapshot to the completed report.

        Args:
            completed: Canonical facts and measured timings from one inspection.

        Returns:
            The report with optional retained performance diagnostics.
        """
        # The first complete inspection establishes readiness without extra HSM work.
        if self._performance is None:
            return completed
        self._performance.ready()
        return dataclasses.replace(
            completed,
            performance=self._performance.snapshot(completed.hsm_state_bytes),
        )
