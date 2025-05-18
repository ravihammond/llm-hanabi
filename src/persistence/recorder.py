# -*- coding: utf-8 -*-
"""Provides the GameRecorder class for logging simulation data."""

import datetime
import json
import logging
import os
import threading # For potential cost update lock
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .schemas import GameMetadata, GameReplayData, LLMLogEntry, RunMetadata, TurnTiming
from . import savers

logger = logging.getLogger(__name__)

class GameRecorder:
    """Handles recording of game data, metadata, and LLM interactions for a simulation run."""

    def __init__(
        self,
        output_dir: str,
        run_id: str,
        run_metadata: RunMetadata | None,
        *,
        save_enabled: bool=True,
    ):
        """Initializes the recorder for a specific run."""
        self.save_enabled = save_enabled
        self.run_id = run_id
        self.base_output_dir = Path(output_dir)
        self.run_dir = self.base_output_dir / run_id
        self.games_dir = self.run_dir / "games"

        self.current_game_id: Optional[str] = None
        self.current_game_index: Optional[int] = None
        self.current_num_players: int = 0
        self.current_agent_names: List[str] = []

        self._turn_durations: List[List[float]] = []
        self._run_turn_sum:  List[float] = []
        self._run_turn_count: List[int]   = []

        self._turn_costs:     List[List[float]] = []
        self._run_turn_cost_sum:   List[float] = []
        self._run_turn_cost_count: List[int]   = []

        # Basic lock for updating shared run metadata fields like cost
        self._metadata_lock = threading.Lock()

        if self.save_enabled:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.games_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Recorder initialized. Output directory: %s", self.run_dir)
        else:
            logger.info("Recorder initialised in NO‑SAVE mode – "
                "no files will be written.")

        self.run_metadata = run_metadata
        if self.save_enabled and self.run_metadata is not None:
            self._save_run_metadata()


    def _get_run_metadata_path(self) -> Path:
        return self.run_dir / "run_metadata.json"

    def _save_run_metadata(self) -> None:
        if self.run_metadata is None or not self.save_enabled:
            return
        """Saves the current state of run_metadata to its file (thread-safe)."""
        meta_path = self._get_run_metadata_path()
        with self._metadata_lock: # Ensure only one thread writes metadata at a time
            try:
                # Use model_dump for Pydantic V2+
                meta_dict = self.run_metadata.model_dump(mode='json')
            except AttributeError: # Fallback for Pydantic V1
                 meta_dict = self.run_metadata.dict()
            savers.save_json(meta_dict, meta_path)
        # Log outside the lock
        logger.debug("Run metadata saved to %s", meta_path)

    def start_game(
        self,
        game_index_in_run: int,
        num_players: int,
        agent_names: List[str],
    ) -> str:
        """Begin recording a new game and immediately write meta.json."""
        self.current_game_id = f"game_{game_index_in_run:04d}"
        self.current_game_index = game_index_in_run
        self.current_num_players = num_players
        self.current_agent_names = agent_names
        self._turn_durations = [[] for _ in range(num_players)]
        self._turn_costs     = [[] for _ in range(num_players)]

        logger.info(
            "Starting recording for game: %s (Index: %d, Agents: %s)",
            self.current_game_id,
            game_index_in_run,
            agent_names,
        )

        if self.save_enabled:
            game_dir = self.games_dir / self.current_game_id
            game_dir.mkdir(parents=True, exist_ok=True)

            early_meta = GameMetadata(
                game_id=self.current_game_id,
                run_id=self.run_id,
                game_index_in_run=game_index_in_run,
                start_time=datetime.datetime.now(datetime.timezone.utc),
                num_players=num_players,
                agent_names=agent_names,
            )
            savers.save_json(early_meta.model_dump(mode="json"), game_dir / "meta.json")

        return self.current_game_id

    def record_llm_interaction(self, log_entry: LLMLogEntry) -> None:
        if not self.save_enabled:
            return
        """Records a single LLM interaction event."""
        if not self.current_game_id or log_entry.game_id != self.current_game_id:
            logger.warning(
                "Attempted LLM record for game '%s', but current game is '%s'. Skipping.",
                log_entry.game_id, self.current_game_id
            )
            return

        try:
            if (log_entry.event_type == "llm_response"
                and log_entry.metadata and log_entry.metadata.cost_usd
            ):
                p = log_entry.player_index
                self._turn_costs[p].append(float(log_entry.metadata.cost_usd))
        except Exception:
            logger.debug("Could not record cost from LLM log entry.", exc_info=True)

        game_specific_dir = self.games_dir / log_entry.game_id
        llm_log_path = game_specific_dir / "llm.jsonl"
        try:
             # Use model_dump for Pydantic V2+
             entry_dict = log_entry.model_dump(mode="json", exclude_none=True)
        except AttributeError: # Fallback for Pydantic V1
             entry_dict = log_entry.dict()

        savers.append_jsonl(entry_dict, llm_log_path)

    def record_turn_timing(
        self,
        *,
        game_id: str,
        turn_number: int,
        player_index: int,
        agent_name: str,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        """Append a TurnTiming line and cache the duration for averages."""
        if not self.save_enabled:
            return

        dur_td   = end_time - start_time
        dur_sec  = dur_td.total_seconds()
        dur_str  = str(dur_td)

        # keep in-memory list for later averaging
        self._turn_durations[player_index].append(dur_sec)

        turns_path = self.games_dir / game_id / "turns.jsonl"
        entry = TurnTiming(
            game_id = game_id,
            turn_number = turn_number,
            player_index = player_index,
            agent_name = agent_name,
            start_time = start_time,
            end_time = end_time,
            turn_duration = dur_str,
        )
        savers.append_jsonl(entry.model_dump(mode="json"), turns_path)

    def finalize_game(
        self,
        game_id: str,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        score: int,
        nonzero_score: int,
        num_actions: int,
        termination_reason: str,
        actions: list[list[int]],
        deck: list[list[int]],
    ) -> None:
        """Patch *meta.json* with final stats and save **replay.json**."""
        if not self.save_enabled:
            return

        # sanity-check game id
        if not self.current_game_id or game_id != self.current_game_id:
            logger.error(
                "Attempting to finalise game '%s' but recorder context is '%s'.",
                game_id,
                self.current_game_id,
            )
            self.current_game_id = None
            return

        game_dir   = self.games_dir / game_id
        meta_path  = game_dir / "meta.json"
        replay_path = game_dir / "replay.json"

        game_duration_td  = end_time - start_time
        game_duration_str = str(game_duration_td)

        # ── load existing meta or create new ─────────────────────
        with self._metadata_lock:
            if meta_path.exists():
                raw = json.loads(meta_path.read_text())
                try:    meta = GameMetadata.model_validate(raw)   # pydantic ≥2
                except AttributeError:
                    meta = GameMetadata.parse_obj(raw)            # pydantic 1
            else:
                meta = GameMetadata(
                    game_id              = game_id,
                    run_id               = self.run_id,
                    game_index_in_run    = self.current_game_index,
                    start_time           = start_time,
                    num_players          = self.current_num_players,
                    agent_names          = self.current_agent_names,
                )

            # ── update final fields ──────────────────────────────
            meta.end_time           = end_time
            meta.final_score        = score
            meta.nonzero_score      = nonzero_score
            meta.num_actions        = num_actions
            meta.termination_reason = termination_reason
            meta.game_duration      = game_duration_str

            # average turn durations per agent  (timedelta → str)
            avg_list = [
                str(datetime.timedelta(seconds=sum(lst) / len(lst))) if lst else "0:00:00"
                for lst in self._turn_durations
            ]
            meta.average_turn_duration = avg_list

            try:
                game_cost = sum(sum(lst) for lst in self._turn_costs)
                avg_costs = [
                    (sum(lst) / len(lst)) if lst else 0.0
                    for lst in self._turn_costs
                ]
            except Exception:
                game_cost = 0.0
                avg_costs = ["0.0"] * self.current_num_players

            meta.game_cost_usd         = game_cost
            meta.average_turn_cost_usd = avg_costs

            savers.save_json(meta.model_dump(mode="json"), meta_path)

        # replay file
        savers.save_json({"deck": deck, "actions": actions}, replay_path)

        # accumulate for run-level averages 
        for idx, lst in enumerate(self._turn_durations):
            if len(self._run_turn_sum) <= idx:
                self._run_turn_sum.append(0.0)
                self._run_turn_count.append(0)
            self._run_turn_sum[idx]   += sum(lst)
            self._run_turn_count[idx] += len(lst)

        # accumulate cost sums for run-level averaging
        for idx, lst in enumerate(self._turn_costs):
            if len(self._run_turn_cost_sum) <= idx:
                self._run_turn_cost_sum.append(0.0)
                self._run_turn_cost_count.append(0)
            self._run_turn_cost_sum[idx]   += sum(lst)
            self._run_turn_cost_count[idx] += len(lst)

        # reset per-game context 
        self.current_game_id    = None
        self.current_game_index = None
        self.current_agent_names.clear()
        self.current_num_players = 0

    def update_total_cost(self, cost_increment: float) -> None:
        if not self.save_enabled or self.run_metadata is None:
            return

        """Atomically updates the total cost in the run metadata."""
        if cost_increment > 0:
            with self._metadata_lock:
                if self.run_metadata.total_cost_usd is None: # Should be initialized now
                    self.run_metadata.total_cost_usd = 0.0
                self.run_metadata.total_cost_usd += cost_increment
            logger.debug("Updated total run cost by %.6f. New total: %.6f",
                         cost_increment, self.run_metadata.total_cost_usd)
            self._save_run_metadata()

    def update_game_progress(
        self,
        *,
        game_id: str,
        nonzero_score: int,
        num_actions: int,
    ) -> None:
        """Refresh ``nonzero_score`` and ``num_actions`` in meta.json each turn."""
        if not self.save_enabled:
            return

        meta_path = self.games_dir / game_id / "meta.json"
        if not meta_path.exists():
            logger.warning("meta.json missing for %s – progress update skipped.", game_id)
            return

        with self._metadata_lock:
            data = json.loads(meta_path.read_text())
            data["nonzero_score"] = nonzero_score
            data["num_actions"] = num_actions
            savers.save_json(data, meta_path)

    def finalize_run(
        self,
        end_time: datetime.datetime,
        completed_games: int,
    ) -> None:
        """
        Update run_metadata with end-of-run statistics.
        Scans each game's meta.json to recompute:
          - run_duration (wall-clock)
          - average_game_duration (across games)
          - average_turn_duration (per agent)
        Works correctly whether or not --workers > 1.
        """
        if not self.save_enabled:
            return

        # Overall run duration
        run_duration_td  = end_time - self.run_metadata.start_time
        run_duration_str = str(run_duration_td)

        # Prepare aggregates
        game_durations_sec: List[float] = []
        game_costs: List[float] = []
        game_scores: List[float] = []
        game_nonzero_scores: List[float] = []
        agent_turn_sums: List[float] = []
        agent_turn_counts: List[int] = []
        agent_turn_cost_sums: List[float] = []
        agent_turn_cost_counts: List[int] = []

        # Scan each game's meta.json
        for meta_path in (self.games_dir).glob("game_*/meta.json"):
            try:
                data = json.loads(meta_path.read_text())
            except Exception:
                continue

            # per-game duration
            gd_str = data.get("game_duration")
            if gd_str:
                # parse "H:MM:SS[.ffffff]" → seconds
                parts = gd_str.split(":")
                h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
                game_durations_sec.append(h * 3600 + m * 60 + s)

            # per‐game scores
            final = data.get("final_score")
            if final is not None:
                game_scores.append(float(final))
            nz = data.get("nonzero_score")
            if nz is not None:
                game_nonzero_scores.append(float(nz))

            # per-game, per-agent turn durations
            turn_list = data.get("average_turn_duration") or []
            for idx, td_str in enumerate(turn_list):
                h, m, s = td_str.split(":")
                sec = int(h) * 3600 + int(m) * 60 + float(s)
                if idx >= len(agent_turn_sums):
                    agent_turn_sums.append(0.0)
                    agent_turn_counts.append(0)
                agent_turn_sums[idx]   += sec
                agent_turn_counts[idx] += 1

            # Cost totals
            cost_this_game = data.get("game_cost_usd")
            if cost_this_game:
                game_costs.append(float(cost_this_game))

            cost_list = data.get("average_turn_cost_usd") or []
            for idx, cost_str in enumerate(cost_list):
                cost_val = float(cost_str)
                if idx >= len(agent_turn_cost_sums):
                    agent_turn_cost_sums.append(0.0)
                    agent_turn_cost_counts.append(0)
                agent_turn_cost_sums[idx]   += cost_val
                agent_turn_cost_counts[idx] += 1

        # average_game_duration
        if game_durations_sec:
            avg_game_sec = sum(game_durations_sec) / len(game_durations_sec)
            avg_game_td  = datetime.timedelta(seconds=avg_game_sec)
            avg_game_str = str(avg_game_td)
        else:
            avg_game_str = None

        # average_turn_duration (per agent)
        run_avg_turn_list = [
            str(datetime.timedelta(seconds=(agent_turn_sums[i] / agent_turn_counts[i])))
            if agent_turn_counts[i]
            else "0:00:00"
            for i in range(len(agent_turn_sums))
        ]

        # cost aggregates 
        total_run_cost = sum(game_costs)
        avg_game_cost = total_run_cost / len(game_costs) if game_costs else 0.0

        avg_score = sum(game_scores) / len(game_scores) if game_scores else 0.0
        if game_nonzero_scores:
            avg_nonzero = sum(game_nonzero_scores) / len(game_nonzero_scores)
        else:
            avg_nonzero = 0.0

        run_avg_turn_cost_list = [
            (
                agent_turn_cost_sums[i] / agent_turn_cost_counts[i]
                if agent_turn_cost_counts[i]
                else 0.0
            )
            for i in range(len(agent_turn_cost_sums))
        ]

        # Write back into run_metadata and persist
        with self._metadata_lock:
            self.run_metadata.end_time = end_time
            self.run_metadata.total_games_completed = completed_games
            self.run_metadata.run_duration = run_duration_str
            self.run_metadata.average_game_duration = avg_game_str
            self.run_metadata.average_turn_duration = run_avg_turn_list
            self.run_metadata.average_score = avg_score
            self.run_metadata.average_nonzero_score = avg_nonzero
            self.run_metadata.total_cost_usd = total_run_cost
            self.run_metadata.average_game_cost_usd = avg_game_cost
            self.run_metadata.average_turn_cost_usd = run_avg_turn_cost_list

        self._save_run_metadata()

    def start_replay(
        self,
        *,
        game_id: str,
        deck: List[Any],
    ) -> None:
        """Create replay.json with the deck and an empty action list."""
        if not self.save_enabled:
            return
        replay_path = self.games_dir / game_id / "replay.json"
        with self._metadata_lock:
            savers.save_json({"deck": deck, "actions": []}, replay_path)

    def update_replay_actions(
        self,
        *,
        game_id: str,
        actions: List[int],
    ) -> None:
        if not self.save_enabled:
            return
        """Overwrite replay.json every turn with the current actions list."""
        if not self.save_enabled:
            return
        replay_path = self.games_dir / game_id / "replay.json"
        if not replay_path.exists():
            logger.warning("replay.json missing for %s – update skipped.", game_id)
            return
        with self._metadata_lock:
            data = json.loads(replay_path.read_text())
            data["actions"] = actions
            savers.save_json(data, replay_path)

