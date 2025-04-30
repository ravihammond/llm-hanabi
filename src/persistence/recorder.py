# -*- coding: utf-8 -*-
"""Provides the GameRecorder class for logging simulation data."""

import datetime
import logging
import os
import threading # For potential cost update lock
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .schemas import GameMetadata, GameReplayData, LLMLogEntry, RunMetadata
from . import savers

logger = logging.getLogger(__name__)

class GameRecorder:
    """Handles recording of game data, metadata, and LLM interactions for a simulation run."""

    def __init__(
        self,
        output_dir: str,
        run_id: str,
        run_metadata: RunMetadata,
    ):
        """Initializes the recorder for a specific run."""
        self.run_id = run_id
        self.base_output_dir = Path(output_dir)
        self.run_dir = self.base_output_dir / run_id
        self.games_dir = self.run_dir / "games"

        self.current_game_id: Optional[str] = None
        self.current_game_index: Optional[int] = None
        self.current_num_players: int = 0
        self.current_agent_names: List[str] = []

        # Basic lock for updating shared run metadata fields like cost
        self._metadata_lock = threading.Lock()

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.games_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Recorder initialized. Output directory: %s", self.run_dir)

        self.run_metadata = run_metadata
        self._save_run_metadata() # Save initial state

    def _get_run_metadata_path(self) -> Path:
        return self.run_dir / "run_metadata.json"

    def _save_run_metadata(self) -> None:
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

    def start_game(self, game_index_in_run: int, num_players: int, agent_names: List[str]) -> str:
        """Signals the start of a new game."""
        self.current_game_id = f"game_{game_index_in_run:04d}"
        self.current_game_index = game_index_in_run
        self.current_num_players = num_players
        self.current_agent_names = agent_names
        logger.info("Starting recording for game: %s (Index: %d, Agents: %s)",
                    self.current_game_id, game_index_in_run, agent_names)
        return self.current_game_id

    def record_llm_interaction(self, log_entry: LLMLogEntry) -> None:
        """Records a single LLM interaction event."""
        if not self.current_game_id or log_entry.game_id != self.current_game_id:
            logger.warning(
                "Attempted LLM record for game '%s', but current game is '%s'. Skipping.",
                log_entry.game_id, self.current_game_id
            )
            return

        llm_log_path = self.games_dir / f"{log_entry.game_id}_llm.jsonl"
        try:
             # Use model_dump for Pydantic V2+
             entry_dict = log_entry.model_dump(mode='json')
        except AttributeError: # Fallback for Pydantic V1
             entry_dict = log_entry.dict()

        savers.append_jsonl(entry_dict, llm_log_path)

    def finalize_game(
        self,
        game_id: str,
        score: int,
        num_actions: int,
        termination_reason: str,
        actions: List[int],
        deck: List[Any],
    ) -> None:
        """Finalizes recording for a completed game."""
        if not self.current_game_id or game_id != self.current_game_id:
            logger.error("Attempting finalize game '%s', but current game is '%s'. Mismatch!",
                         game_id, self.current_game_id)
            # Reset context anyway to prevent further issues
            self.current_game_id = None
            return # Don't save mismatched data

        logger.info("Finalizing recording for game: %s (Score: %d)", game_id, score)

        # 1. Save Game Metadata
        game_meta = GameMetadata(
            game_id=game_id,
            run_id=self.run_id,
            game_index_in_run=self.current_game_index, # Use stored index
            num_players=self.current_num_players,
            agent_names=self.current_agent_names,
            final_score=score,
            num_actions=num_actions,
            termination_reason=termination_reason,
        )
        meta_path = self.games_dir / f"{game_id}_meta.json"
        try:
            # Use model_dump for Pydantic V2+
            savers.save_json(game_meta.model_dump(mode='json'), meta_path)
        except AttributeError: # Fallback for Pydantic V1
            savers.save_json(game_meta.dict(), meta_path)

        # 2. Save Game Replay Data
        replay_data = GameReplayData(deck=deck, actions=actions)
        tensors_to_save = {
            # Ensure deck elements are suitable for numpy array conversion
            "deck": np.asarray(replay_data.deck),
            "actions": np.asarray(replay_data.actions, dtype=np.int32)
        }
        data_path = self.games_dir / f"{game_id}_data.safetensors"
        savers.save_game_tensors(tensors_to_save, data_path)

        # Reset current game context
        self.current_game_id = None
        self.current_game_index = None
        self.current_agent_names = []
        self.current_num_players = 0

    def update_total_cost(self, cost_increment: float) -> None:
        """Atomically updates the total cost in the run metadata."""
        if cost_increment > 0:
            with self._metadata_lock:
                if self.run_metadata.total_cost_usd is None: # Should be initialized now
                    self.run_metadata.total_cost_usd = 0.0
                self.run_metadata.total_cost_usd += cost_increment
            logger.debug("Updated total run cost by %.6f. New total: %.6f",
                         cost_increment, self.run_metadata.total_cost_usd)
            # Optional: Persist immediately? Might be slow. Better to do it less often.
            # self._save_run_metadata() # Be careful about performance if called frequently

    def finalize_run(
        self,
        end_time: datetime.datetime,
        completed_games: int,
    ) -> None:
        """Updates the run metadata with final information upon run completion."""
        logger.info("Finalizing run: %s", self.run_id)
        # Lock shouldn't strictly be necessary here if run is ending, but safe practice
        with self._metadata_lock:
            self.run_metadata.end_time = end_time
            self.run_metadata.total_games_completed = completed_games
        self._save_run_metadata() # Save the final metadata state
