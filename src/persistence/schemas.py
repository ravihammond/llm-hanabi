# -*- coding: utf-8 -*-
"""Data schemas for game recording using Pydantic."""

import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# --- LLM Interaction Schemas ---

class LLMMetadata(BaseModel):
    """Metadata associated with a single LLM API call or response."""
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    input_token_count: Optional[int] = None
    output_token_count: Optional[int] = None
    cost_usd: Optional[float] = None # Cost for this specific call/response
    latency_ms: Optional[float] = None # Latency for this specific call/response
    finish_reason: Optional[str] = None
    api_request_id: Optional[str] = None # If provided by API
    extra_data: Optional[Dict[str, Any]] = None # For any other misc data


class LLMLogEntry(BaseModel):
    """Represents a single logged event related to an LLM interaction."""
    game_id: str
    turn_number: int
    player_index: int # Absolute player index (0 or 1)
    agent_name: str # Descriptive name of the agent instance
    timestamp: datetime.datetime
    event_type: str # E.g., "llm_call", "llm_response", "llm_error", "validation_error"
    llm_model_name: str # Specific model used for this call
    context: Optional[List[Dict[str, str]]] = None
    response: Optional[str] = None # The exact text received from the API
    parsed_result: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None # If event_type indicates an error
    metadata: Optional[LLMMetadata] = None # Details about the specific call/response


# --- Game Data Schemas ---

class GameReplayData(BaseModel):
    """Core data needed to replay a game using the environment. Stored as lists."""
    deck:    List[List[int]]
    actions: List[List[int]]


class GameMetadata(BaseModel):
    """Metadata describing a single completed game."""
    game_id: str
    run_id: str
    game_index_in_run: int
    start_time: datetime.datetime
    end_time: Optional[datetime.datetime] = None
    game_duration: Optional[str] = None
    average_turn_duration: Optional[List[str]] = None
    num_players: int
    agent_names: List[str]
    final_score: Optional[int] = None
    nonzero_score: int = 0
    num_actions: int = 0
    termination_reason: Optional[str] = "in_progress"
    game_cost_usd: Optional[float] = None
    average_turn_cost_usd: Optional[List[float]] = None


class TurnTiming(BaseModel):
    game_id: str
    turn_number: int
    player_index: int
    agent_name: str
    start_time: datetime.datetime
    end_time: datetime.datetime
    turn_duration: str


# --- Run Metadata Schema ---

class RunMetadata(BaseModel):
    """Metadata describing an entire simulation run."""
    run_group: str
    run_id: str
    base_seed: int
    git_commit_hash: Optional[str] = None
    config_args: Dict[str, Any]
    start_time: datetime.datetime
    end_time: Optional[datetime.datetime] = None
    run_duration: Optional[str] = None
    average_game_duration: Optional[str] = None
    average_turn_duration: Optional[List[str]] = None
    average_score: Optional[float] = None
    average_nonzero_score: Optional[float] = None
    total_games_planned: Optional[int] = None
    total_games_completed: Optional[int] = None
    total_cost_usd: Optional[float] = None
    average_game_cost_usd: Optional[float] = None
    average_turn_cost_usd: Optional[List[float]] = None
