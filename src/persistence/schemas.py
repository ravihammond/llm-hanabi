# -*- coding: utf-8 -*-
"""Data schemas for game recording using Pydantic."""

import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field, validator


# --- LLM Interaction Schemas ---

class LLMMetadata(BaseModel):
    """Metadata associated with a single LLM API call or response."""
    # Input metadata (usually known before the call)
    temperature: Optional[float] = None
    max_output_tokens: Optional[int] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    # Output metadata (usually known after the call from the response object)
    input_token_count: Optional[int] = None
    output_token_count: Optional[int] = None
    cost_usd: Optional[float] = None # Cost for this specific call/response
    latency_ms: Optional[float] = None # Latency for this specific call/response
    finish_reason: Optional[str] = None
    # --- Placeholder for raw API response usage data ---
    # Store the raw usage dict from litellm or provider if available and useful
    raw_usage_data: Optional[Dict[str, Any]] = None
    # --- ---
    api_request_id: Optional[str] = None # If provided by API
    extra_data: Optional[Dict[str, Any]] = None # For any other misc data


class LLMLogEntry(BaseModel):
    """Represents a single logged event related to an LLM interaction."""
    game_id: str
    turn_number: int
    player_index: int # Absolute player index (0 or 1)
    agent_name: str # Descriptive name of the agent instance
    timestamp: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    event_type: str # E.g., "llm_call", "llm_response", "llm_error", "validation_error"
    model_name: str # Specific model used for this call
    prompt: Optional[str] = None # The exact text sent to the API
    response: Optional[str] = None # The exact text received from the API
    error_message: Optional[str] = None # If event_type indicates an error
    # Store the parsed JSON result if validation succeeds for llm_response type
    parsed_result: Optional[Dict[str, Any]] = None
    metadata: Optional[LLMMetadata] = None # Details about the specific call/response


# --- Game Data Schemas ---

class GameReplayData(BaseModel):
    """Core data needed to replay a game using the environment. Stored as lists."""
    deck: List[Any] # Store raw deck elements (e.g., integers or tuples)
    actions: List[int] # Store action integers

    class Config:
        arbitrary_types_allowed = True # Allow numpy initially if needed

    # Keep validators if you pass numpy arrays initially
    @validator('deck', 'actions', pre=True, each_item=False)
    def convert_numpy_to_list(cls, v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v


class GameMetadata(BaseModel):
    """Metadata describing a single completed game."""
    game_id: str
    run_id: str
    game_index_in_run: int
    num_players: int
    agent_names: List[str] # List of agent identifiers for this game
    final_score: int
    num_actions: int
    termination_reason: str # E.g., "deck_empty", "lives_zero", "max_score", "error"


# --- Run Metadata Schema ---

class RunMetadata(BaseModel):
    """Metadata describing an entire simulation run."""
    run_id: str
    run_title: Optional[str] = None
    start_time: datetime.datetime
    end_time: Optional[datetime.datetime] = None
    git_commit_hash: Optional[str] = None
    config_args: Dict[str, Any] # Command-line arguments used
    environment_details: Optional[Dict[str, Any]] = None
    total_games_planned: Optional[int] = None
    total_games_completed: Optional[int] = None
    total_cost_usd: Optional[float] = Field(default=0.0) # Initialize cost to 0
