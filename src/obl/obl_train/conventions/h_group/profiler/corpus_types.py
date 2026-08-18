"""Immutable Preset Game Corpus value types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrustedPresetGame:
    """One packaged action sequence with deterministic runtime coordinates."""

    case_id: str
    game_index: int
    game_seed: int
    canonical_action_ids: tuple[int, ...]


@dataclass(frozen=True)
class CorpusTerminalFacts:
    """Expected terminal truth for one complete corpus game."""

    authority_turn_count: int
    canonical_transition_count: int
    raw_jaxmarl_score: int
    physical_fireworks_score: int
    firework_heights: tuple[int, ...]
    information_tokens: int
    life_tokens: int
    remaining_deck_count: int
    raw_last_round_count: int
    life_exhausted: bool
    fireworks_complete: bool
    deck_exhausted: bool
    authority_terminal: bool
    archive_terminal: bool


@dataclass(frozen=True)
class CorpusProvenance:
    """Pinned generation and dependency provenance for corpus v1."""

    source_revision: str
    source_worktree_clean: bool
    generator_id: str
    generator_version: int
    generated_at_utc: str
    willflame_revision: str
    willflame_bot_version: str
    node_version: str
    jax_version: str
    jaxlib_version: str
    jaxmarl_version: str
    jaxmarl_revision: str
    prng_implementation: str
    reset_contract: str
    num_players: int
    variant: str
    convention: str
    convention_level: int
    shuffle_player_order: bool


@dataclass(frozen=True)
class PresetGame:
    """One ordered complete game in the immutable corpus."""

    case_id: str
    game_index: int
    game_seed: int
    deck_order: tuple[tuple[int, int], ...]
    seat_order: tuple[int, ...]
    canonical_action_ids: tuple[int, ...]
    terminal_facts: CorpusTerminalFacts


@dataclass(frozen=True)
class PresetGameCorpus:
    """Validated immutable corpus consumed by Selected Rollout Timing."""

    corpus_id: str
    run_seed: int
    game_count: int
    num_players: int
    provenance: CorpusProvenance
    games: tuple[PresetGame, ...]
