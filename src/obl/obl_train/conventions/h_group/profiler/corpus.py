"""Production loader for immutable Preset Game Corpus v1."""

from __future__ import annotations

import hashlib
from importlib.resources import files
from typing import Any

from .corpus_schema import CORPUS_ID, EXPECTED_PROVENANCE, decode_corpus_document
from .corpus_types import PresetGameCorpus
from .corpus_validation import validate_corpus_semantics

PRESET_GAME_CORPUS_ID = CORPUS_ID
PRESET_GAME_CORPUS_VERSION = 1
PRESET_GAME_CORPUS_RESOURCE = "preset_game_corpus_v1.json"
# Updated only by publishing a new corpus version; v1 bytes are immutable.
PRESET_GAME_CORPUS_SHA256 = (
    "637d4f77e1e6591d773514b611e0e4633d4429cda951f7dbfc0976e467818205"
)


def load_preset_game_corpus() -> PresetGameCorpus:
    """Load checksum-pinned package bytes and validate the complete corpus."""

    resource = files(__package__).joinpath("data", PRESET_GAME_CORPUS_RESOURCE)
    return load_preset_game_corpus_bytes(resource.read_bytes())


def load_preset_game_corpus_bytes(payload: bytes) -> PresetGameCorpus:
    """Validate pinned resource bytes before decoding any corpus content."""

    observed = hashlib.sha256(payload).hexdigest()
    if observed != PRESET_GAME_CORPUS_SHA256:
        raise ValueError(
            "Preset Game Corpus v1 checksum mismatch: "
            f"expected {PRESET_GAME_CORPUS_SHA256}, observed {observed}."
        )
    return decode_preset_game_corpus(payload, validate_semantics=True)


def decode_preset_game_corpus(
    payload: bytes,
    *,
    validate_semantics: bool = True,
    expected_provenance: dict[str, Any] = EXPECTED_PROVENANCE,
) -> PresetGameCorpus:
    """Decode external candidate bytes through the complete v1 validator."""

    corpus = decode_corpus_document(
        payload,
        expected_provenance=expected_provenance,
    )
    if validate_semantics:
        validate_corpus_semantics(corpus)
    return corpus
