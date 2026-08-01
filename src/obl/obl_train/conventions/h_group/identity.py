"""Static identities shared by every canonical H-Group executable."""

from __future__ import annotations

import hashlib

import jax.numpy as jnp

# This source label names the reviewed compiler-owned Level-1 rule program.  It
# is deliberately not published as the program identity: every numeric, cache,
# and transport surface uses the same content-derived SHA-256 identity.
CANONICAL_SEMANTIC_PROGRAM_SOURCE = "h-group-level-1:observer-replay-exact-v2"
CANONICAL_SEMANTIC_PROGRAM_DIGEST_HEX = hashlib.sha256(
    CANONICAL_SEMANTIC_PROGRAM_SOURCE.encode("utf-8")
).hexdigest()
CANONICAL_SEMANTIC_PROGRAM_ID = f"sha256:{CANONICAL_SEMANTIC_PROGRAM_DIGEST_HEX}"


def canonical_semantic_program_digest() -> jnp.ndarray:
    """Return the fixed-shape 256-bit canonical semantic-program identity."""

    return jnp.asarray(
        tuple(bytes.fromhex(CANONICAL_SEMANTIC_PROGRAM_DIGEST_HEX)),
        dtype=jnp.uint8,
    )
