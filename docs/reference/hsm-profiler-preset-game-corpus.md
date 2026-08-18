# HSM profiler Preset Game Corpus

Preset Game Corpus v1 is trusted package-owned input to Selected Rollout
Timing. Its corpus ID is `willflame_hgroup_level1_5p_v1`. It contains exactly
ten complete five-player Willflame H-Group Level-1 games at Run Seed 0, Game
Indexes `0..9`, and Game Seeds `0..9`, with at least two distinct natural
history lengths.

## V1 document schema

The canonical JSON root is closed: unknown, missing, duplicate, mistyped, or
Boolean-as-integer fields fail validation. Its identity fields are
`document_schema_version: 1`, `corpus_schema_version: 1`, the corpus ID, Run
Seed 0, game count 10, player count 5, the Canonical Action schema, Game Seed
contract metadata, provenance, and the ten game entries.

The Canonical Action schema is
`jaxmarl_hanabi_5p_natural_actions_v1`. Natural stored histories contain 1
through 72 accepted IDs in `0..47`. ID 48 (NOOP), a Willflame END marker, and
execution padding are forbidden.

Each game entry has a schema version, stable corpus case ID, matching Game
Index and Game Seed, a Seeded Initial Layout, a natural history, and terminal
facts. The layout contains the resolved 50-card Deck Order and five-player Seat
Order. The history contains its schema ID, action count, and ragged Canonical
Action ID sequence; it is never padded in the artifact.

Terminal facts record authority and Canonical Transition counts, raw JAXMARL
score, physical fireworks score, five firework heights, information and life
tokens, remaining deck count, raw last-round count, independent life/fireworks/
deck terminal causes, and terminal state for both raw Game Authority and
`CanonicalReplay`.

## Game Seed and provenance contract

Every game uses the JAXMARL Seed Contract exactly as
`direct env.reset(key_from_game_seed(game_seed))`. A Game Seed is not split
before reset and batch width cannot alter its Deck Order or Seat Order. Physical
seats are preserved while Seat Order maps those seats to stable Roster Players;
participant order is not deck order.

The closed generation and dependency provenance pins the clean source revision,
generator ID/version and UTC generation time, Willflame revision and bot
version, Node version, JAX and JAXLIB versions, JAXMARL version and revision,
PRNG implementation, reset-contract string, topology, variant, convention and
level, and seat-shuffle setting. Changing any provenance field invalidates v1.

## Generation and publication

Generation uses offline five-player native self-play with the pinned Willflame
bot. It requires no Hanabi.live client, network game, trained policy, or live
service. For each Game Seed, the generator resolves the layout, direct-resets
Game Authority, maps physical seats to Roster Players, runs H-Group Level-1
self-play, and removes exactly one final Willflame END marker rather than
translating it to NOOP.

The resulting natural actions are converted to Canonical Action IDs and
replayed through the same raw Game Authority plus `CanonicalReplay` transition
seam used by the profiler. Native and authority physical scores must agree.
Generation produces temporary candidates only: all ten games validate before
publication. A complete canonical candidate is validated again, flushed, and
published by atomic promotion, so a skipped, partial, or invalid generation
cannot replace the package artifact.

## Installed runtime loading

The installed process treats the committed action sequences as trusted project
data. Its narrow loader accepts the requested game count, JSON-decodes the
packaged document, and materializes only that ordered prefix. Case ID, Run Seed,
Game Index, and Game Seed are derived from corpus identity, ordering, and the
JAXMARL Seed Contract.

The installed path does not compute a SHA-256 digest, invoke strict schema or
provenance validation, reconstruct Seeded Initial Layouts, compare stored
terminal facts, or semantically replay any game before preparation. Both
HSM-enabled and HSM-disabled timing use this same loader.

Execution remains fail-closed where production truth is established. Each
requested Canonical Action ID passes through Game Authority and
`CanonicalReplay`; legality, Replay Boundary chronology, owner consistency,
terminal-action recording, terminal completion, and inactive-lane freezing are
checked from the actual run.

## Immutability and regeneration

The committed v1 bytes remain authoring input. Editing corpus membership, Run Seed,
Game Indexes or Game Seeds, histories, layouts, provenance, expected terminal
facts, or their canonical encoding requires a new corpus version with a new
resource name, corpus identity/version contract, and pinned SHA-256. Maintainers
must regenerate all games through the offline workflow, validate the complete
candidate before publication, and update consumers explicitly; an in-place v1
checksum update is not a regeneration strategy. These authoring assurances are
not installed-command startup work.
