# HSM profiler Preset Game Corpus

Preset Game Corpus v1 is the package-owned immutable input to Selected Rollout
Timing. It contains the ten complete five-player Willflame H-Group Level-1
games at Game Seeds and Game Indexes `0..9`.

Each entry records its resolved Deck Order, Seat Order, natural ragged sequence
of accepted Canonical Action IDs, and expected terminal facts. Stored histories
contain no NOOP, Willflame END marker, or execution padding. The artifact also
records generation and dependency provenance and is protected by its loader's
versioned checksum.

Validation re-derives the Seeded Initial Layout, checks every action against
pre-action Game Authority legality, and advances Game Authority and
`CanonicalReplay` exactly once per accepted action. Every nonfinal action must
remain nonterminal, the final action must terminate, and re-derived layout and
terminal facts must match exactly. Any defect fails the whole workload.

Changing corpus membership, seeds, histories, layouts, provenance, or expected
facts requires a new corpus version.
