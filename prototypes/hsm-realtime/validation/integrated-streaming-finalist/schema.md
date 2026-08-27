# Legal-envelope schema v1

The final output is compact JSON with schema identifier
`hsm-integrated-streaming-legal-envelope-v1`. The progress checkpoint uses
`hsm-integrated-streaming-legal-envelope-progress-v1`. Authenticated
process/controller failures use the aligned
`hsm-integrated-streaming-legal-envelope-failure-v1` shape in
[failure-schema.json](failure-schema.json), with `summary`, `games`,
`positive_evidence`, and `valid_row_maxima` all null.

## Status values

- `FINITE_CORPUS_CANDIDATE_WORK_SAMPLE_NOT_LATENCY_OR_PROTECTED_PARITY` is
  emitted only when every positive gate below passes and all controller/worker
  provenance digests agree.
- `FAILED_DIAGNOSTIC_NO_POSITIVE_EVIDENCE` covers semantic invalidity,
  incomplete coverage/game termination, provenance drift, exception, timeout,
  signal, nonzero worker exit, or persistence failure. A supervisor/process
  failure sets `positive_evidence` and `valid_row_maxima` to `null`.

Neither status is a hard-gate qualification status.

## Positive gate

`summary.positive_evidence_gate_passed` is true exactly when:

1. at least one authority-legal alternative was inspected;
2. every row has `valid_input == true`;
3. every requested boundary was observed;
4. every authority certificate passed;
5. incoming archive and retained-state values were unchanged by all
   counterfactual evaluations;
6. every alternative outgoing state was leafwise identical to the selected
   alternative's outgoing state;
7. every declared-complete corpus terminated in both authority and archive
   after exactly its full action sequence;
8. every stage flag is true, including the actual scalar
   `license_semantic_gate_valid`, private state-tree/adoption equality, and
   `same_call_projection_matches`;
9. every valid backend is in `{0,1,2}`, every invalid backend is `-1`, names
   match IDs, and categorical counts cover every valid row;
10. the pure worker-result validator recomputes all legal-set, row, transition,
    corpus, terminal, spec, ownership, and summary relationships; and
11. worker pre-import, worker post-scan, controller pre-spawn, controller
   post-worker, and controller pre-replace manifest coordinates agree.

The process-level status adds provenance and relational validation to the pure
summary gate.

## Per-action row

Each `games[].turns[].alternatives[]` object records:

- coordinate: `selected_action_id`, request target/evidence boundary,
  perspective player, and prepared-boundary active flag;
- public semantic result: `follows`, `violates`, and `valid_input`;
- finalist gates: `action_valid`, `protocol_valid`, `chronology_exact`,
  `direct_context_valid`, `accepted_complete`, `historical_valid`,
  `historical_complete`, `current_complete`, `compact_complete`, and
  `plan_complete`;
- retained-history effects: `used_full_rebuild`, `solved_root_count`,
  `historical_pass_count`, and `disabled_source_count`;
- current/fold effects: `license_count`, `predicate_set_count`, exact
  `rectangle_count`, `scan_cost`, `max_axis_scan_width`, `backend`, fold
  satisfiability, per-classifier universal-rule Violation vector, universal
  final Violation, Follow, and Violation;
- private validation: canonical context, frame match, all-false plan, the
  actual scalar license-semantic gate, program validity, private/public state
  tree-structure equality, private `_adopt_state` leaf equality, and
  `same_call_projection_matches`; and
- `state_sha256` and `state_tree`. The digest includes tree structure, leaf
  paths, dtype, shape, and bytes but remains an index only. The enclosing turn's
  `alternative_states_exactly_equal` is computed by exact pytree structure and
  leaf equality, not digest equality.

Backend IDs are the closed declared set: `-1` unsupported/invalid, `0` scalar,
`1` axis-stream, and `2` pair, with matching `backend_name`. An invalid row
other than `-1`, unknown valid ID, mismatched name, or incomplete count is a
scanner error. `public_rectangle_count` and
`public_scan_cost` preserve the finalist fold output (`-1` when invalid), while
`rectangle_count` preserves the exact pre-pack program count and `scan_cost`
the bounded-prefix diagnostic. Only valid rows may enter supported maxima.

## Per-boundary authority evidence

`authority_certificate` contains the raw 49-bit acting-player mask, protected
validator mask for IDs 0--47, action-set equality, NOOP status, actor and
observer coordinates, full Seat Order, topology, terminal flags, Generation
ID, and turn/archive counters. `accepted_prefix` contains the exact action IDs
before the boundary.

The archive/state before and after counterfactual evaluation are indexed by
typed digests. `counterfactual_inputs_unchanged` requires those immutable
inputs to retain identical typed bytes. Outgoing states use direct leafwise
equality as described above.

## Summary partition

`valid_row_maxima` is either `null` (no valid rows) or maxima computed only
from rows where `valid_input` is true. It covers:

- license and predicate-set counts;
- exact current rectangle count;
- scan cost and maximum axis scan width;
- disabled Source count; and
- historical fixed-point pass count.

Backend routing is reported as `valid_backend_counts`. Invalid rows never
compete for a maximum; their raw count, truncated scan-cost diagnostic,
backend, coordinate, and failed stages appear under `invalid_diagnostics`.

## Completion and corpora

Every game records its external-safe corpus path label, corpus file hash,
canonical action list, independently recomputed action count/digest,
case/game seed, and RNG contract. Presets also record the
protected corpus ID/version; maximum-history games record available corpus
schema/capacity fields.

`completion.complete` requires the entire declared action sequence to execute,
authority/archive terminal true and equal, transition count equal to the
action count, and a terminal final accepted transition. There is no truncation
option. `--inspect-boundaries` changes only which boundaries enumerate every
legal alternative; it never shortens replay.

## Provenance manifests

Every manifest entry has a stable path label, SHA-256, byte size, and one or
more categories. Non-consumed Markdown is retained under `narrative_files`
but excluded from the executable digest because the finalist README is an
actively updated evidence log. The full manifest retains those hashes
separately; the hashed executable coordinate excludes non-consumed Markdown
and includes:

- every scanner Python/JSON source;
- all current-finalist and transitive component Python/JSON files;
- protected HSM Python/JSON and non-Markdown repository contracts;
- only the consumed corpus files;
- all installed JAXMARL Python (including registration and Hanabi) plus
  distribution metadata;
- Git commit, branch, complete porcelain dirty/untracked listing, and tracked
  binary-diff digest; and
- Python executable/version, platform, working directory, and relevant JAX,
  XLA, OpenMP, and TensorFlow environment flags.

The worker additionally records JAX/JAXLIB versions, backend, devices, device
count, and x64 mode after the pre-import manifest succeeds.

The resolution coordinate binds ordered `sys.path`, source-grounded meta-path
finder types, site/user-site state, Python resolution environment variables,
`sitecustomize`/`usercustomize`, all `.pth` inputs, and paired editable-loader
sources. Each provider module must export the exact live finder type at the
recorded qualname, its module spec and loader must agree, and code-bearing
methods must belong to its exact defining-module file/hash. The only additional
code owners accepted are exact pseudo-filename code objects re-resolved through
an exported callable in a loaded module whose spec origin is `built-in` or
`frozen`; arbitrary angle-bracket filenames fail. Their exact filename,
callable identity, module spec, and loader identity are recorded. The worker
privately seals its pre-import manifest and original finder objects.
Post-runtime revalidation requires every non-meta-path resolution field to
remain exact and every original finder object to survive exactly once in
relative order; the zero-input closure accepts no caller baseline. Legitimate
runtime-added finders remain recorded under
`post_import_resolution_observation.meta_path`, together with the recomputable
unnormalized coordinate digest, while the authenticated additive sequence
alone is normalized to the pre-import coordinate. Before positive relay, the
controller re-resolves every recorded absolute path/manifest label,
independently rehashes file-backed provider bytes, and re-resolves every
built-in/frozen callable and loader record. Every serialized finder must then
equal its exact live type record. For a runtime-added provider absent from the
controller, the only fallback is a rehashed `.py` file at the exact claimed
module path beneath authenticated `sys.path`, containing one exact AST class
definition with a finder method at the claimed qualname and using the standard
source loader; borrowed interpreter code is not permitted on this unloaded
fallback. Thus neither a name-only frozen record nor an unrelated rehashed file
can certify an addition. After runtime
import and after the scan, `module_owners_*` maps every loaded JAXMARL,
`llm_hanabi`, protected HSM, and finalist module to an exact manifest label,
hash, and resolved path. The concrete environment class must be owned by the
manifested Hanabi module.

## Pure relational validation

[result-schema.json](result-schema.json) supplies a machine-readable outer
shape. `scanner_validation.py` is the authoritative pure validator for
cross-field facts JSON Schema cannot state. Both worker and controller invoke
it. It independently reconstructs:

- raw-mask and validator-mask legal ID sets, row order/uniqueness/count, NOOP
  exclusion, and the unique accepted ID;
- every request/observer/boundary coordinate and backend ID/name domain;
- selected transition rows, contiguous chronology, pre/post counters,
  archived action IDs, terminal position, and complete terminal owners;
- canonical corpus actions, action/file digests, signed game/profile/attempt
  identity, and requested/observed turn sets;
- private state adoption flags, immutable counterfactual flags, and final
  archive/state/authority/RNG digest presence; and
- imported-module ownership maps and an exact recomputation of `summary` and
  process status; and
- the exact top-level shape, file partitions, role, and recomputed executable
  coordinate of every non-null nested worker and controller manifest; and
- the normalized pre/post worker-manifest pair, source-grounded observed
  runtime finder sequence, retained original-finder ordering, and unnormalized
  post-import coordinate digest.

## Atomic progress and failure

The public progress file is `<output>.progress.json`. The worker checkpoints
only to a fresh path inside the supervisor temporary directory. Each private
checkpoint replaces that worker-owned path atomically and includes attempt ID,
monotonic sequence, manifest digest, event/coordinate, completed
legal-alternative and boundary counts plus their coordinate lists, pending
game count, and current partial rows/transitions.
`prior_inspected_turns` is always a list and
`completed_inspected_turn_count` is checked against its length. The pure
validator rejects cyclic/non-JSON payloads and validates exact coordinate
shapes and ranges, the current legal-row prefix, authority certificate, every
full prior inspected turn, every complete accepted transition, chronology,
certificate/transition roster agreement, terminal position, and the coordinate
projection of those retained objects. For any controller relay, each completed
game passes the same complete-game validator as a positive result, completed
games must be the signed request prefix, and their count must reconcile with
`pending_game_count`. The validator reconstructs the complete ordered global
alternative/boundary projections from those games plus the active next-game
partial. A retained post-game or post-scan partial must instead equal the exact
terminal projection of the last validated completed game. Empty opaque game,
turn, or transition objects are not valid partial evidence.
At worker completion and again in the controller it reconstructs the exact
alternative/boundary coordinate lists and completed-game payload from the
validated result. Only after validating the complete result, the paired
worker-failure/failed-progress handoff, or a controller-wrapped private
checkpoint does the controller create the public progress path. It refuses to
replace a path that appeared after quarantine.

Before launch, stale result/progress files move to recoverable
`.stale-<attempt-id>` siblings. The supervisor runs the worker in its own
process group with a hard timeout. The worker is confined to fresh child and
progress paths inside the signed temporary root; its request and command do not
contain the public progress path. A one-use inherited capability and matching
parent PID gate those private writes. A post-authentication failure records
phase, error, worker PID/return code/signal/timeout, bounded stdout/stderr
tails, progress path/hash/status, the fully validated pre-spawn manifest,
command, and quarantined paths. It never publishes positive maxima. The
controller recursively validates nested failure and complete failed-progress
payloads, authenticates and recomputes their nested manifests, then binds
attempt, manifest, and exact semantic partial projection before embedding or
relaying them.

If timeout, signal, or malformed child handoff prevents the paired worker
failure, the controller reads the private checkpoint before temporary cleanup.
Only a checkpoint that independently passes the same attempt, manifest,
coordinate, row/certificate, full-turn, and transition validation is wrapped
in `checkpoint_failure` and atomically relayed with `status == "failed"`.
Unreadable, malformed, or recursive bytes produce bounded diagnostic metadata
and are not promoted to public progress. Public publication always uses
create-without-replacement after transactional stale quarantine.
