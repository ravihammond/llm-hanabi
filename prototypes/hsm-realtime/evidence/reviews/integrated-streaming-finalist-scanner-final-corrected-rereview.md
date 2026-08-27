# Independent final-correction rereview: integrated streaming finalist scanner

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/scanner_fix4/scanner_final_rereview`, independent of the
scanner author

Prior review: `integrated-streaming-finalist-scanner-third-corrected-rereview.md`,
SHA-256
`641615b143a134842b8aea2e5a94cf7c2b5d08640bc46139189662aaad49cad1`.

Execution boundary: static, source-only inspection. I did not import or run
Python, JAX, JAXMARL, pytest, the scanner, the finalist, or a benchmark. I did
not modify scanner, candidate, protected, corpus, or test files. This review is
the only file I wrote.

## 1. Decision first

**Overall static verdict: PASS. The fourth correction closes both blockers in
the prior review without reopening the earlier manifest, checkpoint-relay,
same-call JIT-source, benchmark-coordinate, ownership, or filesystem-safety
gates. The frozen pure suite is now authorized for serialized execution, but
it is not represented as green because this rereview ran nothing.**

The two decisive corrections are exact:

1. `test_scanner_contract.py` now parses the supervisor source, extracts the
   actual `_run_private_attempt` function, and compares the failure-handoff call
   with the failed-progress create inside that function. It no longer searches
   after `def run_controller`.
2. every private checkpoint that can be relayed by the controller now passes a
   spec-aware validator. That validator reuses the positive-result
   `_validate_game` for every completed game, binds games to the signed request
   prefix, reconciles pending/completed counts, validates active-next-game or
   completed-last-game identity, and reconstructs the exact ordered global
   alternative and boundary projections. A post-game/post-scan partial must be
   the exact terminal projection of the last validated completed game.

The authored pure mutations isolate opaque completed games, game identity,
completed and partial roster/terminal relations, pending counts, active-game
order, missing/reordered post-scan games, both global projections, and an
otherwise semantically valid but nonidentical post-scan partial.

No new source-level blocker was found. The focused JIT node and B0 scanner are
still execution-order NO-GO until the pure nodes actually pass. A green pure
suite would authorize the already-authored focused JIT node; only a green JIT
node plus a final idle-writer hash check would authorize B0.

### 1.1 Fourth-correction matrix

| Requested seam | Static result | Qualification |
|---|---|---|
| Source-order test locates the real call | **PASS** | The AST-selected `_run_private_attempt` segment contains the line-403 handoff call before the line-417 public create. |
| Every relayed completed game is deep-validated | **PASS** | `validate_relayed_checkpoint` invokes the same `_validate_game` used for positive worker results. |
| Signed request prefix and game identity | **PASS** | Completed games zip against the signed prefix; the retained partial is either the next requested game or the last completed game in its exact terminal form. |
| Pending/completed count partition | **PASS** | `pending_game_count == len(requested) - len(completed)` is required. |
| Completed-game roster and terminal semantics | **PASS** | `_validate_game` rechecks turn/transition roster agreement and exact final-only terminal position. |
| Active-partial roster and terminal semantics | **PASS** | The partial validators independently check certificate/transition roster equality, early terminal exclusion, and terminal/pending equivalence. |
| Exact global projections | **PASS** | Ordered alternative and boundary lists are reconstructed from completed games plus the active partial, with no filtering-based remainder left unchecked. |
| Exact multi-game/post-scan retained partial | **PASS** | A retained terminal partial is constructed field-for-field from the last validated game and compared for equality. |
| Focused pure mutations | **PASS at source level** | One positive active-second-game and one positive post-scan fixture precede 13 one-relation negative mutations. They remain unrun. |
| Nested manifest authentication | **PRESERVED PASS** | Every non-null nested manifest still receives full shape/partition/role validation and coordinate recomputation. |
| Timeout/signal/malformed-handoff relay | **PRESERVED PASS** | Both private-checkpoint reads and both failed relays use the signed deep validator before public create. |
| Same-call JIT source | **PRESERVED PASS** | The scanner and focused JIT test hashes are unchanged from the prior review. The node remains unrun. |
| Benchmark coordinate | **PRESERVED PASS** | README and observed `benchmark.py` both pin `9760b75b...`. |
| Ownership/private-worker/no-clobber gates | **PRESERVED PASS** | The relevant scanner, contract, guard, and safety-test hashes are unchanged. |
| File/callable limits | **PASS statically** | All 16 files are at most 1,000 physical lines and every observed callable is at most 100. |
| Pure test authorization | **GO, serialized** | Run the smallest corrected nodes first, then the three pure files in one non-JAX process. |
| JIT/B0 authorization now | **NO-GO pending execution** | Static PASS does not substitute for a green pure suite, focused JIT, and final freeze check. |

## 2. Frozen coordinate

Observed repository coordinate:

- branch `hgroup-ravi`;
- commit `b8cc6b2d1081167dc1232bfc49f4b9442cd52981`;
- protected convention/H-Group source and test diffs: empty.

### 2.1 Complete scanner tree

| File | SHA-256 | Lines |
|---|---|---:|
| `failure-schema.json` | `c64795e32b7abbf7f7bcef4dda17115b10133c126efd96b2260a88b1b205917b` | 43 |
| `README.md` | `2bb107ae430898eae23c1afe7e5055c07f468804df85a3c5d430a647946173a9` | 255 |
| `result-schema.json` | `2880b217bc48639ee019bf8121797b4ca093caf36b5f191a3be6a0b9ee2fbff9` | 99 |
| `scan_legal_action_envelope.py` | `0e34fc2eb1f58a94615501b56d56bbbe0c612d24ba2721efc26d355cd72ac269` | 983 |
| `scanner_contract.py` | `3c57f1ddf6af4891f5b1dae83a446a0327878faef6c437cbf467db9326e36b7b` | 697 |
| `scanner_corpus.py` | `f482a9238bb00aeaaec9d2f9861c637da8c8a98a90e54ad250c3c41e4937eeb4` | 76 |
| `scanner_failure_validation.py` | `5ef85a825ce2c58a4b21e6d066bf88ba90d447e837dad02f312cb45ca353c0a3` | 601 |
| `scanner_guard.py` | `a161c5dda21e78d51c1e687ce6649a2033120a45d8ac4184515f2cde77ce2c4e` | 142 |
| `scanner_records.py` | `6bcfaee6be9cc013db5c0ec09a06c51ebf1dfacb69f427bab6ac2ad6aaf71a89` | 58 |
| `scanner_supervisor.py` | `414bd2d20565e932d3620bd5fd5ed94094897db43a5bd7e04dba058ffa255b00` | 491 |
| `scanner_validation.py` | `c22a2cb7ebc4cbccf5dbb711ca7fd99964d8380033b5090408fe800801a00e6e` | 974 |
| `schema.md` | `87295ec86c278847e155ac92021eb2e621b548a3e99e5f60f0da3b2edd65d2bf` | 228 |
| `test_result_validation.py` | `9205a3643850e8eba28bef497f6e11d90f6e08462f4a00422e7e9bbb81fe48d1` | 818 |
| `test_same_call_state_jit.py` | `acdc957c3cdbf58ada8ec910aec4e5186645dbd1dbf2f140c247a71ac978a4ef` | 86 |
| `test_scanner_contract.py` | `6323ee6578c4eda386116d56d1cabb512d0525e7f5a1997347e884058f275167` | 341 |
| `test_scanner_safety.py` | `e8dca74a5074a97065f116bda9539585b520671303bf090501ae0e1cf3844e08` | 397 |

The scanner, contract, corpus helper, guard, record helper, result schema,
failure schema, focused JIT test, and safety test retain their prior-review
hashes. The fourth correction changes only the documentation, failure/checkpoint
validation path, supervisor call sites, pure result-validation tests, and the
source-order contract test. `manifest_inventory` recursively includes every
Python/JSON scanner file, so `scanner_failure_validation.py` remains inside the
executable coordinate rather than being an unmeasured helper.

### 2.2 Governing finalist pins

| Artifact | Observed SHA-256 |
|---|---|
| finalist `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| finalist `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| finalist `test_integrated.py` | `29453fde810c0937eb806ca56d9a648bb7e4eab26a7fc060dbff168dbb97c0c3` |
| finalist `test_batch.py` | `d30f3fe9c40c0d9f049f6e8ff796e0690e966a2f1c04bbfcb231afb1761b3203` |
| finalist `benchmark.py` | `9760b75b87499352b4501baad5586b98e993725542d762060d44a3919fcfccb3` |

The README's benchmark coordinate is exact at this freeze. Runtime inventory
still hashes the full scanner/finalist/component/protected/corpus closure, so
this narrative pin does not replace executable provenance.

## 3. Source-order blocker is closed

The prior test searched for `_validated_failure_handoff(` only after
`def run_controller`, although the real call is delegated to the preceding
private-attempt helper. That deterministic `ValueError` is gone.

`test_scanner_contract.py:284-293` now:

1. parses the supervisor source with `ast.parse`;
2. selects the top-level function whose name is `_run_private_attempt`;
3. extracts only that function with `ast.get_source_segment`; and
4. requires the handoff call to precede
   `contract.atomic_create_json(progress, failed)` inside that segment.

The actual source positions agree:

- `_run_private_attempt`: lines 378--450;
- `_validated_failure_handoff` call: lines 403--406;
- failed public progress create: line 417; and
- `run_controller`: lines 453--491, no longer used as the search anchor.

The segment contains one relevant handoff call and one failed-progress create,
so the comparison now names the code path it claims to pin. The adjacent worker
source-order check also still names the current create-only child handoff:
`validate_worker_result` precedes
`atomic_create_json(child_path, result)`.

## 4. Signed deep validation of every relayed checkpoint

### 4.1 Common spec-aware entry point

`scanner_validation.validate_relayed_progress` at lines 914--921 is the common
entry point. It first validates the complete signed specification, then applies
the ordinary progress/failure/semantic validator, and finally calls
`validate_relayed_checkpoint` with `_validate_game` as the complete-game
callback.

Every controller path that can publish failed progress reaches that entry
point before create:

- paired worker-failure handoff:
  `scanner_supervisor.py:221-245`, signed validation at line 227, later public
  create at line 417;
- abrupt timeout/signal/malformed-handoff checkpoint read:
  `scanner_supervisor.py:248-263`, signed validation at line 252;
- controller-wrapped private checkpoint:
  `scanner_supervisor.py:289-306`, second signed validation at line 302, public
  create at line 305.

The paired worker-failure path additionally requires the child failure and
failed checkpoint to be exact copies, binds both attempt IDs and the controller
manifest coordinate, requires a nonrecursive complete partial, and checks the
canonical failed sequence projection. Thus the signed validation cannot be
applied to one payload while a different payload is published.

The success path remains separate and stronger: the controller deep-validates
the full worker result and then requires completed progress to be its exact
coordinate/game projection before its create.

### 4.2 Every completed game uses the positive-result validator

`scanner_failure_validation.validate_relayed_checkpoint` obtains
`completed_game_results`, requires a list no longer than the request, and at
lines 368--369 invokes:

```text
validate_game(contract, game, expected, spec)
```

The supplied callback is exactly `scanner_validation._validate_game`, the same
function called for every positive worker-result game at lines 814--815.
Consequently a relayed completed game is not merely a nonempty JSON object. It
must re-establish:

- signed `(kind, seed)` identity and RNG contract;
- signed corpus label/hash, canonical action IDs/count/digest, and corpus-kind
  restrictions;
- one complete transition per corpus action with contiguous counters, exact
  archived action, valid selected row, and terminal only at the final action;
- requested/observed turn identity, complete legal alternatives, exact
  selected transition row, and transition/certificate roster-player equality;
- all completion flags and final transition count; and
- well-formed final archive, retained-state, authority, and RNG digests.

This is deliberately the existing positive-result semantic boundary rather
than a new weaker failure-only approximation.

### 4.3 Prefix, counts, identity, and exact projections

Completed games are paired with `requested_games` in order. Their length is
bounded by the request, and line 371 requires:

```text
pending_game_count == len(requested) - len(completed)
```

The retained event coordinate must identify either:

- `requested[len(completed)]`, the active next game; or
- `requested[len(completed) - 1]`, the last completed game.

For an active next game, the already-semantic-validated partial contributes its
full retained turn/current-row and transition projections. For the last
completed game, the event must be `boundary_accepted`, the coordinate must be
the last transition, and the partial must exactly equal a newly constructed
terminal projection containing:

- full executed/corpus counts and zero pending actions;
- the validated game's complete inspected turns and count; and
- the validated game's complete accepted transitions.

Finally, the validator compares the entire global alternative and boundary
lists with the reconstructed ordered lists. This is stronger than the earlier
per-current-game filtered comparison: no coordinate belonging to a completed
game can be altered, omitted, reordered, or replaced by an unrelated game
while preserving a valid relay.

The last-game branch is necessary for real writer timing. The worker retains
the terminal `boundary_accepted` event/partial, then appends the completed game
and decrements `pending_game_count` without emitting another event. The same
shape persists through post-scan manifest work and into `worker_complete`.
The exact last-game projection therefore covers both between-game and final
post-scan failure points without inventing an unsupported event type.

### 4.4 Current partial semantics remain complete

The correction preserves the prior semantic validation of the active partial:

- every retained transition is complete and chronological;
- every retained inspected turn is complete and ordered;
- its selected row equals the corresponding transition evaluation;
- transition and authority-certificate roster players are equal;
- a legal-alternative event contains exactly the authority-mask legal prefix;
- an accepted-boundary event excludes earlier terminal transitions and requires
  the last transition to be terminal exactly when no actions remain; and
- per-game coordinate projections exactly match retained rows/transitions.

The new global validator composes with these checks; it does not replace them.
Thus active-second-game evidence receives both deep local semantics and exact
multi-game global placement.

## 5. Focused pure mutation coverage

`test_result_validation.py:459-502` builds two signed games plus two positive
checkpoints:

- one completed first game followed by an active second-game legal alternative;
- two completed games with the retained terminal second-game partial, matching
  the actual post-game/post-scan writer shape.

The positive test sends both through `validate_relayed_progress`. The
parameterized negative test then applies one mutation at a time:

1. replace a completed game with an opaque object;
2. alter a completed game ID;
3. break completed transition/certificate roster agreement;
4. move the completed terminal flag away from the final position;
5. break the pending/completed partition;
6. move the active partial outside signed request order;
7. remove the final completed game from post-scan evidence;
8. reverse completed-game order;
9. reverse the exact global alternative projection;
10. substitute one completed-game boundary coordinate;
11. alter both linked copies inside an otherwise locally valid post-scan
    partial so only exact equality to the completed game catches it;
12. break active-partial roster agreement; and
13. break active-partial terminal position.

The projection mutations preserve list lengths and uniqueness; the post-scan
partial-copy mutation preserves its internal turn/transition selected-row
equality. They therefore exercise the intended new relations rather than only
failing an unrelated shallow shape check. These tests are well targeted, but
they are authored source, not runtime evidence.

## 6. Earlier gates remain closed

### 6.1 Nested manifests and recursive failure handoff

Every non-null worker or controller manifest still passes
`_validate_serialized_manifest` with its exact role and then
`_manifest_coordinate`. The serialized validator checks complete fields,
every file record, executable/narrative partitions, invocation/timestamp, and
the recomputed seven-field coordinate digest. The nested handoff still binds
the failed progress manifest to the independently authenticated controller
coordinate and recursively prevents positive fields or inconsistent failure
copies.

The worker's observed pre-import coordinate is intentionally allowed to differ
from the controller coordinate when that drift is the failure cause; its own
manifest remains internally authenticated.

### 6.2 Relay retention and public no-clobber

`_run_private_attempt` retains one enclosing `BaseException` handler around
worker supervision, paired-handoff validation, and success publication. It
attempts the private-checkpoint relay before control exits the temporary
directory. Invalid private bytes become only bounded diagnostics.

Worker-owned child/progress paths remain fresh, distinct, signed paths directly
inside the temporary root. No public progress path enters the worker request.
Only the controller creates public progress/result files, using
create-without-replacement after transactional stale quarantine. Repository,
`.git`, finalist, protected HSM, corpus, JAXMARL, symlink-alias, and
post-quarantine sentinel protections remain pinned by unchanged source/safety
hashes.

### 6.3 Same-call JIT source and target ownership

The scanner's same-call source is unchanged. It still reconstructs private
adoption, reduces device equality leaves with `jnp.all(jnp.stack(...))`, and
serializes scalar device flags for state-tree structure, exact adoption, and
the whole same-call projection. The focused authentic B0 test still invokes
the exact public finalist scalar seam and checks those three device booleans
after synchronization.

The scanner target remains exact-path `integrated.py` at `4decfb88...`.
Imported finalist, JAXMARL, `llm_hanabi`, protected HSM, and concrete Hanabi
class owners remain tied to executable-manifest labels and hashes before and
after scanning. No predecessor or benchmark-only seam enters selected-action
evaluation.

## 7. Physical limits and standards

All scanner-tree files remain below the repository's 1,000-line ceiling. The
largest is `scan_legal_action_envelope.py` at 983 lines; the next largest is
`scanner_validation.py` at 974.

The maximum observed callable is `_run_worker`, lines 820--919, at exactly 100
physical lines. Other near-limit callables remain within the bound:

- `_scan_game`: 99 lines;
- `scanner_validation._validate_row`: 98 lines;
- `scanner_validation._validate_certificate`: 98 lines;
- `test_result_validation._valid_fixture`: 97 lines; and
- `scanner_failure_validation.validate_failure`: 87 lines.

The new relay helpers and tests use Google-style docstrings. The split failure
validator keeps both files below 1,000 lines and is itself inside the scanner
manifest. No production or protected file changed.

## 8. Safe execution order

The static blockers are closed, so the next permissible sequence is:

1. run only
   `test_scanner_contract.py::test_worker_and_controller_both_apply_pure_result_validator`;
2. run the positive multi-game/post-scan relay node and its 13 deep mutations,
   together with the already-authored nested-manifest and abrupt-relay nodes;
3. run the three pure scanner files together in one permitted non-JAX pytest
   process;
4. because the next gate is JAX-marked, run the repository-prescribed JAX
   version check;
5. run only
   `test_same_call_state_jit.py::test_authentic_b0_same_call_jit_adopts_exact_private_state`
   in one isolated JAX pytest process;
6. with all source writers idle, rehash every scanner, candidate, corpus, Git,
   and environment coordinate; and
7. only then run the supervisor-owned preset B0 diagnostic to fresh `/tmp`
   result/progress paths in its own process.

Any failure stops escalation and invalidates downstream authorization. A green
B0 result would remain an untimed finite-corpus current-finalist work sample.
It would not establish latency, memory, protected selected-action parity,
universal reachable-state coverage, or parallel JAX execution.

## 9. Disposition

Retain the fourth correction. The exact source-order pin and signed deep
multi-game relay validator close the two blockers in the prior review. There is
no remaining static reason to withhold the serialized pure-test phase at these
hashes. Do not cite the pure suite, focused JIT, or B0 as passing until each is
actually executed in the stated order and the governing coordinate remains
stable.
