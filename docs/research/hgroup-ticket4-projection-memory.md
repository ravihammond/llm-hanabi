# Ticket 4 projection memory reductions

The user's strict order of 2026-10-03 defers this work to 4.38–4.46, after every
criterion 4.01–4.37 is complete and verified. Follow the
[master checklist](hgroup-tickets-4-5-checklist.md) and
[updated objective](hgroup-tickets-4-5-goal-objective.md) for the current criterion.
Optimization proposals below are historical, not the next authorized work.
The last measured [later-source checkpoint](hgroup-ticket4-dependent-prefix-counters.md#later-fixed-reader-sources-integrated-extension)
passes all eight cases, with selected peak 699,816 and catalogue peak 566,600
bytes. It is integrated; targeted correctness tests pass and protected
verification completed with 8,803 individually reviewed differences and zero
replay errors; it did not establish a clean pass. The subsequent actor-prefix
feature is correctness-tested but intentionally unmeasured. The records below
describe preceding checkpoints.

The [hidden terminal-reader checkpoint](hgroup-ticket4-hidden-terminal-prefix.md)
is integrated from four frozen runtime files. All eight resource cases pass:
selected temporaries peak at 699,416 bytes and catalogue at 566,328 bytes.
Persistent fields and argument/output/alias sizes are unchanged. Twenty-three
counter oracle cases, four NAND controls, four retained-prefix controls, and
four main-import production cases pass. The controlled overflow case now
decodes 63 outcomes instead of 378. Protected verification exits 1 with 8,803
freshly reviewed differences and zero replay errors; all 169 selected verdicts
remain unchanged. The complete report equals the previous checkpoint, but the
separate clean-pass requirement remains open. No new timing claim is made.

The [dependent live-prefix counter checkpoint](hgroup-ticket4-dependent-prefix-counters.md)
is integrated from the exact seven runtime files passing all eight resource
cases. Selected temporaries peak at 699,880 bytes and catalogue at 566,920 bytes.
Persistent fields and argument/output/alias sizes are unchanged. The linked
record includes failed probes, the control-tuple allocation diagnosis, exact
counter/flag packing, behavior tests, and the remaining unsupported shapes.
All seven main production cases and the fixed-revision size check pass. Protected
verification exits 1 with 8,803 freshly reviewed differences and zero replay
errors; all 169 selected verdicts remain Follow without Violation. The linked
record distinguishes saved witnesses from new compiler evidence. A clean pass
remains unmet, and no timing claim is made.

The [prefix-reader and self-observer checkpoint](hgroup-ticket4-prefix-reader-overlap.md)
is integrated from the exact three runtime files measured in all eight resource
cases. Selected temporaries peak at 690,400 bytes and catalogue at 559,992 bytes,
respectively 200 and 96 bytes above the multiple-singleton checkpoint. Persistent
fields and argument/output/alias sizes are unchanged. The linked proof records
the complete allocation table, focused tests, preserved unsafe-overlap and
hidden-duty controls, and remaining dependent-prefix obligations. All four main-workspace
behavior cases pass. Protected verification exits 1 with 8,803 individually
reviewed differences and zero replay errors; all 169 selected verdicts remain
Follow without Violation. The linked note records the fresh complete audit and
the limits of saved witness evidence. A clean pass remains unmet, and no new
timing claim is made.

The [multiple singleton requirements](hgroup-ticket4-positive-priority-next-step.md#multiple-singleton-requirements)
extension is integrated from the exact three runtime files measured in all
eight resource cases. Selected temporaries peak at 690,200 bytes and catalogue
at 559,896 bytes. The existing record gains a fourth word to hold up to four
required identity predicates sharing an original source cohort. The linked
note records the complete allocation table, proof, production RED/GREEN cases,
H4 query checks, and thirteen passing compatibility cases. All five
main-workspace production cases pass. Exact persistent sizes pass at
6,668 / 7,473 / 7,890 / 8,694 bytes for 2–5 players. Protected verification
exits 1 with 8,803 individually reviewed differences and zero replay errors;
all 169 selected verdicts remain Follow without Violation. The linked note
records the fresh complete audit and the limits of saved witness evidence.
The clean-pass requirement remains unmet, and no new timing claim is made.

The [singleton witness extension](hgroup-ticket4-positive-priority-next-step.md#next-extension-one-required-live-witness-shared-by-broader-domains)
is integrated after all eight resource cases passed. It broadens the exact
quota-and-positive-absence predicate without adding state. Every allocation
category and persistent size is unchanged from the nonfocus omission checkpoint
below; the linked table records generated-code sizes. All eight main-workspace
behavior cases pass, including source removal and fresh draws. Protected
verification exits 1 with 8,803 individually reviewed differences and zero replay
errors; all 169 selected verdicts remain Follow without Violation. The linked
note records the fresh complete audit and its evidence limits. The clean-pass
requirement remains unmet.

The [nonfocus omission extension](hgroup-ticket4-live-prefix-next-step.md#nonfocus-omission-extension)
is integrated after all eight resource cases passed. It permits the existing
exact independent-prefix fold when an omitted card is not any active conditional
Route's focus. Every argument/output/temporary/alias allocation and persistent
state size is unchanged from the positive-priority checkpoint below. The linked
note records the new generated-code sizes and behavioral evidence. All three
integrated omission tests and all eight final-source memory checks pass.
Protected verification exits 1 with 8,803 individually reviewed differences
and zero replay errors. All 169 selected verdicts remain Follow without
Violation. The linked note records the fresh full audit and its evidence limits;
the clean-pass requirement remains unmet.

The latest [positive-priority checkpoint](hgroup-ticket4-positive-priority-next-step.md)
is integrated after all eight selected/catalogue resource cases passed. Its
selected peak is 687,480 bytes and catalogue peak 559,112 bytes. One additional
packed truth word per retained event supports combined copy quotas and source
absence; retaining two exact cross-identity checkpoints instead of three recovers
the required temporary headroom. The linked note records all buffer categories,
the earlier failed probes, and the bounded recomputation proof. Main-workspace
selected behavior and exact persistent sizes pass: 6,468 / 7,073 / 7,290 / 7,894
bytes for 2–5 players. Protected verification exits 1 with 8,803 individually
reviewed differences and zero replay errors. All 169 selected verdicts retain
Follow=true and Violation=false; the linked checkpoint records the complete
fresh audit and its limits. The clean-pass requirement remains unmet.

The preceding [non-self observation-request checkpoint](hgroup-ticket4-live-prefix-next-step.md#non-self-observation-request-extension)
is integrated and passes all eight resource cases. Its selected peak is
698,632 bytes and catalogue peak 565,912 bytes; persistent sizes are unchanged.
Selected allocations equal the preceding earlier-cohort, Boolean-prefix, and
visible-deferred checkpoints. Catalogue temporaries increase by 600 bytes for
2–4 players and 584 bytes for five players; the linked table records every
allocation and generated-code measurement.
The preceding independent-live-prefix checkpoint peaked at 698,472 selected bytes.
The intervening [count-limit inference checkpoint](hgroup-ticket4-masked-count-next-step.md#integrated-compiler-measurements)
peaked at 693,576 selected bytes. The table below records the preceding
memory-only checkpoint and its optimization history.

The reviewed seven-file memory change is now integrated. All eight existing
selected/catalogue resource cases pass under the ordinary CPU compiler settings
(`XLA_FLAGS` absent), run serially in one explicitly selected test file. The
largest temporary allocation is 693,528 bytes, below the strict 700,000-byte
ceiling. Persistent state remains 6,268 / 6,673 / 6,690 / 7,094 bytes for 2–5
players. These are checkpoint results; later inference changes require fresh
resource validation. Whole-call timing, final bounded inference, and protected
clean-pass acceptance remain separate outstanding requirements.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Selected | 26,202 | 6,495 | 639,112 | 0 | 2,755,336 |
| 3 | Selected | 28,819 | 6,900 | 693,528 | 0 | 2,763,320 |
| 4 | Selected | 29,288 | 6,917 | 598,120 | 0 | 2,506,984 |
| 5 | Selected | 31,464 | 7,321 | 667,928 | 0 | 2,523,432 |
| 2 | Catalogue | 13,797 | 28,213 | 516,560 | 0 | 1,895,608 |
| 3 | Catalogue | 15,416 | 42,076 | 559,024 | 0 | 1,896,088 |
| 4 | Catalogue | 15,685 | 55,401 | 428,064 | 0 | 1,661,680 |
| 5 | Catalogue | 17,063 | 69,193 | 477,304 | 0 | 1,677,728 |

The test log is `/private/tmp/hgroup-ticket4-folded-warmup/resource-tests.log`
(8 passed, 5 deselected, 713.42 seconds). The integration patch and its original
workspace hashes are retained beside it. All seven integrated source files
were checked byte-for-byte against the tested candidate. The experiments below
record how this result was reached; their intermediate failures are retained.

## Earlier checkpoints and experiments

The five-player selected-step resource test uses the ordinary compiler settings
and reports actual executable allocations. The measurements below have one game,
31,464 argument bytes, 7,321 output bytes, and zero alias bytes. Persistent HSM
state is 7,094 bytes. Temporary memory must be strictly below 700,000 bytes.

| Source checkpoint | Temporary bytes | Result |
| --- | ---: | --- |
| Cross-identity checkpoint reconstruction | 1,021,776 | Fails |
| Historical completed-set prefix factors | 1,020,656 | Fails |
| Tiled references and stable-card promise lookup | 970,800 | Fails |

These are CPU compiler measurements, not GPU measurements or per-call timings.
The diagnostic preserves inherited compiler settings. In these runs `XLA_FLAGS`
was absent; the profiler CLI separately configures its documented defaults.
The resource gate has not been relaxed or replaced with a source estimate.

## Allocation evidence and changes

The original executable contains a 65,536-byte candidate/reference comparison,
a 51,200-byte frame-expanded scatter-index array, and large conditional-response
arrays (including 51,200-byte support and 40,960-byte intermediate arrays).
Serialized allocation evidence is retained under
`/private/tmp/hgroup-ticket4-selected5-memory/`.

`observer_state._constant_references` now visits at most four queried cards at a
time. Every query still examines every Route, historical stage, and original
candidate. This changes only the queried-card axis; repeated IDs receive the
same repeated answers and negative/padding IDs receive zero memberships.

`promise_frames._frame_promises` now uses the shared stable-card position map
and gathers each frame's promise flags at those positions. Absent IDs are masked
after the safe gather. For the documented unique current-card registry, this
selects exactly the element the former scatter wrote at that stable ID.

A further experiment streamed conditional-response calculation over observer
variants within each game, preserving all five output leaves and the original
membership, physical visibility, waiting, blocker, and supplier calculations.
All five conditional-Finesse lifecycle tests passed. However, compiled temporary
memory was 970,320 bytes, only 480 bytes below the simpler lookup version.
That extra loop was removed: it does not justify its added code and scheduling
work. That checkpoint retained the 970,800-byte implementation. The
protected verifier exits 1 with 8,803 differences and zero replay errors. Its
complete 17,160-line report matches the reviewed NAND checkpoint byte for byte.
Fresh category auditing checks 3,442 cards and 6,884 field additions, with zero
failed card checks and the same 17 separately witnessed category exceptions.
This remains an unmet clean-pass requirement, not blanket acceptance.

Independent review reread all 17,160 lines and matched every keyed difference:
6,884 required additions, 1,845 exact partitions, 17 witness-supported category
corrections, 14 other justified fields, 31 side warnings, and 12 Minimum Value
diagnostics. It rechecked the 45 saved assignments for the 17 exceptional cards
and protected-snapshot context for all 43 side/value changes. All 169 selected
actions retain Follow=true and Violation=false. The existing witness files and
individual semantic explanations are indexed in the main validation notes.
These saved witnesses check captured production constraints rather than
independently proving the entire current compiler; that limitation remains.

## Logs

- `/private/tmp/hgroup-ticket4-checkpoint/selected-memory.log`
- `/private/tmp/hgroup-ticket4-prefix-selected-memory.log`
- `/private/tmp/hgroup-ticket4-small-lookups-memory.log`
- `/private/tmp/hgroup-ticket4-response-variants-tests.log`
- `/private/tmp/hgroup-ticket4-response-variants-memory.log` (withdrawn experiment)
- `/private/tmp/hgroup-ticket4-prefix-lookups-verifier.log`
- `/private/tmp/hgroup-ticket4-prefix-lookups-category-audit.json`

Neither these local workspace reductions nor the prefix change establishes the
remaining complete actor-predicate, relationship-closure, or whole-turn bounds.

## Isolated staged-projection experiment

An isolated `action_projection.project_response_boundary` change replaces its
two-phase loop with one original projection and a conditional prospective
projection. The changed-response predicate and exact cache are preserved. The
second iteration's unused passed-state calculation disappears. This reduces
selected-five temporaries to **835,608 bytes** with 2,488,384 generated-code
bytes; argument/output/alias/state bytes are unchanged. Preparation took about
90 seconds with an enabled shared cache, not a separately certified empty-cache
cold measurement. This remains above the hard temporary ceiling.

All four selected-boundary context cases pass against the isolated source.
Their action-specific reference needed maintenance: its old construction left
`established_play_cards` and `actor_play_proof_masks` absent while production
now computes them. The unchanged workspace reproduced the same structural
failure. The reference now calculates these public permission facts on its
independent action-specific geometry, preserving comparison of every field.
Logs and artifacts are under `/private/tmp/hgroup-ticket4-boundary-measure/`.
This measurement preceded the final combined integration above.

A second isolated change stages the observer and owner proofs directly through
the existing `repair_query_frame` calculation. Only observer identity masks,
feasibility, and overflow pass between the proofs; complete self notes,
candidates, and matching witnesses are not retained for the owner. A distinct
omitted-target query still recomputes its self proof from the original frame,
with the same target omitted, before transferring those three facts.
Same-owner queries inherit none of the earlier proof's masks or failure flags.
Final overflow clearing is unchanged. This combined candidate measures
**741,232 temporary bytes**, with 2,696,248 generated-code bytes and unchanged
argument/output/alias/state sizes. Its preparation took about 94 seconds under
the same shared-cache settings. Evidence is under
`/private/tmp/hgroup-ticket4-two-stage-measure/`.

Repeating the optional response-variant loop on this candidate measures 739,328
bytes, only 1,904 bytes less. It still does not justify adding that loop. The
simpler two-stage candidate stayed isolated pending behavioral validation and
further peak-allocation analysis. No resource ceiling has been satisfied yet.

A third isolated change keeps bank-derived preparation inside each Route
owner's workspace with the existing batching-safe compiler barrier. It leaves
all values and observer/game axes unchanged. Combined with the two staged
projections, it measures **731,256 temporary bytes**, still 31,256 above the
ceiling. Persistent, argument, output, and alias sizes are unchanged; generated
code is 2,643,032 bytes. Evidence is under
`/private/tmp/hgroup-ticket4-owner-workspace-measure/evidence/`.
All five grouped-omission parity cases pass against this candidate, comparing
alternatives, direct facts, guards, implied guards, and overflow with independent
complete traversals. This does not yet establish whole-game equivalence.
Two production conditional-Finesse lifecycle cases also pass: a later clue
removes an original response candidate, and answering an independent Finesse
advances the separate conditional wait. The logs are `omission-tests.log` and
`response-tests.log` in the same experiment directory.
The selected query-cache case passes as well: complete engine and HSM update
leaves agree with uncached owner-query evaluation across a successful play,
replacement draw, and following clue. Its isolated process took approximately
eleven minutes, including both compilations; this is a validation duration,
not synchronized HSM latency or a certified cold compilation measurement.
The log is `cache-tests.log` in the same directory.

The compiler's allocation map shows why another owner-loop barrier is not the
next priority: that loop's tuple has already fallen from 796 to 114 entries.
The new high-water mark is the 347-entry loop in
`selected_evaluation._evaluate_actions`, at offset 728,480 plus 2,776 bytes.
Its carried action evidence and hoisted immutable inputs are the next measured
target. At that point the candidate was isolated and workspace runtime was unchanged.

Separating the final selected-action calculation from the alternatives loop
was also measured and rejected. Although it removes 23,714 bytes of carried
evidence, compiled temporary memory rises to **965,608 bytes** and generated
code to 3,222,416 bytes. Preparation takes 135 seconds with the same shared
cache. Source review found equivalent original-action, legality, pending
confirmation, and mixed-game semantics, but the larger compiled allocation
does not justify keeping the experiment. Artifacts remain under
`/private/tmp/hgroup-ticket4-action-stage-measure/evidence/`; the best isolated
candidate at that point remained 731,256 bytes with the shared action evaluator.

Keeping that shared evaluator but adding a cursor/boundary compiler barrier
inside its action loop also increases memory: **778,320 temporary bytes** and
2,648,400 generated-code bytes. This experiment is rejected too. Its artifacts
are under `/private/tmp/hgroup-ticket4-action-barrier-measure/evidence/`.
Compiler barriers are not assumed to save memory merely because they prevent
hoisting; only measured reductions are candidates for integration.

The exact two-player selected resource test also fails on the best isolated
candidate: **864,536 temporary bytes**, 26,202 argument bytes, 6,495 output
bytes, zero aliases, and 2,910,672 generated-code bytes. Its five-card hand
geometry exercises the larger cross-identity frontier. The log is
`/private/tmp/hgroup-ticket4-owner-workspace-measure/selected2-memory.log`.

Reconstruction of the five-player heap simulator trace finds 553,208 live array
bytes at the cross-identity merge during local-block reconstruction; tuple
allocations are outside that trace. At that moment three 40,960-byte conditional
response arrays, two 25,600-byte card-note arrays, five 10,240-byte conditional
arrays, four 7,104-byte checkpoint/local arrays, and five 4,224-byte merge scratch
arrays coexist. This explains why a tuple's highest offset alone was an
insufficient diagnosis. Forward merge scratch is the next exact reduction to
test, using independent destination subsets rather than one global sort.

The first isolated bucket implementation passes four independent oracle
configurations, covering 32 frames. It partitions every forward transition by
its destination observer subset and preserves the old reverse geometry and
witness order. Proper-subset sorting needs 128 candidates at H=4 or 704 at H=5,
instead of 1,056 or 7,744. The full subset still checks each original transition,
then ORs its actor words because all surviving canonical residual keys coincide.
Independent source and host-geometry review checked the transition bijection
for widths zero through five, padding, absent cards, and zero reachability.

Full selected compilation measures **741,912 bytes for five players** and
**706,344 for two players**. Both still fail. The two-player saving is 158,192
bytes relative to the preceding isolated candidate; five players instead cost
10,656 additional bytes. Argument, output, alias, and persistent sizes are
unchanged. Artifacts and the exactness proof are under
`/private/tmp/hgroup-ticket4-forward-buckets/`. Additional loop overhead is under
investigation; the change is not integrated or treated as resource acceptance.

The next isolated candidate flattens bucket traversal into one tile loop, with
one transition-composition callsite for proper and full destination subsets.
All four small-assignment oracle configurations pass, as does an additional
five-values-per-observer-card case with pair exclusions across all five cards.
The latter checks 3,125 assignments independently. Reverse traversal and
witness order remain unchanged. Source review finds every old transition once
in its destination bucket, with exact empty and padding handling. Evidence is
under `/private/tmp/hgroup-ticket4-flat-buckets/`.

A compact pending-response representation then shares each Route's arbitrary
uint32 identity mask across its variant/owner frames. It retains the original
required-presence Boolean separately from IDs, so existing ID-only role filters
cannot change the logical masks. Per-game normalization keeps inactive games
empty in mixed batches. Public conditional projection and generic resolved-clue
records retain their existing constructors and arrays. All five conditional
projection cases pass, including a new explicit multibit-mask case; independent
source review finds compatible consumers and equivalent logical fields.

The combined flat-bucket/compact-response candidate measures **700,952 temporary
bytes** for five-player selected compilation. This is still **952 bytes above**
the strict ceiling and is not accepted. Argument/output/alias/persistent sizes
remain 31,464 / 7,321 / 0 / 7,094 bytes; generated code is 2,535,640 bytes.
Preparation takes 107.43 seconds using the enabled shared cache, not a certified
cold run. Artifacts and the compact-record equivalence proof are under
`/private/tmp/hgroup-ticket4-compact-pending/`. These runtime changes remain
isolated at that point; workspace selected-five storage was still 970,800 bytes.
The same candidate's two-player selected compilation uses **705,544 temporary
bytes**, so it also fails. Its argument/output/alias/persistent sizes are
26,202 / 6,495 / 0 / 6,268 bytes, generated code is 2,838,104 bytes, and shared-cache
preparation takes 111.92 seconds. No synchronized game call was timed by these
compiler inspections.

An additional checkpoint candidate retains only boundaries 5/10/15/20, rebuilds
the constant boundary zero, and consumes terminal boundary 25 before the reverse
sweep. Local reconstruction retains six key rows but only the five source-word
rows that reverse recovery reads. All five oracle cases pass, and independent
review confirms unchanged feasibility, empty-identity handling, and witness
order. The same 25 initial and 25 reconstructed forward steps remain.
Despite a nominal 5,920-byte H4 payload saving, five-player compilation instead
uses **701,400 temporary bytes** (448 more than the preceding candidate), with
2,522,872 generated-code bytes. Shared-cache preparation takes 107.87 seconds.
This remains a failed isolated experiment; source payload counts do not
establish peak allocation. Artifacts are under
`/private/tmp/hgroup-ticket4-trimmed-checkpoints/`.
For two players the same checkpoint change does reduce the compiled peak to
**672,040 temporary bytes**, below the ceiling for this operation and geometry.
Argument/output/alias/persistent sizes remain 26,202 / 6,495 / 0 / 6,268 bytes;
generated code is 2,768,680 bytes and shared-cache preparation takes 109.64
seconds. The five-player failure means the combined candidate still does not
satisfy the all-geometries resource criterion.
Three-player selected compilation fails at **746,440 temporary bytes**. Its
argument/output/alias/persistent sizes are 28,819 / 6,900 / 0 / 6,673 bytes;
generated code is 2,773,512 bytes, with 110.98 seconds of shared-cache
preparation. Hand width alone therefore does not identify the largest complete
projection: this geometry combines H5 cross-identity scratch with more owner
frames than the two-player case.

The three-player heap trace reaches 562,550 live array bytes during cross-identity
block reconstruction. Its array allocation ends at 565,169 bytes; tuple/control
allocations account for the remaining 181,271 bytes. At the peak, two 24,576-byte
conditional-response masks coexist: the original published projection and a
required-mask expansion before keyed lookup. Two 19,200-byte card-note arrays,
40,368 local key bytes, 33,640 local word bytes, two 26,912-byte interior banks,
and seven 6,728-byte frontier/copy arrays also remain live.

The next isolated change splits native original conditions after response
priority and passed-state calculation. IDs, blockers, and one arbitrary shared
Route mask reconstruct the exact public arrays after prospective projection.
The temporary missing condition field stays private and is restored before
either branch returns. All four selected-boundary context cases pass; source
review verifies both branches and the native shared-mask premise. This candidate
is under `/private/tmp/hgroup-ticket4-boundary-conditions/`.

On top of it, the shared keyed lookup accepts broadcast masks and optional
record-presence flags. It applies those flags inside its existing eight-record
slices, avoiding the complete required-mask expansion. The compact response
consumer uses this capability; generic response records keep their original
path. The new negative/filtered-ID, duplicate-record, shared-multibit test first
fails on the workspace for its missing `present` argument. All 69 mask-helper
cases and all five conditional-response projection cases then pass against the
isolated implementation. Independent review finds exact padding, empty-bank,
broadcast, and presence semantics. Evidence is under
`/private/tmp/hgroup-ticket4-presence-lookup/`. Three-player selected compilation
uses **706,808 temporary bytes**, a 39,632-byte reduction but still 6,808 above
the ceiling. Argument/output/alias/persistent sizes remain unchanged; generated
code is 2,763,256 bytes and shared-cache preparation takes 111.81 seconds.
That candidate stayed isolated because the resource criterion was still unmet.
Five-player selected compilation on this candidate is below the ceiling at
**667,960 temporary bytes**, with unchanged argument/output/alias/persistent
sizes, 2,524,840 generated-code bytes, and 109.51 seconds of shared-cache
preparation. Neither this result nor the earlier two-player pass substitutes
for the still-failing three-player geometry or unmeasured catalogues.
The same candidate also passes the two production conditional-Finesse lifecycle
cases: removing an original response candidate by a later clue and answering an
independent Finesse while another conditional window waits. This exercises the
compact record and lookup changes through real selected transitions.

Retaining only checkpoints 5/10/15 and rebuilding boundary 20 inside the final
reverse block passes all five cross-identity oracle cases. Independent review
confirms that the additional five forward steps preserve every boundary read
by reverse recovery and the original witness order. The fixed total increases
from 50 to 55 forward-step calls; this is not a measured percentage change in
whole-call latency. Three-player compilation measures **703,864 temporary
bytes**, still 3,864 above the ceiling. Generated code grows to 2,885,096 bytes
and shared-cache preparation takes 117.27 seconds. Artifacts are under
`/private/tmp/hgroup-ticket4-three-checkpoints/`. A single-callsite variant is
being considered because the separate warmup loop offsets much of the nominal
13,456-byte retained-bank saving.

Folding that warmup into the existing local reconstruction loop avoids the
second transition callsite. The final block updates its starting row five times
before populating the ordinary local history; other blocks retain their original
five steps. Bounds depend only on the fixed block index. All five oracle cases
pass, and independent review confirms every read/write and unchanged witness
ordering. Three-player selected compilation now passes at **693,528 temporary
bytes**, with 28,819 argument bytes, 6,900 output bytes, zero aliases, 6,673
persistent bytes, and 2,763,320 generated-code bytes. Preparation takes 111.20
seconds with the shared cache. Artifacts and the seven-file integration patch
are under `/private/tmp/hgroup-ticket4-folded-warmup/`. The subsequent resource
tests across every standard geometry and both selected/catalogue operations
all pass, as recorded at the top of this document; this is the integrated version.

## Protected verification after integration

The integrated runtime was checked with `uv run verify-hgroup`; the complete
output is `/private/tmp/hgroup-ticket4-memory-verifier.log`. It exits 1 with
8,803 differences and zero replay errors across four games. The substantive
report contains 17,160 lines and 442,997 characters; its SHA-256 is
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
The entire report body matches the previously reviewed prefix-lookup report
byte for byte. All 169 selected actions retain Follow=true and Violation=false.
The sole changed catalogue verdict is still the unselected B4 action at seed 0
boundary 46 (action 5, while the game selects action 7).

Independent review classified every changed row: 6,884 schema additions,
1,845 category partitions, 17 witness-supported corrections, 14 other justified
fields, 31 side warnings, and 12 Minimum Value changes. The fresh category audit
checked all 3,442 cards with no audit failures. The reviewer rechecked 45 saved
assignments across 23 choices and all 43 side/value contexts. Saved assignments
validate their captured constraints; they do not independently prove the whole
current compiler. The clean-pass acceptance requirement remains unmet, and the
protected snapshots and comparator were not changed.

## Conditional response packing audit: not implemented

The normal initialized production lifecycle preserves zero or singleton masks
in each `ConditionalFinesseProjection` record. `prerequisite_identities` creates
one identity bit; `connection_plan` clears unneeded stages; Route prescriptions
copy these masks. `route_store.insert_route` requires equal prerequisites to
merge and unions only focus identities or observer membership. Replacement and
conditional/deferred response records copy their prerequisites; lifecycle
cleanup only clears them. `conditional_finesse._project_active_responses` copies
one selected stage mask per Route, while `retain_supported_conditions` and
`profiler_evidence._profile_conditions` only clear complete records. The
two-identity union in `_conditional_focus_masks` concerns the focus, not the
prerequisite. Snapshot rendering unions equal responder/blocker pairs only
after projection, without writing those unions back to a projection record.

This production invariant is narrower than the current constructor contract.
`hsm_types.ConditionalFinesseProjection` accepts generic identity-mask arrays
without singleton validation, and conditioning preserves arbitrary retained
masks. No existing direct multibit conditional-record fixture was found, but
`test_route_note_traversal.py` deliberately uses prerequisite mask `3` in its
synthetic Route state. That test exercises ordinary Route notes, not conditional
projection, and rules out globally narrowing the prerequisite-mask contract.
The direct conditional constructor in `focus_test_support.py` uses empty masks;
`test_established_hand_evidence.py` uses a duck-typed singleton record.

Packing two six-bit Stable Card IDs and a five-bit identity code into one
`uint32` would reduce retained storage from six to four bytes per record under
the production invariant. It cannot represent arbitrary 25-bit masks together
with both IDs losslessly. Therefore no constructor change or packing was made;
extracting one set bit would silently weaken the existing contract. A future
design must preserve generic input behavior, canonical decoded field shapes,
`int8` card sentinels and `uint32` masks, and generic frame-axis tree transforms.
It must also preserve host-array decoding after `snapshot.project_snapshot` calls
`jax.device_get`: snapshot rendering currently reads decoded fields with
NumPy `.flat`, so properties that unconditionally call `jax.numpy` would be
incompatible. Decoding can recreate the very mask temporaries being targeted;
neither retained-byte arithmetic nor this source audit proves a lower compiled
peak. No execution or resource measurement was performed for this idea.
