# Audit against the original approved H-Group games

The acceptance reference is the unchanged approved corpus from before all five
tickets, which previously had zero differences. The later 8,803-difference run
is historical evidence, not an accepted baseline. Every changed field requires
a specific original requirement or correction.

## Current acceptance decision — 2026-10-07

The user confirmed that the complete comparison remains visible and acceptance
is judged against explicitly agreed semantic differences. An unchanged later
report is not a passing baseline. The reference is commit
`92d21eab27306766ecbbb15759fffa30a67d9b66` and its pre-ticket approved games,
which had zero differences.

Latest instruction, 2026-10-07: the user waived **all speed and memory gates**
and asked to use the best existing implementation and move on. Resource work
is stopped; the five-player compilation was interrupted (exit 131), not passed.
The checkpoint-12 schedule added only for memory compliance has been removed,
restoring 60 rather than 116 forward layer calls for five-card frames. Exact
streaming, response storage, and branch-copy improvements remain. Acceptance
covers functional correctness and complete verifier review.
The ten-seed profiler suite and large-batch resource benchmarks are no longer
completion requirements. All resource measurements below are historical.
The six independent grounding-oracle cases pass after restoring the lighter
checkpoint schedule (`/private/tmp/hgroup-grounding-final-fast-green.log`,
exit 0), and the 215-file changed-size check passes. The final unfiltered verifier
completed with exit 1, **8,831 differences, zero replay errors**. Its entire
output is byte-identical to the completed semantic review. Every row maps to its
individual justification in
`/private/tmp/hgroup-goal-completion-reconciliation.json`; all 27 named corrections remain
accounted for, and all 17 protected hashes are unchanged. This certifies the
complete report against the existing review, not a fresh snapshot capture or
a zero-difference pass. Final functional checks pass, and the unfiltered verifier
was rerun after both batch corrections below
(`/private/tmp/hgroup-goal-completion-verifier.log`). All 8,831 reported differences
are individually justified, with zero requiring correction and zero unresolved.
The agreed correction goal is complete under the user's resource waiver.

The remaining independent-batch check exposed eager execution of unused solver
branches after JAX vectorizes conditionals. The shared grounding dispatch now
guards those branches with zero-or-one iterations, preserving their scalar
selection and complete results. Five focused assignment-oracle/retained-witness
cases pass. The full heterogeneous update and hypothetical-action checks also
pass (`/private/tmp/hgroup-batch-guard-final.log`, exit 0): every update leaf
matches individual games and reversed order, and catalogue inspection preserves
the original joint possibilities.

The response regression also exposed a defect in direct B=2 authority projection:
literal/action preparation matched independent games exactly, but convention
projection disabled valid observer rows. The existing per-game HSM path retained
them. The authority API now uses that same projection for B>1, including optional
promises and caches, and restores original game/variant query coordinates for
later restricted queries. Its singleton calculation and literal preparation are
unchanged. The original direct-B=2 regression passes unchanged expectations:
the first game's missed response resolves, the second game's W1 conditions
remain, and every original/prospective projection leaf agrees
(`/private/tmp/hgroup-response-raw-green.log`, exit 0). Both existing batched
assignment-repair and hidden-donor isolation regressions also pass
(`/private/tmp/hgroup-authority-batch-final.log`, exit 0). No known functional
failure remains from these checks.

Semantic implementation status: all 27 identified semantic errors are corrected;
the completed semantic checkpoint individually justifies all 8,831 reported
differences, with no unresolved rows and no replay errors. Before the waiver,
the three-player selected allocation passed at **582,616
temporary bytes** and **7,473 persistent bytes**. The last five-player figure,
600,232 bytes, predates the latest grounding storage changes and was not rerun
after the waiver.
Those measurements predate removal of the extra checkpoint recomputation and
do not describe the final implementation. The focused final functional checks
are complete; no resource benchmark is owed under the current waiver. Detailed
historical chronology follows.

The entire staged, unstaged, and untracked ticket diff is owned by this review.
No discrepancy is exempt because another session introduced it or because it
was present in a later checkpoint. The user withdrew blanket acceptance of
unlisted differences after identifying further problems through seed 1 and
asking for the remaining seeds to be examined. Every current changed field
needs an individual reason tied to intended behavior; a reproduced formula or
an existing test is not sufficient if that formula or test encodes the wrong
rule. Historical classifications below remain evidence, not approvals.

At the historical analysis checkpoint, the plain verifier reported 8,803
differences and zero replay errors, identical field-for-field to the preceding
compact-note checkpoint. That review was analysis-only; implementation followed
agreement on the remaining convention decisions. Approved fixtures and
comparison fields remained unchanged by that review.

### Expanded review findings — 2026-10-07

The complete working-tree review covers all 177 changed, added, or removed
code, test, and script paths against the fixed reference, including untracked
files. Separate Standards and Spec reviews are reconciled in the
[coverage manifest](/private/tmp/hgroup-complete-code-review-coverage.json).
This is static review, not a claim that all tests or resource gates pass.

The fresh report contains 8,746 category fields and 57 other fields. Each has
an individual evidence entry. The consolidated ledger checks every report line
exactly once: **8,776 values are justified, 27 require corrections, and zero
remain unresolved**. The initial 3,890 unresolved entries were investigated
further using fresh unreduced evidence and independent checks, as detailed
below. This is a per-value semantic assessment, not a passing verifier result,
replacement baseline, or permission to hide differences.

The noncategory review identifies eight required
corrections: seven lost Known playable flags and the missing delayed Y2 clue
meaning. The seven flags occur at seed 0 boundary 6; seed 1 boundary 6 (two
cards) and boundary 11; seed 2 boundary 21; and seed 3 boundaries 4 and 9.
The other 49 fields have independent semantic justifications: six B4 meaning
and play-permission fields, 31 side Bad Touch fields, and 12 Minimum Value
fields. These justifications are recommendations, not permission to hide them
or replace the approved snapshots.

All 1,862 changed Trash fields match public uselessness independently
reconstructed from the stacks and exhausted prerequisites. Two definite
Duplicated omissions occur on Bob's slot 3 B4 at seed 0 boundaries 45 and 46:
another independently known B4 already exists. Fixing these categories must
also fix the corresponding usefulness, readiness, and discard facts, including
facts whose current values still match the old snapshots and therefore do not
appear as differences.

The deeper review finds **17 more incorrect Duplicated values**: sixteen lose
Y1 across seed 1 boundaries 8–11, and one loses B3 on Emily's slot 3 at seed 2
boundary 40. Bob's Y1 and Emily's B3 retain established, positively clued useful
meanings. Additional retained possibilities are publicly dead, but the new
absence calculation incorrectly uses them to remove the live supplier
guarantee. Each target is untouched and has no positive obligation contributing
to the donor proof. The correction must filter public Trash for this live-role
proof without filtering live Duplicated alternatives to invent a singleton.

The other **3,423 Duplicated values** exactly preserve the approved redundancy
judgment. Their individual certificates subtract independently reconstructed
public Trash from the original approved combined Trash category, recording the
fixture path and hash. This uses the user's accepted pre-ticket facts, not the
new implementation's formula, and accounts separately for the required B4
symmetry correction.

All **3,442 compact identity-list values are justified in these games**. The
additional checks close every previously unresolved note:

- 672 Good Touch notes match approved meanings and have positive/useful
  evidence together in the same current interpretation.
- 153 Trash fallback sets, including 116 narrower sets, are reproduced by an
  independent literal/direct-record/copy-count assignment calculation. It
  first proves the outer observer's knowledge from legitimate visible facts,
  then proves what the modeled owner can know in those possible contexts.
- Three Duplicated fallbacks have independently reproduced full support sets,
  positive clue evidence, no competing Good Touch/Finesse note, and only public
  Trash or approved redundant alternatives.

These calculations do not silently accept an unfinished search: the audit
oracle raises on its node limit, and all recorded support proofs completed.
No superseded negative discard-priority records occur in the inspected note
states. Identity-list correctness does not excuse wrong categories, missing
readiness, or wrong action permissions on the same card.

The synthetic aggregation test still constructs Good Touch R3 from a positive
witness in one interpretation and a useful witness in another, although neither
supports both together. The fresh replay finds no such mismatch in the reviewed
note values; this remains a general code issue, not an additional failed note
row in this corpus.

One read-only instrumented replay captured all 173 boundaries, including
unreduced interpretations and raw constraint inputs. Every verifier comparison
line is identical to the preceding plain run: 8,803 differences and zero replay
errors. Only startup import/font-cache banners differ. Implementation and
approved expectations remain unchanged.

Memory assertions allow 700,000 bytes instead of the current approximately
600,000-byte hard limit and need correction. The earlier review also flagged
`--ignore-fields`; the user subsequently clarified that those verifier changes
are their own and explicitly excluded them from this implementation. Leave
verifier source, tests, comparison behavior, and approved fixtures untouched.
The fresh audited run used no exclusions. No current performance compliance is
claimed from historical measurements or the existing memory assertions.

The user resolved discard priority as an independent duplicate-discard option,
as recorded below. Existing equality, exclusion, and copy-limit deductions
that treat an earlier duplicate as forbidding a later public-Trash discard
must be revised or removed. Action verdicts must not silently diverge from
their inference premises.

The full HSM still performs Route and clue-guard search. The added fixed-pass
propagation is bounded, but new trusted-action relationship evidence is
currently inserted only for discards. Propagating existing constraints after a
play or clue does not establish the original complete ticket-5 outcome.

Current evidence:

- [Every difference and its current disposition](/private/tmp/hgroup-complete-semantic-review.json)
- [Fresh complete verifier output](/private/tmp/hgroup-oct7-requested-review.log)
- [All category field evidence](/private/tmp/hgroup-category-review.json)
- [Individual Duplicated review](/private/tmp/hgroup-duplicate-semantic-review.json)
- [Resolved individual compact-note review](/private/tmp/hgroup-note-semantic-resolved.json)
- [Fresh evidence capture validation](/private/tmp/hgroup-joint-evidence/report-validation.json)
- [Every noncategory field review](/private/tmp/hgroup-action-review.json)
- [HSM production review](/private/tmp/hgroup-spec-coverage.json)
- [Standards review coverage](/private/tmp/hgroup-standards-coverage.json)

### Agreed duplicate-discard priority — interview answer 2

The user chose an independent duplicate-discard option, rather than either of
the two initially proposed combined priority orders. Any established duplicate
may be discarded without ordering among duplicates. Its presence does not
block a regular known-Trash discard or an otherwise permitted Chop discard.
Ordinary Trash-before-Chop priority and the existing ordering among ordinary
Trash cards remain intact.

Concrete priority examples, subject to other action rules:

- With both known duplicates and known ordinary Trash, every duplicate discard
  and the ordinarily preferred Trash discard remain available. Ordinary Trash
  still takes priority over Chop.
- With known duplicates but no known ordinary Trash, every duplicate discard
  and an otherwise permitted Chop discard remain available.
- Choosing ordinary Trash or Chop does not imply that no duplicate was
  available, including at an earlier slot.

This changes the premises of trusted-discard learning as well as the displayed
action verdicts. Equality, exclusion, and copy-limit deductions derived solely
from a hypothetical earlier duplicate blocking the chosen action are invalid
under this policy. They must not be retained merely to preserve current tests.
The user also confirmed in interview answer 3 that required Finesse responses
still take priority. A duplicate can remain factually expendable and playable
while either optional action violates an outstanding required Finesse response.
No implementation change or test execution accompanies this documentation.

### Consolidated implementation plan — 2026-10-07

The user approved implementation using TDD, excluding all verifier changes.
This is the implementation order, not a completion claim. It reconciles
the complete diff review, all 8,803 classified verifier fields, and interview
answers 1–3. Complete semantic fixes before performance optimization. The
remaining mixed Trash/Duplicated discard decision is identified explicitly
below; it does not reopen the agreed priority rules.

The user's subsequent clarification retains this explicit goal requirement:
HSM reasoning → canonical snapshot → verifier, profiler, capture, live behavior.
No display-only fixes, alternate note inference, or JSON feedback into HSM
reasoning are permitted. Only changes to the user-owned verifier implementation
are excluded; preserving the canonical semantic path remains mandatory.

The approved testing seams are the existing HSM projection/classification and
selected-transition interfaces, the existing card-note/play-reason projection
interfaces, and the canonical boundary snapshot used by the named replay
regressions. Test observable convention behavior at these existing interfaces,
without test-only production entry points or private-helper assertions. Work
one behavior at a time: demonstrate the intended failure, implement the
production behavior, and confirm it passes before starting the next slice.
Run only one relevant pytest process at a time. The final acceptance includes
the full unfiltered verifier and the ten sequential profiler runs.

Implementation checkpoint (partial; final verification still outstanding):

- `test_retained_identity_marks_both_known_copies_duplicated` failed with the
  missing second duplicate, then passed through the full HSM projection after
  adding shared independent-identity coverage. A second public regression caught
  an observer's target-dependent count deduction being reused as an independent
  supplier. It now passes with owner-context safeguards. The established
  dead/live supplier case failed before its correction while the identity-only
  control passed; both now pass (four focused supplier cases together).
  A further cross-hand literal-only case failed with asymmetric `[0, 1]`
  duplicate flags, then passed after preserving original literal certificates
  through the existing query scratch. The combined seven-case check also
  passed both removal transitions: discard restores survivor usefulness;
  successful play makes the survivor public Trash.
- `test_playable_good_touch_ignores_unplayable_duplicated_alternative` failed
  because Known playable was false, then passed after the shared play-reason
  calculation accepted legitimate Good Touch. The separate no-Good-Touch exact
  duplicate playability test also passed (two focused tests total).
- `test_good_touch_requires_positive_and_useful_evidence_in_same_interpretation`
  failed with spurious R3 Good Touch. It now passes after aggregating already
  compatible per-interpretation Good Touch. The two existing compact-note
  precedence cases also pass (three focused tests total).
- `test_literal_duplicate_suppliers_gain_no_useful_promises` failed with Ready
  Play `[0, 0]` for two independently playable existing Play suppliers. It now
  passes with `[1, 1]`, symmetric Duplicated, and no additional useful promises
  or Prompt meanings. Public playable masks are threaded through the existing
  transient projection; persistent state and canonical schema are unchanged.
- The duplicate-discard priority regression failed with only the first
  duplicate permitted, then passed for both ordinary-Trash and Chop cases.
  Both duplicates now remain independent options alongside the ordinary
  discard. Trusted-action inference is being corrected and validated separately.
- A trusted later public-Trash regression exposed spurious equality/duplicate
  certainty between hidden suppliers. Removing the old equality and exclusion
  emitters passed four independence cases, including weak/strong evidence and
  mixed two- and three-identity suppliers. The separate physical-count and
  live-discard supplier checks are recorded below.
- The physical-count regression rejected a positive B1 supplier despite a
  remaining spare copy. After removing supplier-absence exclusions from the
  ordinary-Trash-order rule, twelve focused count and lifecycle cases passed.
  Evidence is saved in `/private/tmp/hgroup-count-green.log` with exit status
  zero in the companion `.exit` file. A prior interrupted run lost its handle
  and is not counted as passing.
- A completed Route group with positive R2 and retired identity-only R1
  alternatives incorrectly certified a live R2 supplier. The new shared role
  qualification passed that negative case and four existing source controls.
  It preserves independent strong evidence and leaves original useful-copy
  accounting unchanged.
- The public profiled connector regression failed with delayed R3 absent for
  an established `{dead R1, live R2}` role. It now reports exactly R3, while the
  identity-only control still reports no delayed connection (two cases passed).
  An agreed Boolean role certificate flows through existing grouped support,
  transient cache, and native card facts; retained identities and persistent
  HSM state are unchanged.
- Trusted live-discard inference previously forced an unrelated R1/G1 card
  to R1 despite a separately identified donor. The supplier cohort now includes
  positive candidates, literal/retained singleton sources, and possible actor
  SELF count witnesses. Four public transition tests passed: literal donor,
  retained-identity donor, count-derived actor donor, and required-Finesse
  refusal preserving the hidden supplier ambiguity. Saved log and zero exit:
  `/private/tmp/hgroup-supplier-green.log` and its companion `.exit`.
- Final controls also pass: the existing saved-two inference, three independent
  duplicate-priority cases with six real selected-action/catalogue comparisons,
  and three multi-identity physical-copy/reveal cases. The final six-case
  connector and priority run confirms that weak or strong Good Touch cannot
  erase live alternative identities to manufacture a connector, and that
  required Finesse still overrides both independent discard options. Its log
  is `/private/tmp/hgroup-connector-priority-final.log`, with companion exit
  status zero. The complete unfiltered verifier is now the next checkpoint.
- These are targeted red/green results, not a full verifier or resource-gate
  pass. All commands selected nodes in one relevant test file at a time.

The first complete implementation checkpoint reports **8,829 differences,
zero replay errors, four failed comparisons**, with no excluded fields. The
plain report is `/private/tmp/hgroup-implemented-unfiltered.log`; the independent
typed collection in `/private/tmp/hgroup-final-typed-review` covers the same four
games and 173 boundaries and reproduces its complete comparison body. All 17
protected source/test/fixture hashes remain unchanged from the start of this work.

That checkpoint is **not accepted**: fifteen of the nineteen requested duplicate
corrections are present, but four remain missing (seed 0 boundary 45 Bob slot 3;
seed 1 boundary 8 Bob slots 2 and 3; seed 1 boundary 9 Bob slot 2). Seventeen new
rank-5 duplicate identities also fail independent copy-count review: retaining a
dead alternative in the donor leaves a compatible explanation where the target
holds the sole remaining copy. A live-role certificate cannot erase that
explanation. These findings are being addressed through general owner-position
and copy-coexistence rules, with ordinary-rank and constrained-copy controls.

The seven Known playable flags and delayed Y2 meaning are restored. Every new
action consequence and all 21 added Ready Play fields have individual supporting
premises; existing Play meanings, Prompt/Finesse readiness, and required-Finesse
priority are preserved. The complete per-field queue is
`/private/tmp/hgroup-final-review-queue.json`, with action and readiness findings
in `/private/tmp/hgroup-implemented-action-review.json` and
`/private/tmp/hgroup-ready-review.json`. Final verification and memory work still
remain; this checkpoint does not approve the remaining duplicate errors.

The corrected implementation now reports **8,831 differences, zero replay
errors, four failed comparisons** in `/private/tmp/hgroup-corrected-unfiltered.log`.
Its complete typed collection is `/private/tmp/hgroup-corrected-typed-review`.
All **19 required Duplicate corrections**, **seven Known playable flags**, and
the **delayed Y2 meaning** are confirmed at their exact canonical coordinates.
All seventeen erroneous single-copy additions from the first implementation
are removed, retaining every other identity in those fields. Relative to that
first implementation, there are exactly 23 canonical changes: the 21 identified
corrections and the expected Good Touch / Known trash consequences for Bob's
second B4 at boundary 45. Every previously reviewed action and Ready Play value
remains unchanged, with the same supporting card, board, and response context.

The copy proof now requires a concrete compatible assignment for a conditional
live supplier and its target. It reuses an existing complete matching, pins
the two cards, and permits at most two deterministic exchanges into their old
identities. Every candidate is checked against the original domains, physical
counts, useful ceilings, and floors. Coupled occurrence/pair/counter contexts
retain their existing joint proof; unsupported certificates retain uncertainty.
Eight focused source tests pass, including both valid owner knowledge and
counterexamples involving last copies, coupled factors, and competing physical
copy needs. No new solver pass or persistent HSM field is added.

Semantic review is complete. The unchanged approved snapshots still make the
unfiltered verifier exit **1**; this is acceptance of individually justified
differences under the user's decision, not a zero-difference pass. Resource
validation is next: the 600,000-byte temporary limits are restored, persistent
state remains subject to the 10,000-byte limit, and timing targets stay soft.
The final ledger `/private/tmp/hgroup-corrected-complete-semantic-review.json`
classifies all **8,831 current fields as justified**, with zero incorrect or
unresolved entries. `/private/tmp/hgroup-corrected-audit-integrity.json` confirms
complete game/boundary coverage, unchanged protected bytes, no exclusions, and
identical complete plain/collected report bodies.

The first fresh production-configured resource check fails the restored hard
limit: three-player selected execution needs **815,608 temporary bytes**, with
29,619 argument bytes and 7,700 output bytes. Its log is
`/private/tmp/hgroup-memory-baseline-three.log`. Explicitly selecting the
alternative CPU thunk runtime gives the same temporary allocation, so that
experiment is rejected and the production runtime default is unchanged.
The original executable's allocation evidence is saved at
`/private/tmp/hgroup-current-memory-three`; reading that evidence does not
change the executable, memory accounting, or the failing assertion. Resource
compliance is not yet achieved.

Native-dtype packing of the inner action loop's evidence was measured at
815,320 temporary bytes, only 288 bytes below the baseline, and was removed.
The allocation map instead identifies a 307,200-byte absence-occurrence bank
and a 96,000-byte expanded copy-count reduction. The next exact change builds
absence factors inside each frame's existing sequential solve, retaining only
the resulting target support. This changes workspace lifetime, not the query's
constraints or number of solves. This reduces the measured three-player selected
temporary allocation to **686,536 bytes**. Fresh allocation evidence confirms
that the 307,200-byte combined bank is gone; expanded copy-count reductions now
dominate the array workspace. The hard gate still fails. The next measurement
uses exactly bounded count accumulators and removes a redundant validation:
an already valid candidate cannot trigger the physical-overflow exchanges, so
validating the resulting candidate covers the unchanged and repaired cases.
Independent behavior checks and final full verification remain required.

The compact-count measurement remains **686,536 bytes**: its smaller local
arrays are not live at the overall peak. The corresponding five-player selected
operation measures **679,560 bytes**. Enabling the previously disabled loop
invariant-motion pass increases the three-player allocation to **782,680 bytes**;
that experiment is rejected and compiler defaults remain unchanged. The
512-case independent copy-assignment oracle passes with the narrower counts.

One absence-oracle expectation required a policy correction: its independent
enumerator ignored literal singleton suppliers with no positive convention
record. Under the approved symmetric-known-copy rule, its identity-zero third
card does establish another copy. The three hand-worked absence results are
`[0,2,0]`, `[2,4,1]`, and `[2,6,1]`; ordinary support is unchanged. The oracle
now includes that independent literal evidence, still excludes the target, and
keeps exact comparisons. This is a correction to the ordinary unit test's
policy, not a modification to approved games or verifier expectations.

A direct native-note-array trial preserved readiness and all canonical fields,
but measured **687,128 temporary bytes**, 592 bytes worse than the retained
streaming implementation. The six-file trial is removed; full note reporting
and runtime access remain unchanged. All eight selected independent absence
oracle cases pass after correcting the literal-supplier policy above, alongside
the 512-case copy-assignment oracle. The hard memory gate still fails.

Further allocation traces identified separate omitted-owner and ordinary
conditional-response peaks. Merely streaming omitted-owner preparation measured
736,696 bytes for five players; including its support solve measured 714,584.
Those partial arrangements retained an unnecessary 128,000-byte all-owner
promise bank. Deriving each omission from one shared ledger inside the complete
owner calculation removes that bank and measures **677,000 bytes** for five
players and **687,176 bytes** for three. This preserves the same original
target IDs, record order, constraints, solver calls, and output coordinates.

The ordinary conditional-response calculation now similarly consumes one
modeled owner at a time, preserves every owner-specific compact record, and
unions shared Route masks exactly as the former any-over-owners calculation.
Safe narrow counts avoid a widened temporary window bank. Selected temporary
storage now measures **643,384 bytes** for five players and **687,528 bytes**
for three (`/private/tmp/hgroup-memory-response-owner-three.log`). Both remain
above the hard limit. All five public conditional-response projection tests
pass (`/private/tmp/hgroup-response-owner-projection.log`). Compiler defaults
and all protected files remain unchanged.

Both prospective-boundary branches now retain compact conditional records and
restore their complete public shape after the branch finishes. Each branch
keeps its own presence and Route masks; original and prospective facts remain
separate. This lowers five-player selected temporary storage to **631,048
bytes** (`/private/tmp/hgroup-memory-compact-boundary-five.log`), still above
the hard limit. The three-player peak instead retains solver histories and
checkpoint banks; its last measured allocation remains 687,528 bytes.

The new heterogeneous selected-learning batch test was launched directly with
pytest, outside the production compiler configuration, and was interrupted with
exit 130 after more than 30 minutes. Its log is
`/private/tmp/hgroup-heterogeneous-learning-final.log`; it does not count as a
pass. The interrupt was reported in JAX dispatch; the exact slow phase is not
established. Future runs use the production-configured test driver and an
interruptible terminal session. The public simultaneous conditional/required
response regression passes before changing its storage representation
(`/private/tmp/hgroup-window-codec-baseline.log`).

Native response records now store positions in the unchanged short Route window
using one byte per frame. Required-mask presence and filtered required IDs have
independent flags, preserving simultaneous conditional and required roles.
Original and prospective boundary payloads keep their own windows and restore
the complete public records before use. No persistent field or solver pass is
added. All six public response tests pass after the change
(`/private/tmp/hgroup-window-codec-green.log`). Five-player selected temporary
storage is **628,840 bytes**, still above the hard limit
(`/private/tmp/hgroup-memory-window-codec-five.log`). Its peak has moved to
clue-response resolution, where another sole-supplier count unnecessarily uses
32-bit values. That count now uses an exact byte accumulator for windows shorter
than 256 positions, retaining the original accumulator for wider callers.
The real-turn Finesse test passes after restoring the original window lookup
still used by observer evidence
(`/private/tmp/hgroup-resolved-window-count-observer-green.log`). It checks
several possible suppliers becoming one through actual discards and a clue,
then requires the resulting Finesse response. Memory measurement of the narrow
count measured **633,160 bytes**: lower live payload did not improve the
compiler's overall placement. Its remaining peak retains an all-owner response
window. Resolution now completes each owner's unchanged proof separately and
retains only resolution flags; existing hand-mask helpers run once afterward.
Independent review confirms exact IDs, arbitrary masks, eligibility, and game
isolation. The same real-turn Finesse test passes
(`/private/tmp/hgroup-resolved-owner-green.log`). The five-player selected
operation now measures **600,232 temporary bytes**, still 232 bytes above the
unchanged hard limit (`/private/tmp/hgroup-memory-resolved-owner-five.log`).
Its allocation peak has returned to the grounding calculation; the all-owner
response window is gone. Three-player measurement is **672,136 bytes**
(`/private/tmp/hgroup-memory-resolved-owner-three.log`), also failing.

The next exact storage reduction reuses completed destination-subset banks in
descending order, preserves only boundary 12 for five-card observer frames,
and reconstructs at most two local identity layers during reverse recovery.
Smaller frames keep the existing checkpoint schedule. Independent review
confirms identical supported sets and witness ordering; five-card frames use
116 forward layer calls instead of 60, with 25 reverse layers unchanged.
An existing batching-safe compiler barrier also delays a repeated response-ID
decode until grounding finishes. All three targeted buffers coexist at the
measured three-player peak. The combined implementation passes the changed-size
check (215 files) and all six selected independent assignment-oracle cases
(`/private/tmp/hgroup-grounding-checkpoint-green.log`, exit 0). Fresh compiled
memory measurements determine resource acceptance. The full final comparison
remains pending.

The combined three-player executable measures **619,368 temporary bytes**
(`/private/tmp/hgroup-memory-checkpoint-three.log`), still failing the hard
limit. The smaller histories and delayed response decode saved their intended
payloads, but descending frontier reuse left two compiler-inserted full-bank
copy pairs. Further work targets those measured branch copies before accepting
more recomputation; the existing assertions remain unchanged.

Empty identities now take zero iterations in the original tile loop, preserving
their unchanged input banks. Completed proper buckets return only their compact
rows from the conditional and scatter them into the unchanged proven subset
range; unfinished updates are dropped. This removes full-bank conditional
results without adding transitions or changing the checkpoint schedule. The
six independent grounding-oracle cases pass again
(`/private/tmp/hgroup-grounding-branch-copies-green.log`, exit 0), as does the
215-file size check. The three-player selected executable now passes with
**582,616 temporary bytes**, **7,473 persistent bytes**, 29,619 argument bytes,
7,700 output bytes, and zero alias bytes
(`/private/tmp/hgroup-memory-branch-copies-three.log`). This establishes that
case's hard gate only; other geometries, catalogue, batching, timings, and final
verifier evidence remain pending.

A second diagnostic attempt at the heterogeneous batch test was interrupted
during JAX tracing before returning a batch result. The test now calls the
public production compilation entry point for both batch sizes, synchronizes
each run, and compares every result leaf using NumPy. Existing assertions are
unchanged. Focused behavior runs additionally coalesce Python garbage collection
through final cleanup, matching production's treatment of compiler cycles;
this changes neither HSM inputs nor test assertions. These test timings are not
the requested profiler cold-compilation measurements.

#### 1. Establish shared card-knowledge proofs

Add a small dependency-safe `card_knowledge.py` beside the existing HSM
semantic modules. Keep these concepts separate:

- Retained support: every identity the card can still have, including dead
  identities and live duplicated alternatives.
- Established live-role support: retained support minus public Trash, only
  when the same feasible interpretation establishes the positive role.
- Specific supplier evidence: a singleton retained identity, or a singleton
  established live-role identity, proven independently of the target.
- Play permission: all retained identities are playable, or the legitimate
  nonempty Good Touch set is entirely playable.

Identity-only mixed dead/live knowledge must not acquire a live-role guarantee.
Good Touch play permission must not establish a singleton supplier by removing
live Duplicated alternatives. Retained identities and useful-copy accounting
remain unchanged by these proofs.

Supplier evidence must come from a nonempty compatible context, use the
relevant owner's knowledge, and survive omission of the target's convention
evidence. Physical visibility alone is insufficient to claim that the owner
knows a card. Target-dependent restrictions cannot certify an independent
supplier, including indirect Route, guard, relationship, and visible-copy
dependencies. Exclude the target by Stable Card ID, not by hand slot. Existing
exact same-context support can include conditional and
copy-count deductions; this is not merely a literal-clue singleton rule.

For third-party cards outside the existing joint frame, admit public/retained
exact evidence only where target independence is certified. Do not silently
reuse an observer-only or target-dependent conditional projection. Uncertified
cases retain uncertainty; exhaustive third-party knowledge is not available
for free and is not promised by this bounded correction.

All 27 audited corrections have the necessary evidence in this safe subset:
independent exact B4 identities, established singleton live-role Y1/B3 sources,
existing legitimate Good Touch playability, and the owner-agreed Y1 connector.
Their production wiring and regressions still need implementation and testing.

#### 2. Repair duplicate coverage without changing the assignment problem

`convention_trash._target_support` and
`grouped_grounding._positive_absence_support` already calculate ordinary
complete-choice support before their absence queries. Derive independent
supplier identities from that support, in that same choice, and exclude the
target itself from the supplier set.

Extend `identity_coverage.prepare_absence` and `absence_support` with a packed
`independent_coverage` mask. Remove certified covered identities only from the
target's absence eligibility. Preserve original domains, strong flags, useful
ceilings and floors, physical capacities, occurrences, and pair/counter
constraints. Extend `weak_sources` to centralize certified visible evidence.
Carry necessary public owner domains through the existing temporary program.

Do not narrow every donor domain to live identities, promote an identity-only
copy into a new useful-copy promise, or add another solver pass. Those changes
can create infeasible donor contexts and false duplication. The existing
ordinary-support check must remain nonempty before any absence deduction.

Evaluate each existing complete choice separately. Different choices may have
different independent suppliers; aggregate absence support only after each
choice has been checked. This preserves the existing broader joint-coverage
calculation while supplementing its missing certified-copy evidence.

This targets all 19 audited category corrections: B4 symmetry at seed 0
boundaries 45–46, sixteen Y1 removals at seed 1 boundaries 8–11, and B3 at seed 2
boundary 40. Recompute both cards without erasing the evidence either uses.

#### 3. Use the shared proofs for playability, connections, and readiness

In `play_semantics._play_reasons_from_masks`, calculate Known playable as
strict playability OR legitimate Good Touch playability inside each active
interpretation, then require agreement across active actor interpretations.
Keep this fact independent of the final response-priority verdict. This
targets all seven audited Known playable losses.

For `_owner_play_membership`, `_established_hand_masks`, and their established
connection/actor-identity callers, use the stronger supplier proof while
preserving owner-agreed play permissions. Stream a temporary live-role support
accumulator through existing choices: union identities only while every
feasible alternative establishes a nonempty role; otherwise veto that proof.
A global connector must survive every relevant alternative. This targets the
missing Y1-to-Y2 connection at seed 1 boundary 11.

In `card_notes.condition_card_notes`, preserve existing proved focus readiness
and add supported ordinary Play identities that are immediately playable under
the shared proof. Do not manufacture Play meanings on other cards or turn a
conditional Route branch into a required action. Keep Prompt/Finesse stage
readiness and response priority intact. This restores the alternate B4's Ready
Play while retaining the existing partial W5 readiness on Bob's W5/B5 card.

#### 4. Preserve compatible Good Touch evidence and compact-note policy

`profiler_evidence._profile_categories` currently unions positive evidence and
absence evidence separately. Form legitimate Good Touch within a compatible
interpretation first, then combine those results. Preserve observer-wide
duplicate certainty: any feasible absence witness defeats certainty. Do not
join a positive witness from one alternative with usefulness from another.

The synthetic aggregation counterexample needs a regression despite no
incorrect compact identity list occurring in the approved replay corpus.
Reuse the upstream per-interpretation category calculation; do not introduce
host-side semantic inference.

Keep `profile_note_identities` eligibility and precedence: legitimate Good
Touch first; established Finesse under its own rules; positive-clue-only
duplicate fallback narrowed by retained knowledge with no live useful
alternative; Trash fallback only with actual uselessness knowledge. Preserve
Play, Prompt, and Finesse obligations separately from compact identities.

#### 5. Separate independent duplicate permission from ordinary discard order

Calculate nonempty public-Trash, duplicate, and combined-expendability facts
together in `trash_semantics`, requiring actor agreement. Keep the existing
combined Known trash diagnostic for compatibility, but stop using that
combined mask to order discards.

In `discard_semantics.discard_facts` and `discard_rule_facts`:

```text
ordinary_permission = selected is the preferred known public-Trash card
                      OR selected is Chop with no known public Trash
duplicate_permission = selected has independently established duplication
discard_permission = ordinary_permission OR duplicate_permission
final_verdict = existing opening and required-response rules(discard_permission)
```

Pure public Trash keeps its existing slot order. Duplicates have no order and
never block ordinary Trash or otherwise permitted Chop. A duplicate's own
discard does not inherit restrictions that apply only because a discard is
Chop. Required Finesse remains a final veto over optional actions.

Thread the same facts through `semantic_model._boundary_facts`,
`_expand_discard`, `action_batches._merge_work`, and
`selected_evaluation.scan_needed`. Preserve existing Early Game counting of
following plays and qualifying clues; a playable fact blocked by Finesse is
not an available following action.

The approved implementation follows the recommended mixed-support policy:
nonempty support containing both public Trash and Duplicated, and no useful
alternative, receives independent duplicate permission. Pure public Trash
retains its ordinary priority. This is an action-priority decision, separate
from note eligibility.

#### 6. Bring trusted-discard deductions into agreement with permission

Remove `_equality_sources`, `_negative_coverage_sources`, and their production
equality/NAND insertions based on an earlier duplicate forbidding the selected
discard. Preserve general relationship machinery still used by valid rules.

Rewrite `_retain_dead_relationships` as a narrowly named public-Trash-order
inference path. Preserve only sound physical-copy bounds in
`_retain_copy_limits` and `_receiver_copy_limits`: remove positive-source
blocking and the `excluded_sources` premise. A later ordinary public-Trash
discard implies each earlier card has a possible live witness, which may
itself be duplicated. It does not imply absent duplicate suppliers, or that
every earlier witness coexists in one assignment.

Require pre-action all-public-Trash knowledge for this inference. A dead reveal
from mixed pre-action support is insufficient. Duplicate-only permission,
Chop-only permission, a violated response obligation, or overflow must not
activate ordinary-Trash-order learning. Preserve sound live-discard coverage
with all competing independent supplier explanations.

Keep `_trusted_discard` dependent on accepted authority, the original final
Follow/no-Violation verdict, compatible actor knowledge, stable-card/reveal
consistency, and no overflow. Physical action effects still occur on convention
violations; they must not create new trusted action deductions.

#### 7. Validate behavior before optimizing

Use focused red/green tests, one relevant file or selected nodes per process.
Cover same-hand and cross-hand duplication; different identities and slots;
alternative suppliers across choices; target-dependent supplier rejection;
unchanged useful-copy floors; and identity-only mixed support. Cover all named
replay prefixes, both B4 cards' Ready Play and legal actions, the seven playable
flags, and delayed Y2. Also cover ordinary priority, required Finesse, revised
discard deductions, and selected/catalogue agreement.

Lifecycle cases must prove that discarding one copy restores the survivor's
usefulness where appropriate; playing one copy makes the other public Trash;
retained knowledge survives; and a replacement draw inherits no old evidence.
Preserve the independently validated endgame observer/owner copy-count notes.

Leave the user-owned `--ignore-fields` additions, verifier command, comparator,
verifier tests, report layout, and approved JSON bytes untouched. The user
explicitly removed their proposed restoration from scope. Existing canonical
consumers remain in place; semantic fixes occur upstream in HSM computation.

Run plain `uv run verify-hgroup`. Compare its complete result to both the
unchanged approved games and the current individual audit. Reclassify every
new or changed difference, including legitimate downstream Good Touch,
readiness, action, and lifecycle consequences. Preserve justified results
unless a specific new rule requires their change. Investigate affected facts
that currently match fixtures too. No unexplained difference is acceptable.

The final count is not predicted to be 8,803 minus 27: adding a corrected
Duplicated value can still differ from a fixture without that field, and
corrected rules create additional justified differences. Report raw exit status,
total differences, replay errors, and semantic dispositions separately.

The following resource plan is historical and was superseded by the user's
explicit waiver. It is not required to complete the current goal:

After feature correctness, restore 600,000-byte temporary assertions and keep
persistent state below 10,000 bytes/game. Measure selected and catalogue
executables and optimize only measured failing stages without changing
validated semantics. Then run ten complete five-player profiler commands,
seeds 0–9, separately and sequentially with no concurrent heavy workloads.
Report cold compilation in seconds and synchronized turns in milliseconds;
30–40 seconds cold and approximately 30 ms/turn remain soft targets.

The independent functional batch checks and changed-size validation remain
required; the 1,024-game resource benchmark and memory accounting are waived.
Run
`uv run python scripts/check_changed_size.py 92d21eab27306766ecbbb15759fffa30a67d9b66`.
Enforce 800 code lines per changed file, 50 per callable, Google docstrings,
and clear narrative comments throughout the accumulated diff. Correct current
policy documents without overwriting historical measurements. Repeat the full
unfiltered verifier after final semantic changes.

This correction adds no new search, world-product axes, or persistent HSM
fields. That is a design constraint to validate, not a claim that the whole
current HSM is search-free. Existing Route/clue-guard search and the incomplete
original ticket-5 evidence breadth remain separate outstanding work.

## Correction to compact-note acceptance

The compact-note audit below checked the implemented selection formula, but
that formula was wrong: it allowed diagnostic Duplicated or Trash possibilities
to become notes without the required evidence. Its claims that every compact
note was justified are withdrawn. The historical counts and artifacts below
remain evidence of that earlier run, not acceptance of those note values.

The corrected contract gives legitimate Good Touch priority, preserves separate
Finesse evidence, and requires positive literal touch plus wholly expendable
retained support for a Duplicated fallback. Trash fallback requires wholly
permanently useless retained support. Negative clues do not count as touch.
The seed-zero prefix `(28, 7)` must retain diagnostic B1 duplication on untouched
cards while emitting no compact identities there or on Bob's newly drawn B5.
This correction leaves diagnostic categories and action obligations unchanged.

### Validation of compact-note eligibility

The TDD regressions first failed for untouched duplication, hidden live
alternatives, possible Trash, lost independent Finesse, and Good Touch priority.
After the fix, **36 targeted tests pass**, including the exact seed-zero replay
and live rendering. Retained R3, mixed dead/duplicated support, empty support,
and independently known Trash are covered at the agreed projection boundary.
The existing profiler caller and compact-renderer tests also pass.

The required fresh `uv run verify-hgroup` exits **1**: **8,803 differences,
zero replay errors, four failed comparisons** against the unchanged pre-ticket
approved games. Comparing every reported field with the earlier run finds:

- **2,243** unsupported identity notes become empty.
- **20** notes use already established Finesse identities: 19 previously empty
  notes and one incorrect R3 note replaced by its established G4. All 20 have
  matching Finesse evidence in the original approved games; 16 are ready and
  four retain their identity while awaiting prerequisites.
- **No other fields change**, including diagnostics, response readiness,
  obligations, and action verdicts. All 169 recorded actions retain Follow.

The total difference count stays the same because the comparator counts an
added `note_identities` key even when its value is now `[]`. This remains a
failing protected comparison, not a newly approved baseline.

All **3,442** emitted compact-note values were checked against positive literal
clue flags, retained support, and the corrected rules using the saved projection
premises. Those premises come from the earlier audit; this presentation-only
change does not modify their calculation. This checks eligibility and emitted
values, not an independent exhaustive solve of hidden-card knowledge.

- [Fresh verifier output](/private/tmp/hgroup-compact-note-verifier.log)
- [Per-card eligibility evidence](/private/tmp/hgroup-compact-note-audit.json)
- [Read-only comparison and eligibility checker](/private/tmp/audit-compact-note-correction.py)

The changed-size check passes against
`92d21eab27306766ecbbb15759fffa30a67d9b66` (203 final-tree files).

## Regression found and corrected

The first fresh requested run reported 8,812 differences and zero replay errors.
Replacing the existing post-action complete-support cleanup with bounded
propagation allowed previously excluded connection explanations to return.
Seed 1 boundary 6 concretely reproduced W3 becoming R3/W3 after Alice's play.
The expanded existing regression test failed before the fix and passed after it.

The original cleanup and its overflow rollback are restored in
`selected_update._retain_current_routes`. The bounded propagation still runs
as the shared inference pass. The unsuccessful replacement that retained
pre-action support was removed. This adds no persistent state fields.

The restored cleanup uses the existing complete-choice machinery. The new
propagation kernel is bounded and search-free; the entire HSM pipeline is not.
Kernel-only timing and memory measurements do not characterize this cleanup
or the complete selected-action path.

## Audit method

The terminal count includes new canonical fields on every card, including empty
values. These entries are individually checked, not dismissed as harmless
because they are schema additions. Public Trash is independently reconstructed
from the original board and discard counts. Duplicated and compact-note values
are checked with independent Python set operations against the normal and
absence-query support and retained identity inputs from the actual projection.

That validates emitted values and observer reduction; it is not an independent
exhaustive re-solve of every possible hidden world. For changed redundancy
comparisons, saved complete assignments are additionally checked against each
captured physical count, useful count, occurrence restriction, and omitted-target
condition. Seventeen queries contain 23 complete choices and 45 valid assignments
(23 ordinary, 22 absence witnesses).

All noncategory differences are matched individually to the original public
board, action, affected card, and requested identity/usefulness/permission rules.
The old rule that a useful focus can excuse redundant sides must not reserve an
identity impossible for the giver. Correcting that inconsistency also affects
independent Minimum Value diagnostics on already rejected clues.

No approved game, protected verifier, or comparator is edited or regenerated.

## Historical protected comparison and individual findings

`uv run verify-hgroup` exits **1**, with **8,803 differences, zero replay
errors, and four failed comparisons**. It is not a passing protected regression
result. All 169 recorded selected actions retain their original Follow verdict.
The audit does not change, suppress, normalize, or approve any comparison field.

| Remaining changed fields | Count | Requirement and individual check |
| --- | ---: | --- |
| New `Duplicated` fields | 3,442 | Required canonical category; each full mask checked against ordinary minus absence support and public Trash. |
| New compact-note fields | 3,442 | Each full value checked against current supported identities and Good Touch / Duplicated / Trash priority. |
| Trash fields | 1,862 | Each reconstructed from original public stacks, exhausted prerequisites, and Grounded identities. 1,845 preserve the old combined category exactly; 17 remove an unjustified redundancy guarantee. |
| Strict Known Playable diagnostics | 7 | Retained dead alternatives prevent universal playability while Good Touch play permission remains separate. |
| Duplicate B4 Play meaning and action diagnostics | 6 | Seed 0 boundary 46: independently known B4 remains playable on B3 despite duplication. |
| Unsupported delayed Y2 clue meaning | 1 | Seed 1 boundary 11: Bob's playable Good Touch Y1 is not an independent identity guarantee for a hidden connector. |
| Bad side-touch diagnostics | 31 | An observer-impossible useful focus cannot excuse a new dead or possibly duplicated side. Each original focus, side, and clue context checked. |
| Independent Minimum Value diagnostics | 12 | An impossible focus reservation no longer hides a live newly touched side; all these bad-focus clues remain rejected. |
| **Total** | **8,803** | Every emitted field has a requirement and evidence entry. |

The detailed split of the 31 side warnings is 25 public-dead focus/dead side
cases, two incompatible useful-focus cases, and four dead-focus/duplicate-side
cases. This is the general correction needed to prevent invalid focus promises,
not a new convention or a game-specific exception.

Fresh read-only instrumentation collected projection premises at all 173
boundaries. The instrumented and ordinary protected reports are byte-identical
(SHA-256 `5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`).
All 3,442 cards pass exact emitted-value checks. For all 17 redundancy exceptions,
the complete current ordinary and absence masks also exactly match the saved
counterexample query masks; the 45 complete saved assignments validate against
their captured constraints. No difference remains unclassified in this audit.

The unwanted 14 field values fixed in this turn were Cathy R3/W3 rather than W3
(seed 1 boundary 6: Good Touch, Play, note), missing duplicate Y3 (seed 2 boundaries
14–15), missing duplicate G1 (seed 2 boundaries 31–32), and additional B2 Play /
Ready Play alternatives on Cathy's card (seed 3 boundaries 4, 9, 14, plus boundary
4 Known Playable). Five replace existing changed fields, hence the net count
falls by nine rather than fourteen.

## Review artifacts

These local files provide every row, its original coordinates, and evidence:

- [All 8,803 differences as CSV](/private/tmp/hgroup-verifier-difference-audit.csv)
- [Full per-field evidence ledger](/private/tmp/hgroup-verifier-full-audit.json)
- [Unmodified verifier output](/private/tmp/hgroup-audit-restored-verifier.log)
- [Fresh internal projection premises](/private/tmp/hgroup-audit-projection-inputs.jsonl)
- [Independent field-check script](/private/tmp/hgroup-audit-all-differences.py)

The initial failing report remains at
`/private/tmp/hgroup-user-requested-verifier-audit.log`. Approved games, verifier,
and comparator were not modified. These files are audit artifacts, not approved
game captures or replacement snapshots.


## Validation of the earlier route-support correction

- Extended seed-one identity-retention test: failed with R3/W3 before correction,
  passes with W3 after Alice's play.
- Both original seed-three scenario tests pass: Donald's White Play / Blue Save
  clue interpretations, and Bob's duplicate side identities plus Cathy's retained
  R3 Play / Ready Play and `[trash][r3]` compact note.
- The full protected comparison and the read-only instrumented comparison both
  finish with 8,803 differences and zero replay errors. The reports are identical.
- Changed-size check passes against
  `92d21eab27306766ecbbb15759fffa30a67d9b66` (196 final-tree files).

Commands used for the targeted tests:

```sh
uv run pytest tests/src/rl/conventions/h_group/test_seed_one_retained_relations.py::test_original_white_response_keeps_alices_established_focus_meaning -q -x
uv run pytest tests/src/rl/conventions/h_group/test_seed_three_duplicate_categories.py -q -x -k 'rank_three_clue_keeps_duplicate_identity or rank_three_focus_keeps_established'
```

The local runs set `MPLCONFIGDIR=/private/tmp/hanabi-mpl` and
`JAX_COMPILATION_CACHE_DIR=/private/tmp/hanabi-jax-cache`. Only one heavy verification
or pytest process ran at a time. There was no full pytest-suite run.
