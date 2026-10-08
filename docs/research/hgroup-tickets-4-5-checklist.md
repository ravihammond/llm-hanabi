# Tickets 4–5 implementation checklist

## Current override — semantic corrections, 2026-10-07

Follow the [current saved objective](hgroup-tickets-4-5-goal-objective.md) and
[audit plan](hgroup-verifier-ticket-audit.md). The user waived all speed/memory
gates and asked to move on with the best established implementation. Resource
ceilings, profiler timing suites, cold-compilation targets, and large-batch
resource benchmarks below are historical, not completion blockers. Finish
functional and independent-batch correctness, the complete unfiltered verifier
comparison, individual difference review, and the working-tree handoff.
The canonical snapshot path and protected-file requirements remain mandatory.

**Current correction goal complete, 2026-10-07.** All 27 audited errors are
corrected; focused response, batch independence, hypothetical inspection, and
saved-assignment checks pass. The final unfiltered verifier reports 8,831
individually justified differences, zero replay errors, and no unresolved rows.
Its exit status remains 1 because approved fixtures are unchanged. The full
215-file size check passes, and all 17 protected hashes are unchanged. See the
current objective and audit for exact evidence. No resource gate remains due.

## Previous objective — bounded propagation, 2026-10-04

The new goal attachment `07d90889-ee2a-4e2a-95ef-30f108f732ab/pasted-text-1.txt`
authorizes fixed-budget propagation in place of complete joint projection.
The active implementation checklist is:

- [x] Four fixed passes over existing compact occurrence, equality, exclusion,
  shared coverage and count records; no hand-world enumeration.
- [x] Necessary Route propagation preserving Save/Play alternatives and
  original supplier cohorts; unsupported interactions stay unresolved.
- [x] One shared observer-safe propagation boundary for selected action kinds,
  after public reveal/removal and before final state publication.
- [x] Skip new relationship inference atomically on allocation failure while
  preserving original action verdicts and existing evidence.
- [x] Verify the original production clue/play example and trusted/violating
  discard paths; run protected comparison and report its nonzero result.
- [x] Measure compiled kernel memory and independent 1,024-game execution;
  distinguish kernel measurements from whole-HSM and actual GPU measurements.
- [x] Document supported behavior and remaining limitations, check changed
  size, and hand back the working tree for testing.

The earlier exact 56-item checklist below is historical. These checks do not
claim complete actor-knowledge elimination or removal of every older search
elsewhere in the classifier. The new shared propagation itself does no search.

### Bounded implementation checkpoint

`constraint_propagation.advance` runs after real public card movement for every
selected action kind. It composes compact relationship operators with necessary
Route checks, reading immutable domains within each of four passes. It preserves
shared Route records: one observer's visible truth cannot erase another owner's
possible meanings. Ordinary Play dependencies do not establish supplier identity;
only instructed or certified stages contribute those deductions. Eight-row
tiles bound temporary observer storage; games remain independent and parallel.
Unsupported conditional-Finesse and historical-prefix interactions remain
unresolved. Local consistency never certifies complete joint satisfiability.

The initial nine tests in `test_relationship_propagation.py` passed after integration and
tiling, but did not catch those two Route-modeling errors. The original seed-3
regression exposed missing W3 Good Touch on Bob's side cards. Small added tests
reproduced both errors; with the additional two-alternative case, all 13 cases
pass after the correction. Both exact
original-game tests in `test_seed_three_duplicate_categories.py` now pass:
the post-clue categories/compact note, and the pre-clue established White Play
with Blue critical Save. The propagation tests cover equality, coverage, exclusions, count limits, competing
Save/Play alternatives, own-hand visibility, a small independent exhaustive
oracle, and independent 1,024-game execution. No new persistent arrays are added.
After the Route correction, three selected production tests pass: trusted
singleton deduction without a Prompt, retained two-supplier disjunction used by
a later clue, and no equality inference from a violating discard. An earlier
empty-bank allocation-failure test passed. The additional prior five-case
production run exited with KeyboardInterrupt after two passing cases; its
remaining short-bank, retained-evidence and copy-limit cases are not claimed verified.
The complete changed-tree size check passes against
`92d21eab27306766ecbbb15759fffa30a67d9b66` (195 files).

Measured on CPU using `scripts/benchmark_hgroup_propagation.py` (five players):

| Kernel workload | Mean synchronized call | Compiled scratch | Persistent state |
|---|---:|---:|---:|
| One game, three warm calls | 5.81 ms | 520,392 bytes | 8,694 bytes/game |
| 1,024 games, one warm call | 5.62 seconds/batch | 530,810,536 bytes/batch | 8,694 bytes/game |

These are propagation-kernel measurements, not whole-HSM or GPU measurements.
The benchmark uses independently initialized games with controlled coverage
records; it does not establish worst-case timing for every populated Route bank.
Run `uv run python scripts/benchmark_hgroup_propagation.py --batch-size 1024`
on the training machine to measure its configured JAX backend.

Before the Route-modeling correction, protected verification completed with **9,013 differences and zero replay
errors**, exit 1, versus the preceding 8,803-difference checkpoint. It is not a
passing regression result. All 169 selected actions retain their verdicts.
All 3,442 category-invariant checks pass; all 69 changed Good Touch card masks
are subsets retaining physical truth. These checks do not prove each deduction
justified. New catalogue verdicts accept `Clue 3 to Cathy` at seed 3 boundaries
13 and 15; neither is the recorded selected action. Detailed semantic acceptance
of that additional behavior was not established; the original-game test
subsequently proved the implementation wrong. Do not describe the older
exact tickets or protected-regression checklist as complete.

Local reports: `/private/tmp/hgroup-bounded-propagation-verifier.log`,
`/private/tmp/hgroup-propagation-new-differences.txt`,
`/private/tmp/hgroup-bounded-category-audit.json`, and
`/private/tmp/hgroup-bounded-good-touch-audit.json`.

After correction, protected verification exits 1 with **8,812 differences and
zero replay errors**. All 169 recorded actions still Follow; the complete
catalogue has no additional Follow/Violation changes versus the preceding
8,803-difference checkpoint. All 3,442 card-category invariant checks pass.
The full report comparison contains 14 changed/new fields replacing five old
fields, a net nine additional differences:

| Context | Changed fields | Bounded-inference interpretation |
|---|---|---|
| Seed 1, boundary 6, Cathy slot 2 | Good Touch, Play and note retain R3 alongside W3 | The simple cleanup does not eliminate the additional explanation. |
| Seed 2, boundaries 14–15, Bob slot 1 | Duplicated loses Y3 | The weaker relationship cleanup no longer establishes that redundancy; Y4 remains. |
| Seed 2, boundaries 31–32, Donald slot 0 | Duplicated loses G1 | The additional surviving alternatives prevent that redundancy guarantee; the compact G2 note is unchanged. |
| Seed 3, boundaries 4, 9 and 14, Cathy slot 0 | Play and Ready Play include B2; boundary 4 Known Playable becomes false | Additional existing interpretations remain represented. This is diagnostic possibility, not a new identity assertion or a changed action verdict. |

The user rejected accepting these differences as approximation losses. They
are regressions to investigate against the original zero-difference approved
corpus; the 8,803-difference checkpoint is not an accepted baseline. The original seed-3 boundary-18/19 behavioral assertions pass
unchanged. No approved file, verifier or comparison logic was changed.
Reports: `/private/tmp/hgroup-bounded-corrected-verifier.log`,
`/private/tmp/hgroup-bounded-corrected-verifier-diff.txt`,
`/private/tmp/hgroup-bounded-corrected-field-audit.json`, and
`/private/tmp/hgroup-bounded-corrected-category-audit.json`.
Current kernel measurements are in
`/private/tmp/hgroup-bounded-corrected-singleton.json` and
`/private/tmp/hgroup-bounded-corrected-batch.json`.

## Original-corpus audit correction — 2026-10-04

The user's requested full audit uses the zero-difference pre-ticket approved
corpus, not the 8,803-difference intermediate checkpoint. The fresh 8,812 run
contained unjustified losses caused by removing post-action complete-support
cleanup. Restoring that existing cleanup corrects all 14 altered field values
(replacing five old rows, so nine fewer differences). The seed-one W3 identity
retention test reproduces the failure and passes after restoration.

The bounded propagation kernel supplements the original lifecycle; it does not
replace complete-support cleanup. That existing path still uses conditional
choice search. No claim of search-free full-HSM execution or full-path GPU
performance is made. No approved data or verifier behavior is changed.

See [the original-corpus audit](hgroup-verifier-ticket-audit.md) for individual
field evidence and final verification, rather than accepting differences solely
because they appeared in an earlier report.

## User scope reset — 2026-10-04

The user explicitly stopped the open-ended exact-kernel research and requested
the simplest working, fast implementation of Tickets 4 and 5 for immediate
hands-on testing. This supersedes the strict subcriterion research sequence
below. Reuse the existing selected-action pipeline and compact relationships;
retain only proved deductions in supported cases and preserve ambiguity in
unsupported cases. No complete Route-choice/world expansion is being added.
The old exactness checklist remains historical, not a claim of completion.
The user additionally rejects a solution limited to anecdotal cases. No new
production implementation was delivered during this scope reset. The narrow
play-inference draft test was removed. Pause the continuous goal as requested;
Tickets 4 and 5 remain incomplete. Preserve the existing worktree for hands-on
testing, without claiming a general bounded projection has been implemented.

Source: user objective attachment `fcd322b3-98fa-4b27-b506-a3da02760f60/goal-objective.md`.
Current objective and mandatory order: [workspace goal objective](hgroup-tickets-4-5-goal-objective.md).
Comparison revision: `92d21eab27306766ecbbb15759fffa30a67d9b66`.
Starting revision: `7a6d92c50dcee2eaf1a2970385241afef3dd0497`.

At the user's request, that last commit was undone with a soft reset to the
comparison revision. All 147 changed/untracked paths and the index were
verified unchanged. Tickets 1–3 are now staged alongside the later work;
the starting revision above remains the historical Ticket 4 starting point.

Ticket 4 is active at 4.04. Historical original-game and canonical-output checks
passed after independent useful-copy grounding and terminal historical-prefix
occurrence integration; they do not establish completion of the waiting
4.30–4.37 stage. Ticket 5 has not started.
This file is the master checklist; required full/current views are also printed in chat.

Initial acceptance clarification (2026-10-02): the user allowed documented
baseline differences in protected-verifier acceptance. The later clarification
below supersedes treating an unchanged baseline as sufficient: every difference
requires semantic review. [Validation notes](hgroup-ticket4-validation.md)
record the evidence. Protected files and complete canonical fields remain unchanged.

Later clarification (2026-10-02): the user challenged treating all 8,762
baseline differences as acceptable. The current audit finds 6,884 required
schema additions, 1,845 exact Trash/Duplicated category splits, and 33 other
changed rows requiring semantic review. The focused-regression criterion
remains unchecked; an unchanged baseline is not blanket semantic acceptance.

Authoritative clarification (2026-10-02): fewer than 1,000 differences is NOT
a hard gate. After every `verify-hgroup` run, read the complete output and
individually assess each changed result against the original problems and
decisions in session `01a0f690-9a96-7df2-ae06-920546eb93d5`. Required schema
additions and category splits need an explicit justification; neither a low
count nor an unchanged baseline substitutes for semantic review. Unexplained
differences remain open and actual regressions must be fixed.

Mandatory implementation and completion order (2026-10-03): work on each remaining
criterion one at a time in strictly ascending numeric order, finishing and
verifying it before starting the next.
Each group must be entirely complete and verified before work on the next group:
This is a completion requirement for every criterion, not permission to advance
after merely attempting a criterion or implementing part of its behavior.

| Criteria | Required outcome | Execution status |
|---|---|---|
| 4.01–4.07 | Build the exact shared representation and actor-context calculation; prove completeness and bounds. | 4.01–4.03 complete; 4.04 in progress; 4.05–4.07 waiting. |
| 4.08–4.20 | Verify discard deductions, competing explanations, priorities, trust and lifecycle. | Waiting for all of 4.01–4.07. |
| 4.21–4.29 | Integrate connection constraints and eliminate remaining runtime search in the affected pipeline. | Waiting for all of 4.01–4.20. |
| 4.30–4.37 | Preserve original game behavior and validate production outputs and regressions. | Waiting for all of 4.01–4.29. |
| 4.38–4.46 | Measure and optimize memory, timing and complete workloads after feature completion. | Waiting for all of 4.01–4.37. |
| 4.47–4.51 | Verify independent, parallel batched execution. | Waiting for all of 4.01–4.46. |
| 4.52–4.56 | Finish code quality, documentation and validation discipline. | Waiting for all of 4.01–4.51. |

**Current criterion: 4.04.** Criteria 4.01–4.03 are complete. Complete 4.04 before
4.05, then 4.06 and 4.07; finish this entire group before advancing further.
The [2026-10-04 production design](hgroup-ticket4-404-production-design.md)
consolidates the algorithm, conditional-provenance contract, pseudocode and
source changes. Conditional field values now specify omission without rewriting
historical premises. Actor-safe lowering, complete conditional producers and
general bounded choice elimination remain unresolved; the design review does
not complete 4.04.
The required next outcome is the complete production actor-context calculation
and its correctness evidence. A proof experiment or shared preparation helper
alone does not complete 4.04 or permit starting 4.05.
Later-criterion implementation and delegated work are stopped. Historical later
checkpoints are preserved, but cannot bypass unfinished predecessors; revalidate
affected evidence when its criterion is reached. Partial examples do not complete
the shared engine. Memory/speed measurement and optimization wait until all of
4.01–4.37 are complete and verified. Current-criterion correctness tests, mandatory
protected verification, coding standards and checklist reporting remain in force.
The runtime contract remains exact, fast, bounded single-pass calculation without
search. Ticket 5 starts only after all 56 Ticket 4 criteria are verified complete.
If earlier evidence becomes invalid, reopen that criterion and return to the
lowest-numbered unfinished item before continuing. Update this stage table with
the current criterion; historical later checkmarks do not open a waiting stage.
Before advancing one number, finish the current implementation and correctness
evidence, record its completion here, and print the required checklist view.
Incidental support for a later criterion does not authorize work on that criterion.
Record resource-gate failures for 4.38–4.46; do not use them to interrupt or
reorder feature implementation and correctness validation through 4.37.

At each handoff, report the current criterion, its remaining correctness gap,
and the next action for that criterion. Do not select work from a waiting stage
because an existing implementation, test, or benchmark is available. In
particular, completing a small part of 4.04 does not open 4.05 or performance work.

Core-design checkpoint (2026-10-03): the direct-ledger actor reduction now
handles all uncertain actor cards mathematically, using one absence predicate
per target rather than separate ordinary/absence witnesses. Independent finite
oracles checked 3,000 models and 7,428 target comparisons. The
[derivation](hgroup-ticket4-actor-cut-bounds.md#direct-actor-contexts-without-a-fixed-rest-witness)
also normalizes useful-copy Hall cuts into bounded receiver-exposure atoms.
Production predicate representation, full Route projection, and repeated-action
closure remain open; that design checkpoint alone did not complete 4.03, 4.04,
or 4.07.

Completed 4.03 (2026-10-03): one shared [rule calculation](hgroup-ticket4-discard-rule-composition.md)
now supplies all discard contributions. Complete reasons are combined inside
each actor interpretation before universal Follow reduction. A production
Early Game RED became GREEN; all three new cases and twelve existing discard
regressions pass. Required protected verification still reports 8,803 differences
and zero replay errors, with all 169 selected verdicts preserved and every
difference freshly reviewed. The size check passes for 183 final-tree files.
The complete shared rule is established; calculating its inputs for each
observer possibility remains 4.04. No later criterion was advanced.

Current 4.04 evidence (2026-10-03): the production mixed-target test remains RED.
The [actor-context calculation](hgroup-ticket4-actor-context-signatures.md)
now has a checked one-query-per-slot absence construction and an explicit
counterexample to complementing unioned actor payloads. Independent finite
oracles pass 1,200 per-slot models and 360 symbolic receiver models; the latter
retains the complete actor-word vector before universal justification. This is
direct-ledger correctness evidence, not production integration, a fixed-width
proof, or completion of 4.04. Routes, correlations and response context remain open.
The shared `identity_coverage` weak-positive refinement now compiles one exact
occurrence query instead of separately pinning all 25 identities. Two production
discard controls and nine independent-oracle/alternative cases pass; the size
check passes. Mandatory protected verification completed: 8,803 individually
reviewed differences, zero replay errors, all 169 selected verdicts preserved;
no new unexplained change, but a clean pass remains unmet. This is a production
building block of the actor calculation, not completion of 4.04 or a fix of the
mixed-target retention test. No performance work was started.
The subsequent actor-query regression passes and establishes that ordinary
identity support does not imply omitted-target support for dependent Prompts;
the general actor calculation must preserve separate S/P/N identity sets.
Original supplier history is now retained before specializing visibility, so
modeled actor queries distinguish positive evidence established before a trusted
discard from evidence added later. The meaningful production RED became GREEN
for both evidence orders, with a separate feasible receiver SELF control; seven
existing discard controls also pass. This corrects the existing live-coverage
fragment's input history, not the full actor-elimination calculation. Mandatory
protected verification completed with 8,803 individually reviewed differences,
zero replay errors, and all 169 selected verdicts preserved. Root and independent
audits found no new unexplained change; the verifier still exits nonzero and a
clean pass remains unmet. The changed-size check passes for 184 final-tree files.
Full provenance integration and the mixed-target requirement remain open.
The next actor-context experiment now preserves per-receiver ordinary and
identity-support outputs through exact canonical continuation transitions.
An independent complete-assignment reference agrees on 96 arbitrary local-factor
models (432 receiver inputs), positive-minimum and full actor-width examples,
and the controlled mixed-target predicate. This is a standard-library proof
implementation, not production integration: fixed-shape width, general Route
residuals and the single-pass runtime construction remain unproved. The existing
production mixed-target requirement is still unfinished; no checkbox advances.
The follow-up witness experiment now returns real, coherent assignments alongside
canonical actor outputs (120 random models plus controlled and H4/H5 cases).
A separate physical-priority oracle proves that one conjunction of the existing
identity-local, binary and upper-counter factors cannot express every actor
deduction: 204 physical receiving hands require a cross-identity OR. The next
4.04 step is an exact consumer of these Boolean conditions for the same receiving
hand, not another singleton-factor producer. These are proof results, not a
production engine or a practical width bound; see the actor-context research.
The subsequent forward Boolean consumer agrees with independent reference on
1,152 projected predicates across 576 small physical models, preserving common
receiver inputs, marginals and real receiver witnesses without backward test
families. Its dictionary-backed representation still lacks a proved production
width and general actor inputs; 4.04 remains the sole active criterion.
Current production correction: the new original-discarder actor-query regression
failed because a public shared supplier clause was read only by its stored
recipient. The reader and all query/producer gates now apply the certified shared
kind to every observer; other relationship kinds remain owner-local. The new
production regression is GREEN, both evidence-timing controls pass, and seven
supplier/lifecycle/allocation controls pass. Protected verification completed:
8,803 differences, zero replay errors, all 169 selected verdicts preserved;
exit 1 remains a failed verifier result. Root and independent fresh audits of
all changed contexts found no new unexplained output. Saved witnesses certify
their captured constraints, not the current public-clause compiler. The final
changed-size check passes for 185 files; no later criterion advanced. The separate
[symbolic copy-cut proof](hgroup-ticket4-symbolic-copy-cuts.md) passes 3,900
independent mode checks, including useful floors, without establishing general
receiver width or completing 4.04.

## Ticket 4 — Learn exact hidden-card relationships from trusted discards without runtime search

Further 4.04 correctness evidence (2026-10-03): [local actor elimination](hgroup-ticket4-local-actor-elimination.md)
extends independent cuts to arbitrary Boolean identity-local supplier factors
using exact subset/polynomial algebra. All counts and support tags match 270
independent small-model checks, with additional receiver-discharge, conflicting
witness and modular-arithmetic controls. This supplies actor elimination formulas,
not a production receiver-formula consumer or a continuation-width bound. No
checkbox advanced, runtime source changed, or performance gate ran.

Next 4.04 investigation (2026-10-03): the [receiver cut circuit](hgroup-ticket4-receiver-cut-circuit.md)
now consumes the pointwise actor predicate in a forward occurrence prototype.
Actor-slot partition cuts pass 740 independent models; the synchronized consumer
passes 160 small-model projections and the full-identity mixed-discard grammar.
Different earlier-slot counterexamples correctly retain separate actor witnesses
at the same receiver possibility. Production wiring, exact fixed-shape residual
storage and complete mode preparation remain open; observed widths are not bounds.
The consumer now retains coherent receiver/actor witnesses for each mode. The
existing production mixed-target test was freshly rerun and remains RED at its
expected retained-combinations assertion. This does not establish a production
GREEN or complete 4.04.

Follow-up 4.04 evidence: the [actor residual state](hgroup-ticket4-actor-residual-state.md)
uses a simpler exact 32-bit actor-subset word per local mode in the receiver key.
It passes 240 oracle projections, 140 pinned assignments and all four mixed-case
combinations. Endpoint cofactor checks separately verify whole predicate truth,
not only marginals. Production mode provenance, nonlocal actor constraints and
an allocatable receiver frontier remain open; 4.04 is still unchecked.

Production preparation checkpoint: ordinary and absence queries now consume the
same unprojected `_PreparedChoice`, retaining original actor evidence and every
local/pair/counter constraint. Five focused production cases pass. Mandatory
verification still exits 1 with the same 8,803 reviewed differences and zero
replay errors; this is not a clean pass. The actor-state extension independently
checks 700 common-bank layers and 9,500 conditioned transitions. See the
[current evidence](hgroup-ticket4-actor-residual-state.md#production-preparation-follow-up)
for scope and unresolved complete-actor-consumer obligations.

Support-aware 4.04 checkpoint: the forward prototype now preserves every actor
slot's support at full pair/counter continuation keys, separately for independently
prepared modes. All 115 receiver inputs have their complete mode outputs checked
through the same unpinned graph; a deliberately weaker reachability-only merge
fails. The mixed GG/GB/BG/BB proof yields false/true/true/false. A separate
final-card extension passes 240 models while retaining exact actor/receiver
support associations. Root inspected and reran both; see the
[support-aware evidence](hgroup-ticket4-actor-residual-state.md#support-aware-nonlocal-actor-modes).
These are supplied-mode proofs, not production integration. Native mode and
interpretation preparation, the complete actor consumer and its exact allocation
remain next within 4.04. No later criterion or resource-gate work was started.

Production factor checkpoint: the shared absence-occurrence compiler now retains
target eligibility before support projection, and the existing absence caller
uses it while preserving domain restrictions needed by pair/counter geometry.
Four new grounding cases pass after RED, covering original floors, already-strong
targets and conditional eligibility; three existing actor-query cases also pass.
See [production preparation](hgroup-ticket4-actor-residual-state.md#production-target-eligibility-in-absence-factors)
for the raw-mode derivation, remaining native assembly obligations and protected
verification result. This is an input-preparation step, not completion of 4.04.

Raw-mode checkpoint: both concrete callers now prepare N from original eligibility
and supplier constraints, preserving strong flags, floors and relationships before
projection. The [native assembly evidence](hgroup-ticket4-actor-residual-state.md#native-absence-mode-assembly-without-a-projected-baseline)
records 27 passing focused cases and independent source review. Protected
verification still exits 1 with 8,803 individually reviewed differences and zero
replay errors; all 169 selected verdicts are unchanged. The freshly rerun mixed
actor regression remains RED: GG/GB/BG/BB all survive instead of retaining only
GB/BG. Complete actor-mode preparation and the symbolic consumer remain 4.04
work; this checkpoint does not open 4.05 or any resource gate.

Next native-preparation requirement: a [production-query probe](hgroup-ticket4-actor-residual-state.md#actor-preparation-must-retain-receiver-dependent-supplier-roles)
confirms that conditioning receiver cards can establish a unique conditional
supplier and change strong useful-copy obligations. Broad preparation retains
actor R1/Y1 while all feasible fixed receiver contexts retain only Y1. The
actor compiler must preserve that dependency symbolically; wrapping the broad
query or adding another restricted discard producer is insufficient. A second
probe confirms that broad preparation can also wrongly remove a receiver context
needed by the actor calculation. Start symbolic preparation before conditional
supplier roles narrow domains; conjoining factors afterward cannot recover them.

Current whole-step integration checkpoint: [native actor SELF and the fixed-array
consumer](hgroup-ticket4-actor-residual-state.md#native-actor-self-and-a-fixed-array-predicate-consumer)
now agree on fifteen original S/P/N cases. The compiler assembles original Route
choices, raw promises and retained relations itself. Native all-slot checks pass
25 omissions in five mixed/ordered-Prompt contexts and 45 omissions in nine
relation contexts. Its fixed-array JAX consumer returns the mixed-target
false/true/true/false controls, exact marginals and a coherent witness. These
remain isolated calculations: the production mixed-target retention test is not
fixed. General dynamic JAX compilation, complete action inputs and original-family
provenance remain unfinished; no resource-bound claim follows from these tests.

The new production raw-family regression demonstrates an unrelated play deleting
an actor meaning needed for a compatible receiver hand. A proposed raw-retention
change passed that test and the allocation regression, but source review exposed
an unsound consequence: a branch excluded by useful-copy constraints could revive
when the identity became Trash, weakening Ticket 2. The runtime/admission edits
were reverted. The new regression remains RED; original-family retention needs
historical compatibility conditions, not only dormant rows. Own-card reveal
pruning, clue producers and Route pruning also remain open. Verification details
and the rejected approach are recorded in the actor-residual research note.
No checkbox advances and no memory/speed gate ran.

The user requested smaller acceptance items on 2026-10-02. These replace the
previous ten bundled Ticket 4 criteria without dropping their requirements.
Checked items are verified checkpoints, subject to revalidation when later
changes affect them. Ticket 5's criteria remain unchanged below.

### Shared calculation and exact representation

- [x] **4.01 Independent grounding:** Replace physical/useful-copy matching traversal with exact bounded cuts; verify support, minima, duplication, and witnesses against focused oracles.
- [x] **4.02 Joint identity factors:** Implement packed identity-occurrence factors that preserve joint constraints; verify against independent small-assignment oracles.
- [x] **4.03 Complete discard predicate:** Derive and implement all legitimate discard reasons through the existing shared convention rules.
- [ ] **4.04 Actor knowledge:** Implement nonempty compatible actor knowledge and universal action justification without constructing observer-by-actor worlds.
- [ ] **4.05 Full relationship representation:** Preserve cross-identity conditions and overlapping Route compatibility beyond identity-local factors.
- [ ] **4.06 Closure:** Prove retained relationships remain exact after repeated trusted actions, clues, reveals, removals, and draws.
- [ ] **4.07 Work/storage bounds:** Establish Q, retained-record lifetime, simultaneous scratch, and expensive-call counts across every caller; no arbitrary pruning or evidence loss.

### Trusted-discard behavior

- [x] **4.08 Main Alice/Bob example:** A trusted R2 discard identifies Bob's saved R2/G2 as R2, restores usefulness, and creates no Prompt through the production selected interface.
- [x] **4.09 Competing reasons:** Preserve ambiguity whenever another complete legitimate explanation exists.
- [x] **4.10 Multiple suppliers:** Retain “at least one of these cards is R2” until later evidence resolves it.
- [x] **4.11 Equality:** Retain discard-order equality even when neither individual identity mask narrows.
- [x] **4.12 Cross-identity exclusion:** Retain the research example's negative relationship and verify later evidence distinguishes its alternatives.

### Knowledge, priorities, and state lifecycle

- [ ] **4.13 Observer safety:** Verify observer isolation, actor own-hand ignorance, and unclued physical/useful-copy dependencies in action inference.
- [ ] **4.14 Discard priority:** Verify lowest-slot known-discardable priority and the existing positional/literal-clue Chop definition.
- [ ] **4.15 Finesse priority:** Preserve required Finesse authority over discards.
- [ ] **4.16 Early Game:** Require one qualifying alternative established across actor interpretations, preserving the agreed quantifier order.
- [ ] **4.17 Original trust:** Freeze original Follow/Violation and overflow; violations and unclassified actions receive factual updates only.
- [x] **4.18 Stable-card evidence:** Condition relationships on revealed identities before removing their references; replacement draws inherit no evidence.
- [x] **4.19 Pure evaluation:** Verify catalogue evaluation does not mutate retained knowledge.
- [x] **4.20 Atomic failure:** Verify synthetic capacity failures preserve prior convention evidence, apply only required public lifecycle updates, and publish no partial support.

### Remove the remaining runtime search

- [x] **4.21 Terminal historical prefixes:** Replace terminal Prompt permutation traversal with exact joint factors; the 576-combination case passes.
- [x] **4.22 Earlier prefixes without later dependence:** Remove permutation traversal when later fixed Play/Finesse stages do not consume prefix identities; its 576-combination case passes.
- [x] **4.23 Dependent earlier prefixes:** Replace historical prefix permutations with completed-identity sets and shared all-different factors when later Prompts depend on incidental plays. The focused 576-combination dependent-Prompt case fails before the change and passes afterward; obsolete permutation code is removed.
- [ ] **4.24 Live prefixes:** Establish exact live-prefix equivalence and remove remaining live outcome traversal.
- [ ] **4.25 Route alternatives:** Remove Cartesian Route/connector traversal while retaining joint overlapping relationships.
- [ ] **4.26 Guards and fallback paths:** Remove speculative guard backtracking, hidden-hand trials, accepting-path enumeration, and runtime search fallbacks.
- [ ] **4.27 Shared bounded pipeline:** Document every loop's fixed bound, reuse prepared constraints/results across callers, and remove obsolete orchestration without a second solver, cross-boundary cache, or forward_* subsystem.
- [x] **4.28 Retained-prefix regressions:** All ten focused retained-prefix cases pass after dependent-prefix integration, including source removal, shared-card constraints, and known original cards.
- [ ] **4.29 Remaining compatibility:** Verify ordered Prompts, useful copies, responses, overlapping Routes, and all relevant Ticket 3 behavior after the complete replacement.

### Original game and canonical output

- [x] **4.30 Exact seed-3 boundaries:** Run both requested CLI prefixes and verify Bob's categories and W3/B3 alternatives, Cathy's R3/[trash][r3], and Emily's established W2 connection.
- [x] **4.31 Independent causal checks:** Verify missing-Y1 exclusion and unsafe-Y2 Prompt order; all six selected seed-3 cases pass.
- [x] **4.32 Canonical consumers:** Confirm capture, full comparison, profiler, live notes, and live verdicts consume the complete canonical snapshot; HSM computation stays upstream without JSON round-trips or reporting-side inference.

### Focused tests and protected verification

- [x] **4.33 Selected replay verdicts:** All 169 approved selected actions retain Follow=true and Violation=false after later-source integration. The sole changed catalogue verdict remains an unselected B4 action at seed 0 boundary 46 (action 5; selected action 7).
- [x] **4.34 Latest protected run:** The integrated unary-actor checkpoint exits 1 with 8,803 differences and zero replay errors. Its complete 17,160-line report matches the previously reviewed later-source checkpoint byte for byte. Fresh audits preserve all 169 selected verdicts and classify every difference. Execution does not establish a clean pass or blanket acceptance.
- [x] **4.35 Individual difference review:** Every integrated later-source report row is individually classified: 6,884 schema additions, 1,845 category partitions, 17 witness-supported corrections, 14 other justified fields, 31 side warnings, and 12 Minimum Value changes. The 45 saved assignments across 23 choices and all 43 side/value contexts were freshly rechecked by root and an independent agent. Saved witnesses validate captured constraints, not the current compiler; three main later-source cases, six fixed-reader controls, and four hidden-reader controls provide separate compiler evidence. The separate clean-pass requirement remains unmet.
- [ ] **4.36 Remaining TDD coverage:** Complete production-seam discard, conditional-play, Prompt-order, identity, and copy-lifecycle cases, including all new inference behavior.
- [ ] **4.37 Final protected acceptance:** Rerun after final implementation; preserve all approved bytes, comparator fields, and protections. No capture, regeneration, omitted fields, or weakened comparisons.

### Resources and complete workloads

- [x] **4.38 Persistent storage:** Current standard player-count state sizes, including four-word retained inference records, are 6,668 / 7,473 / 7,890 / 8,694 bytes/game for 2–5 players, all below 10,000. The integrated multiple-singleton checkpoint's exact-size test passes. Recheck after further state changes.
- [x] **4.39 Allocation measurements:** Record argument/output/temporary/alias categories for 2–5 players under profiler settings, plus default-compiler failures; final implementation still needs remeasurement.
- [x] **4.40 Resource assertions:** Replace obsolete 600,000-byte assertions with strict 700,000-byte ceilings and preserve the separate soft timing targets.
- [ ] **4.41 Temporary ceilings:** Final selected and catalogue compilation each use less than 700,000 temporary bytes across standard player counts. The latest measured later-source checkpoint passes all eight resource cases: selected peaks at 699,816 bytes and catalogue at 566,600 bytes (184 bytes of selected headroom). Per the user's feature-first instruction, defer further measurement and optimization until all Ticket 4 features are implemented.
- [ ] **4.42 Per-call ceiling:** Verify every synchronized HSM call is below 100 ms on the required workloads.
- [ ] **4.43 Ten serial games:** Run the ten exact five-player profiler commands separately for seeds 0–9 without concurrent heavy work.
- [ ] **4.44 Complete seed 9:** Preserve and verify all 54 turns of the original seed-9 game.
- [ ] **4.45 Timing record:** Retain every selected/catalogue duration and report separate per-game means/maxima, including difficult inference turns; report the 30–40 ms soft target.
- [ ] **4.46 Cold compilation:** Measure with an empty enabled cache and report against the soft 30–40-second target.

### Parallel execution

- [ ] **4.47 Mixed batch correctness:** Verify 1,024 mixed inference-heavy games against expected results.
- [ ] **4.48 Independent resets:** Verify resetting some games preserves the others.
- [ ] **4.49 Singleton equivalence:** Compare batched results with corresponding individual games.
- [ ] **4.50 Parallel structure:** Keep one fixed-shape batched JAX call with parallel outer games and bounded within-game work; no host callbacks or serial game loops.
- [ ] **4.51 Batch benchmark:** Measure synchronized whole-batch latency and memory, provide the GPU workload, and explicitly leave actual GPU latency unverified until suitable hardware is available.

### Style, documentation, and execution discipline

- [ ] **4.52 Final size check:** Keep changed code files at most 800 code lines and callables at most 50, excluding blanks/comments/docstrings; run the fixed-revision changed-size check on the final tree.
- [ ] **4.53 Final code review:** Verify Google-style docstrings, narrative comments, readable spacing, clear names, and centralized shared decisions throughout changed code.
- [ ] **4.54 Domain/ADR updates:** Update relevant domain documentation and ADRs 0025, 0027, and 0029, preserving semantic contracts while removing obsolete search/resource allowances.
- [ ] **4.55 Serial targeted validation:** Complete remaining tests through uv, one relevant HSM/profiler/verifier file or selected nodes per pytest process, one process at a time.
- [ ] **4.56 Checklist and agent discipline:** Print every newly completed criterion immediately in the current-ticket view; print the full master view when Ticket 4 completes. Finish its exclusively ticket4_* agents before starting fresh ticket5_* agents.

## Ticket 5 — Apply the same bounded inference to trusted plays, clues, and responses

- [ ] **All action reasons:** Production selected-step tests demonstrate hidden-card deductions from direct, independently playable, Good Touch, Prompt, and Finesse plays, and from alternative Save/Play/connection clues. Preserve joint ambiguity, Save exceptions, and independent connector guarantees. Include a reachable case where different actor interpretations justify the same action through different reasons.
- [ ] **Trust and one-time evidence:** Only accepted actions originally classified Follow without original overflow authorize compliance deductions. Tests cover success, bombs, genuine violations, and unclassified actions without retrospective justification or hidden-truth leakage. Clue and response deductions are applied once, and no inferred identity creates a transferred Prompt.
- [ ] **Response relationships and lifecycle:** Preserve original Prompt candidate order, safe historical prefixes, waiting stages, cross-group and cross-stage conditions, required Finesse priority, independent play explanations, deferral, and stable-card movement. Removed cards and replacement draws cannot inherit each other’s evidence; usefulness recovery remains correct.
- [ ] **Exact bounded execution:** Derive play/clue/response predicates into the shared representation and prove closure and finite small work/storage bounds after repeated mixed actions. Reassess `Q`, records, and expensive-call counts. No hidden-hand enumeration, search fallback, arbitrary pruning, new historical state, or second solver is introduced. Remove superseded orchestration while retaining action-specific convention rules.
- [ ] **Original game, parity, and canonical snapshot:** Verify the complete original five-player seed-3 replay and both specified boundaries. Preserve Bob’s side-card categories and W3/B3 focus alternatives, Emily’s established connection, Cathy’s R3 and `[trash][r3]`, Prompt ordering, and missing prerequisites. Establish incremental/replay equivalence, narrow/catalogue/selected verdict agreement, catalogue immutability, and snapshot purity. Every consumer uses complete canonical facts without an HSM JSON round-trip.
- [ ] **Focused tests and protected regression:** Use TDD through existing semantic/runtime seams, extending relevant cases in `test_conditional_response_identity.py`, `test_prompt_response_evidence.py`, `test_conditional_established_plays.py`, `test_retained_prompt_prefix.py`, `test_connector_protection_correlation.py`, `test_selected_query_cache.py`, and the seed-3 tests. Run one relevant file or selected nodes per `uv run pytest` process, serially. Run `uv run verify-hgroup` at checkpoints and require a clean pass. Preserve every approved fixture and protected comparison field; no capture, regeneration, omitted fields, or verifier weakening. Any incompatible baseline/specification requirement remains explicitly unresolved.
- [ ] **Hard resources and timing:** Persistent state remains **<10,000 bytes/game** and selected/catalogue compiled temporary buffers each **<700,000 bytes/game**, across standard player counts. Report actual compiled memory, including argument/output/alias categories separately. Every synchronized call remains **<100 ms**. Report the soft 30–40 ms target and seed-9 approximately 30 ms objective without turning those softer targets into completion blockers.
- [ ] **Original profiling workloads:** Run `uv run hsm-profiler --num-players 5 --num-games 1 --seed X` separately for each `X=0…9`, sequentially without heavy concurrent work. Preserve the same complete games, including all 54 seed-9 turns. Retain every selected/catalogue duration and report separate per-game maxima and means, including difficult mixed-inference turns. Measure cold compilation with an empty enabled cache against the soft 30–40-second target.
- [ ] **Parallel execution:** Repeat mixed 1,024-game correctness, reset, and singleton-equivalence checks after integrating plays and clues. Preserve fixed-shape GPU-oriented execution with parallel games and bounded within-game work. Provide synchronized whole-batch timing and memory measurement; leave actual GPU latency explicitly unverified until measured on available GPU hardware.
- [ ] **Style and execution discipline:** Each changed code file has ≤800 code lines and each callable ≤50, excluding blanks, comments, and docstrings. Use Google-style docstrings, clear names, narrative comments, readable spacing, and centralized shared logic. Update relevant domain/ADR documentation—including stale Save-exception wording—and run `uv run python scripts/check_changed_size.py 92d21eab27306766ecbbb15759fffa30a67d9b66`. Preserve the original full/current-ticket checklist reporting after each verified criterion. Use fresh `ticket5_*` agents for delegated work; do not reuse Ticket 4 agents.
