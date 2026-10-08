# Tickets 4 and 5 bounded inference research

Execution order is governed by the [updated goal objective](hgroup-tickets-4-5-goal-objective.md)
and [master checklist](hgroup-tickets-4-5-checklist.md): implement, complete and verify
4.01–4.07 → 4.08–4.20 → 4.21–4.29 → 4.30–4.37 → 4.38–4.46 → 4.47–4.51 → 4.52–4.56,
one criterion at a time, in numeric order within each group. See the checklist for the current criterion. Proposals
below do not authorize later work; memory/speed work waits until 4.01–4.37 finish.
Use the checklist's execution-status table to select work. Later-stage research,
implementation and validation cannot proceed in parallel with unfinished earlier
criteria; reopen and resolve earlier criteria if their evidence becomes invalid.
Advance only after recording and reporting the current criterion's verified
completion; incidental progress on a later item does not open its stage.
The stage order is a dependency rule, not a suggested priority: finish every
criterion in one stage before starting the next. Existing later-stage results
remain historical until their turn for revalidation. The working objective is
trusted-discard deductions through the shared actor-context engine, without
runtime search; performance tuning begins only in 4.38–4.46.
Earlier stages establish the algorithm's exactness and finite work/storage
bounds; they do not run memory or timing gates as a condition of feature work.
Resource-gate failures belong to the waiting 4.38–4.46 stage and do not change
which criterion is next. Preserve their evidence without beginning optimization.
Resume research only for the checklist's first unfinished criterion: 4.04 is
active; 4.05–4.56 wait. Later proposals here are not authorized next tasks.

Research date: 2026-10-02. This is a proposal, not an implementation or acceptance result.
No runtime changes, tests, or benchmarks were performed. The target is a GPU running
at least 1,000 independent games in JAX; no GPU is currently available for validation.

Preserve exact explanations and actor/observer knowledge; avoid hidden-hand and Cartesian
Route/Prompt trials. Individual synchronized turns must remain strictly below 100 ms,
aiming for 30–40 ms; persistent state below 10,000 bytes/game; temporary memory below
600,000 bytes/game. Cold compilation has a nonblocking 30–40-second target.
Mathematical work bounds alone do not establish measured runtime limits.

The recommended direction is a small fixed pipeline inside the existing HSM:
share prepared facts, use packed subset algebra where its assumptions hold, and
preserve the existing JAX game batching. The full algorithm is not yet proved:
exact retained relationships and actor knowledge are the outstanding design
problem. A fast physical-copy kernel alone cannot finish either ticket.

The follow-up investigation beginning at “Further research on packed relationships”
derives a stronger packed subset kernel, an exact cross-identity extension, a
single-forward-sweep option, and analytic elimination of some actor-copy queries.
It also identifies why their local bounds do not yet prove the complete design.

The original objective's suggestions to generalize conditional search and its
6,000-byte limit are superseded by the user's later no-search and 10,000-byte
requirements. Turn timing is now a hard gate. For batch validation, conservatively
apply the latency limit to a synchronized step of the complete batch; report
throughput separately. Lack of a GPU does not block design or implementation, but
GPU latency cannot be marked verified from CPU measurements.

## Findings from the existing implementation

The restored implementation already contains useful compact calculations:

- `grounding_support._alternating_reach` uses uint32 card masks and fixed
  path-doubling rounds. Its bound is `ceil(log2(N - 1))` for `N > 1`: four rounds
  for ten-card frames and five for 25-card frames.
- `copy_grounding` retains matching witnesses and repairs changed assignments.
- `identity_coverage.refine_absence` establishes certainty by excluding other
  suppliers and testing whether a complete counterexample remains.
- `rule_hierarchy.all_actor_variants` requires a fact in every active actor
  interpretation and requires at least one such interpretation.
- `selected_update._apply_following_views` already receives the original
  accepted/Follow gates. New evidence belongs at an existing update seam.

These calculations are preferable to another external inference engine. Régin's
cardinality-constraint algorithm establishes consistency with flow and obtains supported
edges from a residual graph. Its polynomial work avoids complete-hand enumeration but
uses augmenting-path traversal; this distinction must be explicit under the search ban.
[Original GCC paper](https://cdn.aaai.org/AAAI/1996/AAAI96-031.pdf)

The restored baseline also contains genuine interpretation trials:
`group_choices.MAX_COMBINATIONS = 256`, `first_choice`, `next_choice`, and
`decode_choice`. `semantic_queries` invokes retained-group repair. Therefore the
no-search requirement concerns shared existing inference, not only new action
hooks. Renaming these loops or fixing their trip count would not remove the
semantic enumeration.

## A small exact physical-copy specialization

This derived algorithm assumes independent slot domains and physical upper capacities.
It does not cover arbitrary correlated evidence or useful-copy lower bounds.

Let `D_i` be the 25-bit identity domain of occupied hidden slot `i`, and let `c_j`
be the remaining physical capacity of identity `j`, after visible/public copies
have been accounted for. First remove every zero-capacity identity from every
`D_i`. For each subset `S` of occupied slots, calculate:

```
N(S) = union of D_i for i in S
C(S) = sum of c_j for j in N(S)
```

The frame is feasible exactly when `C(S) >= |S|` for every subset. Replace each
identity with `c_j` interchangeable copy vertices to obtain this result from
Hall's theorem. With padded slots, subset cardinalities and unions must count
only occupied positions. [Hall theorem and proof](https://www.cs.utexas.edu/~misra/Hall-2021.pdf)

Assuming the frame is feasible, call `S` tight when `C(S) = |S|`. For slot `i`,
exclude the union of `N(S)` over tight subsets that do not contain `i`.

Proof: force an allowed positive-capacity identity `j` into slot `i`; remove `i` and
reserve one copy of `j`. Each remaining subset loses one capacity exactly when `j` is
in `N(S)`. Original feasibility means only a tight subset can now fail Hall's condition,
making the rule necessary and sufficient. Zero-capacity prefiltering is essential:
reserving an unavailable copy is invalid even if tight-set extraction fails to remove it.

This yields all supports without separate pin-and-repair queries. Four/five slots need
16/32 subsets; joint eight/ten-slot frames need 256/1,024 subsets.

### Capacity bitplanes remove the identity tensor

Standard Hanabi capacities are at most three. Pack three uint32 masks `C1`, `C2`,
and `C3`, containing identities with at least one, two, and three available copies.
Then:

```
C(S) = popcount(N(S) & C1)
     + popcount(N(S) & C2)
     + popcount(N(S) & C3)
```

Prefilter domains with `C1`. This calculation needs no
`[games, variants, subsets, 25]` capacity tensor. Subset unions and tight-set
support extraction take `O(n * 2^n)` work with `O(2^n)` table storage; building the
three capacity masks costs one fixed identity reduction. JAX provides population
count as a primitive. [JAX population count](https://docs.jax.dev/en/latest/_autosummary/jax.lax.population_count.html)

This plausible grounding specialization needs proved premises for each caller;
the same-looking marginal masks do not establish that a correlated frame qualifies.

## GPU batching and memory

`batching.map_games` vmaps the whole singleton operation for batches larger than
one. Consequently, the existing eight-frame tiling in
`grounding_batches.repair_frames` is **within each game**, with games parallelized
by the outer vmap. It is not a global queue of 160,000 frames drained eight at a
time. `map_active_rows` likewise operates on the singleton game's rows.

There is still a tail-work issue. In JAX 0.4.33, a batched while condition is
OR-reduced, and finished lanes retain old state through a masked selection. The
loop runs until every lane finishes; masking state does not imply that its body
work vanishes for finished games. [Pinned JAX loop lowering](https://raw.githubusercontent.com/jax-ml/jax/jax-v0.4.33/jax/_src/lax/control_flow/loops.py)

Likewise, vmap transforms a condition over individual examples into selection.
An expensive branch cannot be budgeted as free merely because most games do not
need its result. [JAX conditional semantics](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html)

For one uint32 subset-table leaf, the source-level size is:

```
4 * games * simultaneous_variants * simultaneous_owners
  * simultaneous_actions * subsets
```

For 1,000 five-player games with four-card hands, the following decimal sizes
illustrate why within-game axes must not all be expanded together:

| Simultaneous dimensions | One-hand table, 16 subsets | Joint-hand table, 256 subsets |
| --- | ---: | ---: |
| 32 variants | 2.048 MB | 32.768 MB |
| 32 variants, 5 owners | 10.240 MB | 163.840 MB |
| 32 variants, 5 owners, 48 actions | 491.520 MB | 7,864.320 MB |
| 4 variants, 1 owner, 1 action | 0.256 MB | 4.096 MB |

These are individual array sizes, not compiled measurements. Ten-slot frames have four
times as many subsets. The per-game limits mean below 10 MB persistent and 600 MB
temporary memory for 1,000 games, excluding other training allocations/backend overhead.

The proposed layout preserves the existing parallel game axis, shares
`[games, routes, ...]` record banks, and tiles only within-game owner, variant, or
action work. Boundary grounding should be reused across action rules. Reduce
results immediately into compact verdict/support arrays and reuse rolling
scratch; do not stack calculation history or duplicate the Route bank per action.
Tile sizes require later GPU evidence. Avoid a host or serial device loop over
the games. JAX's mapped primitives provide memory/parallelism tradeoffs, but their
use must preserve this outer game parallelism. [JAX map](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html)

Use fixed compiled loops rather than large Python-unrolled bodies. JAX `scan` lowers
to one loop operation, reducing compilation growth without proving execution speed.
[JAX scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html)

## Approaches not justified for the main implementation

An identity-by-identity subset DP can handle physical and typed useful-copy
counts when the assigned-slot subset is a sufficient state. A straightforward
recurrence has `25 * 3^n` transition pairs: 6,075 at five slots but 1,476,225 at ten
slots, per frame. Multiplying the latter across variants, owners, and action
queries is not a credible unmeasured default for 1,000 games. Correlated evidence
may require still more state.

Fast subset convolution improves ring-valued convolution to `O(n^2 * 2^n)`. Boolean
existence is not automatically such a ring; using counts adds arithmetic-range concerns.
It is not a drop-in HSM solution. [Original paper](https://arxiv.org/abs/cs/0611101)

Generic BDDs/MDDs are also unjustified here. BDD size can grow exponentially and
depend strongly on variable order. A fixed arena bounds allocation, not the size
required to retain all explanations. [Bryant's original paper](https://www.cs.cmu.edu/~bryant/pubdir/ieeetc86.pdf)

Compact-table bitsets efficiently filter a supplied relation table; they do not
make generating or storing all complete Route combinations cheap.
[Original Compact-Table paper](https://arxiv.org/abs/1604.06641)

Bounded-width dynamic programming needs a proof of a small width for this actual
constraint grammar. Shared cards, copy capacities, and conditional groups prevent
assuming that property. None of these techniques should recreate the abandoned
external engine under new filenames.

## The remaining semantic proof obligation

Ticket 4 requires retaining statements such as “slot A or slot B supplies R2.”
Independent masks that allow R2 in both slots also permit neither supplying R2,
so they lose the required information. Individually supported Route choices may
also conflict through shared cards or physical copies. Perfect filtering of each
separate constraint does not prove completeness for their conjunction.

Before choosing a storage change, the proposal must establish a compact evidence
grammar, its closure under repeated trusted actions and public card movement,
and its exact interaction with retained Route/Prompt constraints. It must also
preserve the distinction between observer possibilities and what the acting
player knows across all actor-hidden possibilities. Existing guarded variants
represent some disjunctions, but the current 32-row bound is not a proof that
repeated combinations always fit.

No research result here proves that the complete Ticket 4/5 grammar has a small
search-free representation. No impossibility or hardness result for that exact
grammar has been established either. The appropriate next milestone is a compact
semantic derivation and an integrated vertical slice, not broad deletion or a new
generic solver. Preserve the restored runtime while resolving this question.

## Validation boundaries

Hall and bitplanes are derived proposals; array sizes are arithmetic estimates.
There are no new measured timings, compiled memory results, or GPU acceptance results.

When hardware is available, measure synchronized full-batch latency and
games/second as well as per-game resource attribution. Do not report batch
latency divided by 1,000 as if it established individual response latency. Include
heterogeneous batches with difficult lanes, and separate compilation from warm
execution. JAX dispatch is asynchronous, so measurements must wait for completion.
[Official benchmarking guidance](https://docs.jax.dev/en/latest/benchmarking.html)

## Current measurements and their limits

The last completed Ticket 3 recheck is recorded in
`/private/tmp/hgroup-ticket3-recheck/result.json`. These are prior local results,
not new measurements and not GPU results:

| Measurement | Restored Ticket 3 result |
| --- | ---: |
| Five-player persistent state | 5,494 bytes/game |
| Largest persistent state across two to five players | 5,873 bytes/game |
| Five-player selected temporary buffers | 556,136 bytes/game |
| Five-player catalogue temporary buffers | 433,808 bytes/game |
| Maximum selected call across ten games | 31.643 ms |
| Maximum catalogue call across ten games | 42.863 ms |
| Selected cold compilation | 42.59–43.26 seconds |
| Both-executable memory-check compilation | 46.11–47.17 seconds |

The selected temporary allocation leaves only 43,864 bytes before reaching the
600,000-byte ceiling. Raising persistent storage to 10,000 bytes helps retained
state; it does not solve temporary pressure or combinatorial work. The timing
results cover 537 selected and 537 catalogue calls. They establish observed
baseline performance on those games, not bounded execution on every input.

The recheck passed 64 focused cases. Its protected verifier had zero replay
errors and 8,762 attributable snapshot differences, byte-identical to the
historical Ticket 3 verifier output. Its exit code was 1, not a clean verifier
pass. Future checks must distinguish that documented baseline from new changes
and explain every new difference without modifying the comparator or fixtures.

## Existing seams and search removal scope

Paths below are relative to `src/rl/conventions/h_group/` unless stated otherwise.

| Existing module | Keep or reuse | Remaining change |
| --- | --- | --- |
| `semantic_model.py` | Ordinary rule bodies and action classification | Supply an explicit modeled actor context instead of broadcasting actual-actor discard knowledge into other observers' explanations |
| `discard_semantics.py` | Discardability, lowest-slot order, chop | Consume contextual facts; retain complete priority semantics |
| `selected_evaluation.py` | Prepared physical state and frozen original knowledge | Remove repeated full projections for speculative guard requests |
| `selected_actions.py` | Selected action interface and original classification | Replace the query work stack with a fixed staged calculation |
| `selected_update.py` | Stable IDs, response/public lifecycle, atomic update | Retain trusted deductions before source removal and prevent duplicate evidence application |
| `query_frames.py`, `promise_preparation.py` | Coordinates, capacities, saved witnesses, shared omission ledger | Share prepared data rather than build another solver input bank |
| `convention_trash.py`, `identity_coverage.py` | Existing possible/absence comparisons | Reuse duplicate and discardability results; avoid another category solver |
| `clue_partition_search.py` | Existing public semantic contract only | Remove conditional guard branching and pending-work traversal |
| `group_choices.py`, `grouped_grounding.py` | Record and constraint meaning | Replace Cartesian complete-choice enumeration; a 256-visit cap does not satisfy no-search |
| `prompt_prefix.py` | Original ordered candidate semantics | Replace up to 120 prefix permutations; prove any subset state retains all later-relevant distinctions |
| `response_queries.py` | Required response questions | Consume shared bounded results instead of invoking another complete grouped traversal |
| `belief_projection.py`, `card_notes.py`, `profiler_evidence.py` | Canonical output calculation | Consume retained evidence without a second reporting inference path |

`clue_partition_search.next_request` at line 743 can keep processing pending
guards; 32 retained rows do not bound rejected branches visited. The complete
choice traversal is in `grouped_grounding._collect_support` at line 834.
`prompt_prefix.retained_prefix` at line 60 enumerates prefix assignments.
Removing only the top-level scheduler would leave the latter work in ordinary
projection and response processing.

`copy_grounding` and `matching_paths` additionally use bounded augmenting-path
traversal. This is distinct from interpretation enumeration, but must not be
silently exempted from a literal prohibition on search. The Hall specialization
provides a path-free option only where its stated premises hold. The existing
fixed bitset closure is useful algebra regardless of the eventual matching choice.

## Why the remaining relationship problem is concrete

This derived example is a proposed fixture, not an executed regression. It shows
why retaining only positive supplier clauses would omit ordinary discard order.

The actor's slot 0 physically contains R1, visible to the observer, while the
actor's own supported knowledge is R1/G1. Slot 1 is independently known B1 and B1
is already public Trash. The observer has two hidden independently weak-positive
cards x and y, each R1/G1. There are no other live R1/G1 suppliers, no required
finesse, and Early Game is inactive. Remaining cards can use other identities.
R1 and G1 each have three physical copies.

If x and y differ, every possible identity of slot 0 has a supplier, so slot 0
is known duplicated and takes discard priority. If x and y are equal, the actor
still considers the unsupplied alternative possible, so slot 0 is not known
discardable and discarding slot 1 follows. Observing that trusted discard retains:

```
(x = R1 and y = R1) OR (x = G1 and y = G1)
```

Both alternatives respect the observer seeing the actor's actual R1. The first
uses three R1 copies; the second uses one R1 and two G1 copies. Each individual
card still has the same R1/G1 mask. Weak-positive evidence avoids assuming two
strong useful-copy reservations of the same identity.

This relationship is outside conjunctions of unary masks, positive same-identity
supplier clauses, and ordinary per-identity capacity intervals: the R1 count
must allow zero and two while excluding one. More general signed constraints can
express it, but then their joint evaluation needs its own small-work proof.
Two existing variants can represent this example; repeated and overlapping
constraints are where a storage and evaluation bound is still missing.

The distinction also appears in actor knowledge. A later-slot discard requires
that each earlier slot is not known discardable. Each such failure can have a
different actor-compatible counterexample; requiring one common hidden hand to
witness all failures would be incorrect. Similarly, Early Game asks whether some
particular action is established available across actor interpretations. It is
not enough that each interpretation permits some possibly different action.

`semantic_model._reduce_variants` currently universally reduces individual rule
columns before combining them. Ticket 5 specifies the reverse order for sufficient
reasons: every interpretation must have a valid reason, which may differ by
interpretation. Add a reachable mixed-reason fixture and align the shared reducer
while retaining per-rule diagnostics. Preserve the original universally established
finesse duty, then apply its priority checks and interpretation-specific Save
exceptions before combining sufficient reasons within each interpretation.
Static inspection establishes this ordering difference;
no new reachable failing test has been run during this research.

`good_touch_semantics._observer_variant_overlap` explicitly uses conservative
per-slot overlap. That is not an exact test for overlap of complete hands:
relations {(R,G),(G,R)} and {(R,R),(G,G)} have the same marginals but no common
hand. Existing conservative veto logic cannot automatically become the exact
actor-visible grouping needed for new action explanations.

## Ticket 4 remaining acceptance catalogue

All items below remain open for Ticket 4. Later user requirements replace the
old numeric gates and the objective's suggested search implementation.

- [ ] Implement the Alice/Bob R2/G2 discard deduction, restore usefulness after
  source removal, and create no Prompt. Preserve competing explanations and
  exact correlated alternatives when two supplier slots are possible.
- [ ] Share modeled-actor discard facts across ordinary classification and
  explanations. Cover Trash/Duplicated, lowest-slot ordering, chop, required
  finesse, Early Game action availability, and physical-copy dependencies from
  unclued cards. Preserve actor own-hand ignorance, observer isolation, original
  verdicts, factual-only updates for violating/unclassified actions, stable IDs,
  catalogue immutability, and all alternatives without acceptance-case overflow.
- [ ] Route learned categories, notes, and verdicts through the existing complete
  canonical snapshot for capture, verification, profiler, and live consumers.
  Keep inference upstream with no HSM JSON round-trip or adapter-side inference.
- [ ] Run focused serial tests and `uv run verify-hgroup`; fix unrelated failures
  and explain minimal attributable differences. Preserve approved fixtures and
  protected verifier/comparator code; never capture, regenerate, or omit fields.
- [ ] Measure persistent state strictly below 10,000 bytes/game and selected and
  catalogue temporary buffers separately below 600,000 bytes/game. Retain exact
  correlated state without a concrete-hand table, action history, or persistent
  cross-boundary query cache.
- [ ] Run all ten complete five-player seeds separately and serially, including
  inference-heavy turns. Retain every selected and catalogue call duration and
  report separate maxima and means. Require every synchronized call below 100 ms and mean
  at most 40 ms, aiming for 30–40 ms or faster. Report fresh-cache compilation
  separately against the nonblocking 30–40-second target. Add the GPU batch
  validation described below; hardware-dependent results remain pending.
- [ ] Meet 800 code lines per file and 50 per callable, Google-style docstrings,
  understandable names, narrative comments, and spacing. Document original-Follow
  trust and run the fixed-baseline changed-size command below.
- [ ] Satisfy the later no-search requirement across shared runtime dependencies:
  no hidden-hand trials, guard backtracking, Cartesian Route/Prompt combinations,
  accepting-path enumeration, or moving that work into preparation/reporting.
  Every replacement has a small explicit work and memory bound at 1,000+ games.

## Ticket 5 remaining acceptance catalogue

Ticket 5 implementation begins only after Ticket 4 has been completed and
verified. Researching its needs now prevents an incompatible Ticket 4 design.

- [ ] Use the same mechanism for play and clue deductions. Preserve direct,
  independently playable, Good Touch, Prompt, and Finesse play explanations;
  competing clue Save/Play/connection meanings; joint ambiguity; Save exceptions;
  ordered responses; and independent connector identity guarantees.
- [ ] Only accepted originally Following actions without original overflow
  authorize compliance deductions. Preserve the saved pre-action verdict through
  successful plays and bombs. Prevent retrospective justification, hidden-truth
  leakage, transferred Prompts, and duplicate clue/response evidence. Choosing a
  clue must not imply other permitted actions were unavailable.
- [ ] Verify full seed-3 replay, incremental/replay equivalence, original
  narrow/catalogue/selected verdict parity, and canonical snapshot purity across
  all consumers. Keep HSM calculations upstream of serialization.
- [ ] Run focused tests serially and the protected full verifier. Resolve all
  unrelated failures and document only attributable changes; preserve every
  approved byte and comparison field, with no captures or regeneration.
- [ ] Meet strict 10,000-byte persistent and 600,000-byte selected/catalogue
  temporary limits. Preserve complete explanations without acceptance overflow,
  pruning, or new history. Revalidate the shared fixed-work GPU design.
- [ ] Run all ten complete seeds serially and record each game's maximum and
  mean complete-call duration, separately for selected and catalogue calls, with
  every individual duration retained. Keep every call below 100 ms and mean at most
  40 ms; report cold compilation separately as a soft target. Repeat the
  heterogeneous batch checks after adding plays/clues.
- [ ] Remove superseded clue-only orchestration once equivalence is established;
  retain convention rule modules. Update relevant domain/ADR documentation,
  satisfy 800/50 style limits, and run the fixed-baseline size check.

## Proposed fixed runtime pipeline

These are runtime stages, not an alternative acceptance-criterion work order.
Implementation follows the mandatory numeric order linked at the top of this file.

The intended interface remains `HSM.step_selected` and `HSM.evaluate_actions`.
One compiled selected step can contain a small fixed sequence of stages; it must
not rerun the whole engine for speculative card assignments.

1. Prepare shared physical/convention facts and original actor knowledge once.
2. Classify the actual selected action and save
   `accepted & original_follow & ~original_overflow` before deductions.
3. Calculate the exact observer-relative action restriction through shared rule
   functions, using bounded algebra whose retained state has been proved sufficient.
4. Commit trusted restrictions and existing clue/response evidence exactly once.
5. Apply the real response/public/removal/draw lifecycle and project resulting
   categories through the existing output path. A required post-action projection
   is part of the fixed pipeline, not speculative reclassification.

First specify the allowed relationship primitives and prove that the full discard
formula, overlapping Routes, and public lifecycle preserve them. Give explicit
bounds for records, scratch arrays, and repeated operations; 32 variants are
global across observers, not 32 per observer. The proof must cover two-supplier
OR, the equality example above, differing actor counterexamples, ordered Prompt
history, and mixed play reasons. If those cannot be represented and evaluated
within the budget, revise the design before broad code changes.

Then replace a local enumeration helper inside its existing module, preserving
complete support rather than just feasibility. Integrate the full discard slice,
finish its acceptance evidence, and only then connect play/clue explanations and
shared response handling. Avoid another `forward_*` namespace, generic symbolic
engine, persistent query cache, or separate category implementation.

The new no-search contract reopens the algorithm choice in ADR 0025/0027 and the
objective's Ticket 1 search machinery; it does not invalidate the independently
verified Ticket 3 category semantics. ADR updates should make that distinction
explicit. No ADR was changed for this research.

## Training scale validation to add

The training integration already calls `HGroupRuntime.step_selected` once per
batch in `src/rl/training/production_step.py`, and `training_update.py` carries
the state through a compiled rollout scan. Preserve this integration.

The existing 1,024-game case in
`tests/src/rl/conventions/h_group/test_compilation_memory.py` exercises a first
play from reset. It checks shapes and overflow but has no latency or temporary
ceiling assertion and no mixed conditional states. Extend that existing surface:

- Mixed 1,024-game inputs containing established Routes, trusted discards,
  clues, plays, Early Game, responses, and resets; compare batched lanes with
  singleton results to detect cross-game contamination.
- One difficult lane among easy lanes, then batches dominated by difficult
  states. Include dense allowed records and correlated deductions.
- Compiled batched memory accounting for arguments, outputs, aliases, temporary
  buffers, and total footprint. The per-game limits imply less than 10.24 MB
  persistent and 614.4 MB temporary memory at 1,024 games; this is a ceiling,
  not a prediction that the compiler scales the singleton allocations linearly.
- Synchronized whole-batch latency, maximum and mean, plus throughput separately.
  No host callback, per-game host scheduler, or `.item()`-driven semantic branch.
- Production rollout measurements with environment and policy allocations present.
  HSM temporary allowance is not the entire training device-memory budget.
- Review CPU-specific flags in `hsm_profiler/compiler_configuration.py` before
  using the profiler as a GPU acceptance harness. Keep core production JIT
  compilation independent of CPU-only optimization assumptions.

GPU hardware is unavailable. Prepare and inspect this path now; record GPU timing
and backend allocation evidence when hardware becomes available. Do not claim
the GPU hard gate passed, and do not substitute amortized time per game for batch
latency.

## Verification commands for later implementation

These commands were not executed for this analysis. Start with one specifically
relevant test file or selected nodes, such as:

```
uv run pytest tests/src/rl/conventions/h_group/test_discard_semantics.py -q
uv run verify-hgroup
uv run hsm-profiler --num-players 5 --num-games 1 --seed 0
uv run python scripts/check_changed_size.py 92d21eab27306766ecbbb15759fffa30a67d9b66
```

Run each profiler seed from 0 through 9 as a separate sequential invocation.
Focused integration fixtures belong near the existing discard, selected-context,
Prompt-response, connector-protection, and compilation-memory tests. Never run
an aggregate HSM/profiler/verifier pytest directory or a loop over all test files.
Follow the repo's uv dependency and JAX verification instructions when execution
starts. Preserve the user's deleted plan files and protected regression assets.

## Further research on packed relationships and fixed state subset calculations

This section records the next design investigation, also dated 2026-10-02.
Only this research document changed. No implementation, tests, or measurements
were performed. The formulas below are derived proposals, not performance results.
They give concrete exact algorithms for specified relation classes, including a
cross-identity discard example. They do not yet prove that the complete Ticket 4/5
grammar fits a sufficiently small state bound after actor-knowledge elimination.

### Represent an identity by its possible occupied-slot subsets

Let H be the number of hidden slots in one observer hand, at most five.
For identity j, store a uint32 word A[j]. Bit S is one exactly when j may occupy
precisely the hand-slot subset S. A complete assignment selects one permitted
subset per identity, with the subsets disjoint and their union the occupied hand.
Empty subsets matter: an identity can be absent without consuming a card.

This representation needs 25 words, or 100 bytes per observer, for its base factors.
That is one factorized relation context. Keeping separate factors for all 32
existing observer variants would instead require 3,200 bytes of factor payload.
These are candidate representation sizes, not a proposed new dense persistent
field or a complete HSM state measurement. Existing guards and sparse retained
records can generate temporary factors without storing every compiled word.
It is more expressive than individual card domains:

- A supplier OR for identity j removes subsets missing every eligible supplier.
- Equality of cards x and y permits both or neither in each identity's subset.
- Disequality removes subsets containing both x and y for each identity.
- A physical capacity removes subsets whose cardinality exceeds that capacity.
- A fixed typed useful-copy limit removes subsets with too many reserved slots.
- Conjunction of constraints on the same identity is a bitwise AND of its words.

These statements assume that the whole relation is a conjunction of such factors.
They do not establish closure under arbitrary cross-identity action explanations.
Useful-copy roles must already be fixed for the factor; conditional roles belong
in the additional relationship state described below.

### Pack all assignment-subset states into one machine word

Let F be a uint32 whose bit T says that previously processed identities can fill
exactly the slot subset T. Initially only bit zero is set. Precompute 32 words:

```
M[S] has bit T set exactly when (T & S) == 0
```

For one identity, the exact update is:

```
next_F = OR over permitted S of ((F & M[S]) << S)
```

The shift amount is the numeric slot mask S. If T and S are disjoint, their
bitwise union equals their numeric sum, so shifting bit T by S writes bit T|S.
This processes every compatible partial assignment together. It does not store
or visit complete hands. At five slots, one identity requires 32 fixed word
contributions; all 25 identities require 800. Four-slot hands use 16 contributions
per identity and only the low 16 bits of the words.

Each contribution can be masked by the corresponding bit of A[j], without an
adaptive branch. Unoccupied padded slots must be excluded explicitly. Final
feasibility is the bit for the complete occupied-hand subset.

The underlying operation is disjoint subset convolution, specialized here to a
Boolean relation with at most 32 subset positions packed in a machine word.
The faster ring-valued convolution literature does not by itself justify a
Boolean implementation, and this proposal does not assume that conversion.
[Original fast subset convolution paper](https://arxiv.org/abs/cs/0611101)

The Codeforces author's treatment of disjoint subset convolution provides the
same useful partition viewpoint; the 32-bit Boolean shift specialization above
is derived here. Another implementation study emphasizes layout, vectorization,
and the memory cost of transformed tables. Its CPU timings do not establish JAX
GPU performance. [Subset convolution interpretation](https://codeforces.com/blog/entry/92153?locale=en),
[Fastest bitwise convolutions](https://codeforces.com/blog/entry/151162?locale=en&mobile=false).

### Obtain all card supports with two fixed sweeps

Store a prefix word P[j] for the identities before j. Stream a suffix word Q[j+1]
backward for identities after j. For a full five-slot frame, reverse(Q) means
mapping subset index T to index 31 XOR T. It is a fixed bit permutation, implementable
with five stages of mask-and-shift operations. Smaller frames use the analogous
complement within their active subset width.

An occupancy subset S for identity j has exact complete support when:

```
A[j][S] and
(P[j] & (reverse(Q[j+1]) >> S) & M[S]) != 0
```

The intersecting bit T supplies the prefix slots; the suffix supplies exactly
the complement of T|S. Thus every occupied slot is assigned once and all factors
are satisfied. Precomputed words I[i], whose bits select subsets containing slot i,
then give each card's identity support by testing supported_subsets[j] & I[i].

Forward prefixes, backward suffixes, and support extraction total approximately
2,400 word contributions per five-slot frame. Core storage is 104 bytes for 26
prefix words, 100 bytes for identity factors, one suffix word, and small scratch.
These counts exclude preparation, retained relations, other HSM buffers, and
compiler/backend allocation effects. They are not measured end-to-end latency.

### A broader discard example proves that identity factors alone are insufficient

Extend the earlier equality example by allowing a third useful identity Y1:

- The actor's earlier slot supports R1/G1 and actually contains R1.
- A later actor slot is independently known B1, with B1 already public Trash.
- Observer cards x and y are independent weak-positive cards with domain R1/G1/Y1.
- No other live R1/G1 suppliers exist; there is no finesse or Early Game obligation.
- R1, G1, and Y1 remain useful and have their ordinary physical copy capacities.

The later-slot discard follows only if the earlier slot is not known duplicated:

```
NOT (supplier(R1) AND supplier(G1))
```

It rejects the observer assignment (R1,G1). Nevertheless, every per-identity
occupancy projection of that rejected assignment occurs in an accepted one:

| Projection of rejected assignment | Accepted witness |
| --- | --- |
| R1 occurs exactly at x | (R1,Y1) |
| G1 occurs exactly at y | (Y1,G1) |
| Y1 is absent | (R1,R1) |

Actor actual R1 plus the final witness uses three R1 copies, so that witness is
not excluded by physical capacity. Other identities are absent in both the
rejected world and suitable accepted witnesses. Therefore no conjunction of
per-identity occupancy factors represents this relationship exactly. Factors
separated by colour fail for the same reason.

This remains a source-derived proposed fixture, not an executed replay result.
The relevant source operation is the first known-Trash slot in
`discard_semantics.discard_facts`; the independent weak-positive premises require
a focused fixture before claiming the complete state is reachable in a replay.

### One additional bit solves that cross-identity relation exactly

Process R1 before G1. On the R1 transition, retain a bit b saying whether its
occupancy intersects the eligible supplier slots. Between these two identities,
the DP has two words, F[0] and F[1]. At the G1 transition:

1. Calculate whether G1 occupies an eligible supplier slot.
2. Reject the transition if that fact and b are both true.
3. Merge the surviving words and forget b: the entire relation is now checked.

Before R1 and after G1, the DP again needs only one word. Processing these two
identities adjacently minimizes the extra bit's lifetime. No complete hand,
Route combination, or speculative reclassification is visited.

A compact record can contain two identity indices, two supplier masks, the four-bit
allowed truth table, and observer/activity metadata. A NAND table is 0b0111 when
the two presence bits form its index. Approximately 6–8 bytes suffice for those
fields, excluding shared stable-card references and any required alignment.
The exact schema should reuse existing card and observer coordinates.

Other small factors can record their atoms and allowed truth table. An atom may
test presence in an eligible subset or a bounded count. Repeated atoms should be
shared rather than copied into every factor. A larger factor table grows as
2^number_of_atoms; calling it a record does not remove that cost.

### Generalize by retaining only facts that future identities still need

Let q summarize processed occupancy facts required by unresolved relationships.
At identity j, occupancy S updates that summary through a fixed transition delta.
Completed false relationships reject the transition; facts with no remaining
dependants are forgotten immediately. The exact recurrence is:

```
next_F[delta(j, q, S)] |= (F[q] & M[S]) << S
```

Each F[q] remains one word. For conjunctions of small factors, transitions can
append new predicate bits, check completed factors, and discard dead bits.
Reshape, gather, and OR reductions can implement those operations with work
linear in the number of summary states. An arbitrary transition table must not
be costed as linear if its implementation actually compares every source state
with every destination state.

The necessary bound is the maximum number Q of distinct future-relevant summaries
at any cut in the identity order. Two processed histories may merge only when
every future continuation has the same permitted/rejected result, with the used
slot subset carried separately. K live Boolean facts give Q <= 2^K, but logically
equivalent summaries may merge. Factor count and hand size do not themselves
prove a small Q. Choosing an identity order is a static planning decision, not
permission to run a runtime search for a favourable order.

With a uniform Q bound, forward, backward, and support arithmetic requires
approximately 2,400Q word contributions per five-slot frame. A prefix bank needs
104Q bytes. The more precise
work bound uses the sum of live state counts over the 25 identity positions.

| Q | Approximate contributions | Prefix bytes | Four-subset tile bytes |
| ---: | ---: | ---: | ---: |
| 16 | 38,400 | 1,664 | 256 |
| 256 | 614,400 | 26,624 | 4,096 |
| 1,024 | 2,457,600 | 106,496 | 16,384 |
| 4,096 | 9,830,400 | 425,984 | 65,536 |

Add another 4Q bytes for a rolling suffix, relation data, outputs, and other live
buffers. These figures are per frame, before games, observers, and interpretations.
Q=4,096 nearly exhausts the entire temporary allowance by itself. Even smaller
values cannot be accepted without counting every caller and measuring the GPU.

### A single forward sweep with retained support information

If one forward sweep through identities is required, carry marginal provenance
inside each sufficient DP state instead of storing prefixes and using a suffix.
For each (q,T), retain feasibility and H identity masks. The mask for slot i is
the union of identities it receives across all partial assignments reaching
that state. A transition carries those masks forward and adds identity j to
the slots in S; merging transitions ORs their masks.

This is exact if q,T is a sufficient state: all merged partial assignments have
identical permitted future continuations. Once an extension is accepted, it is
valid for every prefix represented by that state. The final masks therefore give
all supported card identities, without storing concrete hands. Feasibility must
be separate because the feasible empty assignment has all-zero provenance.

For H=5, two rolling provenance banks use 1,280Q bytes; packed feasibility adds
8Q bytes. The recurrence has 25 * 3^5 * 5 * Q = 30,375Q valid provenance edge
contributions, plus feasibility. This is not an emitted instruction count: gather
layout, padding, and OR reduction routing can add work. In the installed JAX
version, indexed bitwise OR must not be assumed to provide a cheap native scatter;
use explicit gathers and fixed reductions, and inspect the compiled result.
At Q=16, those rolling banks use 20,608 bytes. At Q=256 they use 329,728 bytes;
at Q=1,024 they already exceed
1.3 MB. Persistent relations are still retained as factors: replacing them by
the final marginal masks would lose the very correlations being preserved.

An alternative packs one reachable-subset word for each card/identity provenance
tag. At H=5 there are 125 such words per summary state, and the original shift
transition applies to each. Two rolling tag banks require 1,000Q bytes, plus
feasibility. Propagating every tag costs about 25 * 32 * 125 * Q = 100,000Q word
contributions before seeding newly assigned tags and routing summary states.
This offers another fixed layout, not a proven faster implementation.

The two fixed sweeps are considerably cheaper. Both variants are bounded dynamic
programming, with no adaptive retry loop. A fixed staged turn pipeline can use
the two-sweep version without speculative search; this distinction should be
explicit instead of quietly equating one turn pass with one elementary reduction.

### Public movement and temporary exclusions

For a publicly revealed removed card, first require its slot in the occupancy of
the revealed identity and forbid it in all other occupancies. Then delete its
slot bit, remap surviving stable cards, simplify the relationship atoms, and
eliminate resolved factors. A draw introduces a fresh slot, extending occupancies
subject to its domain and current capacities. It never inherits the removed
card's predicate simply because it takes the same hand position.

Persist trusted evidence factors. Rebuild physical and useful-copy filters from
current state. Persisting every temporary useful-copy exclusion would incorrectly
prevent usefulness from returning when an original supplier disappears.

### Analytic elimination of actor knowledge in restricted cases

Suppose actor-card domains are fixed independent of the observer assignment, and
only physical upper capacities couple the two hands. Let X be the observer hand,
n_j(X) its count of identity j, and c_j the capacity before assigning X. For each
subset T of actor slots, let N(T) be the union of their identity domains. Hall's
condition for an actor hand to exist is exactly:

```
sum(c_j for j in N(T)) - count(observer cards with identity in N(T)) >= |T|
```

This assumes X itself respects capacities, so no negative remaining capacity is
silently accepted. There are at most 32 actor-slot subsets. The result replaces
an actor-hand enumeration with bounded cardinality predicates on X. Supported
actor identities can similarly be characterized by positive remaining capacity
and the tight actor subsets excluding the queried actor slot. This is the same
Hall support argument from the earlier section, now retaining its dependence on X.
[Hall theorem and proof](https://www.cs.utexas.edu/~misra/Hall-2021.pdf)

Those predicates may still create a large relationship summary. Conditional
Routes, useful-copy obligations, and domains that change with X require more
than this independent-domain specialization. It does not justify a small Q for
the full engine merely because there are only 32 Hall inequalities.

There is a useful exact special case for universal actor knowledge. If the bad
actor possibilities are themselves one independent-domain matching problem,
build their Hall predicates using the bad actor domains. A bad actor possibility
exists exactly when every nonempty-subset inequality holds. No bad actor
possibility exists exactly when at least one inequality fails: an OR of at most
31 masked-count violations for five actor slots. Establish baseline actor
nonemptiness separately, so an inconsistent actor model cannot prove permission.
This avoids a joint ten-card assignment table. It applies only when the whole
bad-reason relation has the stated matching form; arbitrary negations of multiple
Route/Prompt/play reasons cannot be assumed to have independent domains.

In general, original actor permission requires the following observer relation:

```
HasActor(X) = exists Y: Legal(X,Y)
BadActor(X) = exists Y: (Legal(X,Y) AND NOT AnyValidReason(X,Y))
F(X) = HasActor(X) AND NOT BadActor(X)
```

Y includes the actor-hidden possibilities relevant to its knowledge. Different
actor interpretations may use different valid reasons. Combining bad Y values
across distinct X values would mix observer worlds. Exact elimination must retain
the future-relevant function of X, and can enlarge Q. The factor frontier before
elimination is therefore not a sufficient bound. The simple discard NAND example
admits a direct derivation from supplier coverage; the remaining rules need equally
explicit derivations. The literature establishes width-dependent quantification
bounds, not that this Hanabi grammar is either easy or impossible.
[Knowledge Compilation, Width and Quantification](https://arxiv.org/abs/1807.04263)

### Proposed integration within existing modules

- `grounding_support` and `copy_grounding`: prepare occupancy factors, run the
  packed subset calculation where its premises hold, and return full supports.
- `grouped_grounding`, `route_constraints`, and `prompt_prefix`: express retained
  relationships and original response order as factor atoms and sufficient live
  summaries; remove enumeration only after their exact replacement is established.
- `semantic_model` and existing convention rule modules: derive contextual action
  restrictions, preserve authority and priority checks, and combine sufficient
  reasons within each actor interpretation before universal reduction.
- `selected_evaluation` and `selected_actions`: share boundary preparation and
  freeze original classification, then call the fixed stages once per real turn.
- `selected_update`: commit trusted factors once, condition on public reveals,
  remap stable cards, and restore categories through existing canonical projection.

These are proposed responsibilities, not new files or a new external engine.
The next design requirement is a complete rule-to-factor catalogue with a proved
post-quantification Q bound and a record-capacity bound under repeated actions.
No arbitrary Q cap, dropped factor, or fallback search satisfies the objective.
The concrete kernels here solve more than the previous supplier-mask proposal,
but full Ticket 4/5 exactness, memory, and GPU timing remain unverified.

### Why other small competitive programming representations are insufficient

An equality disjoint-set structure cannot retain a supplier OR. Binary implication
closure handles a two-literal OR, but a possible three-supplier requirement
`a OR b OR c` is not a general 2-SAT relation. Its permitted assignments 100, 010,
and 001 have the forbidden assignment 000 as their coordinate-wise majority.
Every 2-CNF relation is preserved by that majority operation, including after
existentially removing auxiliary variables. Pairwise projections likewise lose
the clause: each pair can be 00 when the third variable is 1.
This rules out that proposed representation, not the whole Hanabi problem.
[Chen's treatment of Boolean constraint languages](https://arxiv.org/pdf/cs/0611018).

The actual rules also combine positive coverage with its negation through discard
priority. Neither an all-positive supplier language nor an equality-only language
is therefore closed under the required decisions. A general Boolean-expression
record can store the syntax, but its small size does not establish cheap exact
support queries. A general decision graph would repeat the earlier unresolved
arena-size problem.

An ordered Route is not necessarily an independent factor. The existing test
`test_retained_prefix_keeps_cross_stage_and_independent_group_conditions` in
`test_retained_prompt_prefix.py` requires an independently identified B2 in an
earlier original prefix to restrict a later prefix to B3 instead of G3, even after
the original red prerequisite expires. A local Prompt DP must therefore expose
its incoming and outgoing completed-colour facts and relevant live-card labels.
Returning only a feasible flag or marginal identities would fail the contract.

Rank-ordered stages do not prove a small separator: multiple groups share cards
and ambiguous focus identities connect their alternatives. Exact elimination's
cost depends on the largest intermediate relation. An acyclic direction on the
arrows is insufficient. [Dechter's original elimination framework](https://ics.uci.edu/~dechter/publications/r76A.pdf).

### The exact actor distinction still needing a bounded representation

For one fixed observer prefix, the possible actor assigned-slot subsets can fit
in a 32-bit word. But different observer prefixes can produce different words.
The number of such words is not 32. The generic bound is 2^32; this is not a claim
that actual Hanabi states attain it. Merging different words by OR can lose the
information needed to decide that no bad actor completion exists for a particular
observer hand.

This is the same structural issue that appears when projection of an automaton
creates nondeterminism and complementation requires distinguishing sets of states.
The source describes the general phenomenon; no runtime automaton determinizer is
proposed here. [MONA authors' manual section 3.2](https://www.brics.dk/mona/mona14.pdf).

Independent physical matching has additional structure, and the Hall shortcut
uses it. Retained equality already invalidates a blanket matroid shortcut:
an identity prefix may permit no slots or both equal slots while excluding either
singleton. That family is not hereditary. Representative-set algorithms requiring
a matroid cannot simply be applied to it.

The final design therefore needs explicit templates that turn each required
actor decision into the bounded relation operations above, with a proof that
their composition and public simplification keep Q and retained record count
small. It cannot assign an arbitrary Q limit, hide overflow, or call an actor
state word a bound on the number of observer classes.

The 100-byte and 2,400-contribution figures describe one hand after the actor
dependencies have been handled. Existing joint observer/actor frames contain
up to ten slots. Their subset table has 1,024 positions, so it cannot use the
same one-word bounds. Nor can a per-frame estimate be presented as a whole-turn
estimate: every owner, observer variant, omission query, and requested action
must be counted. Reuse of prepared facts is necessary to keep those multipliers
out of the main path. All source-level memory estimates still require compiled
measurement before acceptance.

## Conditional whole-turn resource budget

These are planning scenarios, not new measurements or established bounds. The
baseline remains `/private/tmp/hgroup-ticket3-recheck/result.json`: selected
mean 3.72 ms / maximum 31.64 ms; catalogue mean 12.48 ms / maximum 42.86 ms,
across 537 calls of each interface. No code or tests were run for this estimate.

For the literal single-forward provenance recurrence above, H=4 requires 520Q
bytes per live frame and approximately 8,100Q provenance contributions per
frame. H=5 requires 1,288Q bytes and 30,375Q contributions. Contributions are
source recurrence terms, not emitted instructions, memory transactions, or
cycles; predicate preparation, routing, feasibility and outputs add work.

At H=4,Q=16, one frame therefore contributes about 129,600 terms. With F full
relational calculations per turn, the total is 129,600F: 4.15 million at F=32,
20.74 million at F=160, or 103.68 million at F=800. The current owner-query
shape can reach 32 variants * 5 owners * 5 query modes = 800 positions before
other stages. Replacing every position with the new recurrence is not a cheap
whole-turn design. F<=32 would require substantial exact result sharing or
analytic shortcuts; it is an estimate condition, not an achieved property.

An engineering bet, conditional on Q<=16, F<=32, cheap actor elimination, and
replacement of existing combinatorial work, is about 25 ms for an ordinary
selected call (15–35 ms planning range), 35 ms for an ordinary catalogue call
(20–45 ms range), and 40–80 ms for inference-heavy calls on the current local
platform. Confidence is low: these are judgment-based estimates, not a fitted
cost model. They do not establish a worst-case bound or compliance. The mean
target remains <=40 ms and every synchronized call must remain <100 ms.

For persistent storage, budget 24 bytes per retained record plus 256 bytes of
metadata. Neither this complete record layout nor its sufficient capacity has
been established. With existing state of 5,494–5,873 bytes:

| Retained records | Added bytes | Total bytes across configurations |
| ---: | ---: | ---: |
| 96 | 2,560 | 8,054–8,433 |
| 128 | 3,328 | 8,822–9,201 |
| 160 | 4,096 | 9,590–9,969 |

The last row leaves essentially no margin. Dense additional occurrence banks
for all 32 variants would instead add 3,200 bytes before retained records;
the scenario assumes temporary compilation of those factors. Records must be
deduplicated and simplified exactly across public card movement. A compact
record count does not imply small Q; Q depends on simultaneous dependencies.

For temporary storage, use two live frames, reuse the buffers, and provision
8,192 additional bytes for preparation/output scratch. This 8,192-byte allowance
is a budget, not an audited upper bound. Add these to existing five-player
selected 556,136 bytes / catalogue 433,808 bytes:

| Q | Added forward banks | Selected planning total | Catalogue planning total |
| ---: | ---: | ---: | ---: |
| 8 | 8,320 | 572,648 | 450,320 |
| 16 | 16,640 | 580,968 | 458,640 |
| 32 | 33,280 | 597,608 | 475,280 |
| 64 | 66,560 | 630,888 | 508,560 |

At Q=16 the selected scenario has only 19,032 bytes remaining below 600,000.
Q=32 leaves too little margin to rely on. Five-slot hands have larger forward
banks but smaller baseline temporaries: for three players,Q=16 yields
451,656 + 41,216 + 8,192 = 501,064 selected bytes. These additive scenarios
neither account for all compiler buffers nor credit buffers removed by replacing
old work; actual compiled peaks can move in either direction.

At 1,024 games, Q=16 five-player accounting gives roughly 595 MB selected or
470 MB catalogue temporary payload, and about 8–9.5 MB persistent payload for
the proposed record budgets. These are separate call budgets, excluding network,
rollout, executable and allocator memory. GPU batched layout must be measured.
No GPU latency follows from the local single-game timings or operation counts.
Warm, device-resident calls must be synchronized before recording completion;
JAX dispatch is asynchronous. [JAX benchmarking](https://docs.jax.dev/en/latest/benchmarking.html).
