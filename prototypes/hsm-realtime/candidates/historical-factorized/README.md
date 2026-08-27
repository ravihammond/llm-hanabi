# Historical Violation/Source factorization prototype

Status: `VIABLE` component with the second independent review's corrections
passing isolated regression gates but not yet independently re-reviewed. This is an isolated
research prototype, not production HSM code, not a complete selected-action
path, and not a `FINALIST` or `QUALIFYING` result.

## Question and answer boundary

Can all accepted historical roots avoid separately compacting, normalizing,
and pair-joining up to 181 selected rows by compiling the source-reviewed 42
primitive Violation/Source boxes once per transition and then aggregating
Sources chronologically by Stable Card?

The executable answer is conditional but positive for the modeled seam:

- `factorized.py` compiles the complete fixed `H=72`, rank-42 primitive tensor
  into five distinct packed unions using a root-local `lax.map` body;
- it reuses guarded 2-Save boxes both as negative Focused-Clue evidence and as
  Source response evidence;
- it calls the independently reviewed `chronological_source_masks` component
  for exact query-before-add Source aggregation at every supplied disabled-
  Source cut;
- it preserves the nine-classifier universal-Violation output, the final
  universal-Violation bit, satisfiability, root-local capacity evidence, and
  separate specialization validity; and
- its direct dense-row differential passes on the required trusted seed-0
  prefixes B3, B18, and B51, including disabling B51's sole emitted Save
  response Source in the second cut.
- `adapter.py` now performs activation-normalized accepted-history compilation,
  shared-context construction, canonical-plan normalization, writer
  authentication, fixed-family packing, and ordered Source/output validation
  entirely with JAX arrays; and
- the private integration compiles the five families once, queries stage 0, derives
  the disabled-Source cut with the protected Mistaken transfer, and optionally
  queries stage 1 without rebuilding the joins. Exact live-rank dispatch uses
  buckets 2/8/16 with an exact rank-42 fallback; and
- `retained_integration.py` calls the retained chronological compiler and
  immediately consumes its opaque result in one private surface. Its fixed-
  width chunk schedule compacts positive lanes and serializes their pair joins
  with scalar `lax.map`, so it does not `vmap` the expensive conditional.

This does **not** yet answer the complete turn-latency question. The revised
selected integration accepts a prepared-boundary/request batch plus the opaque
retained state, not a caller-supplied chronological compilation. It invokes the
retained compiler internally, then derives the accepted plan, completeness bit,
shared physical context, and played Stable Cards before any pair join. Replay
preparation remains upstream. Raw compilation records exist only behind
explicitly named test-only differential helpers. An independent review rejected
the prior adapter's `H*L*FI` Source certificate after measuring a 1.60-GiB CPU
temporary. The ordered rewrite later lowered with a 118.65-MiB compiler
temporary, but that was before the present owner, early-guard, linear-scatter,
and retained-integration corrections. The new focused gate passed 8/8 and the
expanded regression file then passed 35/35. Existing timing predates every
adapter.

## Authority and exact scope

The governing source evidence is:

- `docs/reference/hsm-runtime-complexity-audit.md`, especially §§5--9,
  §§10--12, and §13;
- `evidence/reviews/rectangle-rank-source-audit.md` for the independently
  approved 42-primitive rank, writer census, polarity law, Source mask
  equality, memory envelope, and root-tiling requirement;
- `evidence/current/violation-mask-factorization-lemma.md` and
  `evidence/reviews/violation-mask-factorization-review.md` for the fixed
  classifier slots and chronological Stable-Card aggregation proof;
- `evidence/reviews/accepted-history-fit-certificate-review.md` for the
  distinction between `A_safe`, `A_complete`, and the poisoned raw aggregate;
  and
- the protected schemas and writers under
  `src/obl/obl_train/conventions/h_group/**`, imported read-only.

The prototype does not alter or monkey-patch any protected module.

## Exact input contract

`FactorizedHistory` uses static five-player geometry:

```text
shared exact base X                    uint32[12_208]
primitive validity                    bool[72,42]
primitive four-axis boxes             uint32[72,42,4]
source-free scalar Violations          bool[72,9]
Source metadata and logical map        fixed S=72, H=72
historical root geometry               fixed H=72
root selected-row fit                  bool[72]
disabled Source cuts                   bool[K,72]
A_safe, A_complete, shared-base-valid  three distinct scalars
```

That struct is the fixed-IR component contract and remains the independent
oracle surface. The selected integration deliberately exposes no raw
`ChronologicalKnowledgeCompilation` or chronology-result argument. Its private
entry is:

```text
_resolve_retained_history_chunk
    boundary/request/state chunk
    -> retained compiler
    -> cheap authenticated IR/status
    -> compact positive lanes
    -> scalar compile/stage 0/protected Source cut/optional stage 1
```

The retained state is the chronology prototype's opaque, compiler-produced
carry with its exact profile, generation, mirror, repair, and prefix
invalidation checks. The chronology compiler constructs its literal plan and
all actor projections inside this same surface; the factor adapter immediately
consumes that result. This is architectural provenance under the opaque-state
contract, not a hash, type-based authentication claim, or a promise that an
arbitrarily forged internal result is self-authenticating. An external caller
cannot supply either a historical actor-mask table or a live literal plan to
this entry. Raw records remain usable only by `_build_test_only_*` and
`_resolve_test_only_*` differential helpers, which are not selected APIs.

The played-card vector is derived internally from public Stable-Card hand
geometry, never hidden identity. `A_complete` is the typed output of the same
activation-normalized accepted-history invocation whose plan is adapted. The
shared base is rebuilt from that plan and the exact expected ONTIC frame. No
selected adapter accepts a caller-supplied base, context, played-card vector,
completion Boolean, actor projection, or literal plan.

The coordinate certificate also checks replay/request target, evidence,
observer, five-player topology, current actor, root prefix/action/actor rows,
Source-graph `built_through_boundary`, expected Knowledge Frame ID, action
topology, and the compilation's current hand/card/domain fields. Thus a
different observer, stale Source graph, or tail-valid mutated base cannot be
smuggled through a free context record. The retained compiler's solver-refined
valid-card masks must be nonempty low-25-bit subsets of the prepared evidence
masks, with exact Stable-Card/valid geometry and zero invalid padding; equality
would incorrectly reject legitimate Knowledge-Frame refinement.

Every live box contains four nonempty 25-bit masks. Invalid padding is zero.
Within each family slice, validity is a prefix. The fixed slot layout is:

| Slots | Rank | Primitive owner | Compiled family |
| --- | ---: | --- | --- |
| 0 | 1 | ordinary positive Focused Violation | Focused positive |
| 1 | 1 | guarded Finesse set | Finesse negative |
| 2--6 | 5 | guarded 2-Save clauses | 2-Save negative/Source |
| 7--40 | 34 | positive Good-Touch Violations | Good Touch |
| 41 | 1 | merged ordinary Save Source | ordinary Source |

Only Play Response, MCVP, Early Game, and Trash Before Chop may appear in the
scalar table. Focused Clue and Good Touch are represented by their physical
families; Prompt Response, Finesse Response, and Save Principle have no current
Violation writer. The executable validator rejects every other scalar ID.

`shared_base_valid` certifies the separately reviewed all-false shared ONTIC
physical relation. This kernel checks its packed tail but deliberately does not
re-solve or trust an unchecked base. `A_safe` certifies stored-plan structure;
`A_complete` certifies activation-normalized writer completeness. The raw
`history.within_capacity` bit is not accepted as either certificate: it is
false on all three captures because inactive Play/Discard roots poison the
clue writer's raw fit, even though active writers fit.

The full schema stores `source_by_transition` at global `T=89`, whereas this
five-player selected runtime has logical `H=72`. The adapter takes the proved
logical prefix `[:72]`; every valid Source transition is separately required
to lie below 72, and the bidirectional Source scatter remains validated. This
is a capacity distinction, not silent truncation of a valid five-player root.

## Writer-to-IR mapping

`capture.py` is the independent host oracle. The timed-path candidate in
`adapter.py` maps the same current Violation writers with fixed-shape JAX
operations:

| Protected writer | Exact factorized treatment |
| --- | --- |
| `append_rule_licenses`: positive ordinary Focused Violation | slot 0 |
| same: negative guarded Focused Violation | paired focused output classifies its set as Finesse (slot 1) or 2-Save (slots 2--6) |
| same: positive Good-Touch Violation | slots 7--40 |
| same: scalar MCVP Violation | scalar classifier 6 |
| `append_classification_licenses`: resolved Play/Discard Violation | scalar classifiers 1, 7, or 8 |
| `_append_source_save_response_licenses` | not duplicated per root; paired Save outputs create one canonical `S_s(x)` |

Focused interpretations distinguish guarded families losslessly: `PLAY` owns a
Finesse set and `TWO_SAVE` owns a guarded 2-Save set. Ordinary Five-, Two-, and
Critical-Save rows name one focus Stable Card, so their identity masks merge
into one unary box. Every live physical set must have exactly one mapped
Focused-Interpretation/output owner, and that sole meaning must be exactly
`PLAY` xor `TWO_SAVE`; any mapped Five/Critical Save is rejected. For 2-Save,
the output must expect the set to be true. For every active DNF clause, the
adapter intersects all MATCH and EXCLUDE atoms on the focus Stable Card and
proves that exact allowed focus mask is a subset of the output's direct mask.
Atoms on other cards contribute FULL. This proves the reused set implies the
direct Source gate without increasing rectangle rank. The adapter validates Source-response
rows as an exact ordered prefix at every root and compares Source, polarity,
classifier, Decision/Guard/null prerequisites, card/mask and padding, physical
set IDs/expected values, and formula fields with paired outputs. Payload-equal
non-Save interpretations are excluded from the Save opportunity prefix.
Per-root actual and expected counts must match; `jnp.nonzero(size=FI)` packs
both table-order prefixes and compares paired payloads position by position.
This preserves duplicate rows without hashes and rejects missing, extra, or
reordered responses in `Theta(H*L + H*FI*d_payload)`, where `d_payload` is the
fixed padded schema field width, rather than the independently rejected
`Theta(H*L*FI)` broadcast.

Every owned Finesse or guarded 2-Save predicate set must additionally have one
canonical source-free Focused Follow row and one canonical negative Focused
Violation row with the same set, Source-transition root, and clue action.
Scatter-counting by set ID proves the bijection in `Theta(L+P)` and rejects a
missing, duplicate, orphaned, or wrong-owner half-pair.

The B3/B18/B51 corpus happens to contain no physical-predicate set. Therefore
the real-plan differential covers ordinary Focused/Good-Touch/scalar rows and
B51's ordinary Save Source. Synthetic canonical writer packages now exercise
both guarded Finesse and guarded 2-Save mapping plus missing/duplicate/wrong-
owner negatives. New, not-yet-run regressions separately attack an extra mapped
Critical Save, false set expectation, and a direct focus mask not implied by
the set. No captured reachable set row exists; that empirical gap remains
explicit.

## Algorithm

The retained/compiler and adapter first build the normalized primitive IR and
run every fail-closed cut-independent certificate, including Source-map
chronology, before any pair join. They then test for a positive historical
Violation. Invalid or no-positive histories return the exact empty Mistaken /
disabled-Source result with `pass_count=0`; a scalar `lax.cond` encloses family
compilation itself. This is the intended Turn-0 runtime short circuit. Because
the predicate is dynamic, a compiled executable may still contain the branch's
join code; no post-correction runtime timing claim is made yet.

For each transition independently, the kernel constructs 25-by-25 membership
tables for the left and right axis pairs. A five-family, rank-42 exact integer
pair join computes each OR of boxes. `lax.map` keeps the dangerous join result
root-local instead of materializing `[72,5,625,625]`:

```text
for r in lax.map(0..71):
    family[r,0] = OR ordinary Focused positive boxes
    family[r,1] = OR Finesse boxes
    family[r,2] = OR 2-Save boxes
    family[r,3] = OR Good-Touch boxes
    family[r,4] = OR ordinary Source boxes

focused_violation[r] = family[r,0] AND NOT (family[r,1] OR family[r,2])
good_violation[r]    = family[r,3]
S[s] = family[source_transition[s],2]
       OR family[source_transition[s],4]
```

The exact bucketed variant first compacts the live descriptors while retaining
their family IDs, then selects rank 2, 8, 16, or 42 with `lax.switch`. Every
branch computes the same Cartesian-box union; rank 42 is the universal
fallback. Synthetic roots around every boundary (`0,1,2,3,7,8,9,15,16,17,41,42`)
use sparse cross-family layouts and are compared byte-for-byte with the
unbucketed oracle.

For a fixed batch chunk, cheap preparation/status is vectorized but expensive
positive lanes are compacted with `jnp.nonzero`. A scalar `lax.map` visits those
slots and keeps the family-compile conditional scalar; results are scattered
back to the chunk. Callers must use this explicitly compiled fixed-width chunk
surface, not outer-`vmap` the scalar helper. Chunk widths and whole-batch memory
remain measurement obligations.

For each supplied cut `D`, the chronological scan maintains
`card_acc[D,StableCard]`. At transition `r`, it first returns the accumulated
mask for the Stable Card played by root `r`; only afterward does it add the
Source born at transition `r`. Disabled Sources add zero. Thus a clue cannot
license its own earlier root, and multiple prior Sources for one card OR
together without an `H*S` join.

The query stage intersects only with the shared base `X`. It preserves the
positive-minus-negative rule law, then computes:

```text
satisfiable[r]       = root_evaluable[r] AND ANY(X)
universal_rule[k,r,c]= satisfiable[r] AND X subseteq V[k,r,c]
universal_final[k,r] = satisfiable[r] AND X subseteq OR_c V[k,r,c]
```

Scalar true channels are handled without allocating full-universe masks.
Focused positive and negative masks never mix before subtraction. Source masks
only add positive Play-Response evidence.

For Mistaken Action, the integrated path does not accept a host-precomputed
second cut. It retains the cut-independent compiled families, queries the
empty cut, applies protected-equivalent historical-proof and Source-disable
logic on device, conditionally queries the derived cut, checks cut stability,
and publishes compact Mistaken/disabled-Source state. The second query reuses
the same compiled arrays.

### Correctness sketch

1. Each normalized primitive is exactly a conjunction of four unary identity
   masks; the pair join is exactly its Cartesian box and integer `>0` is exact
   because the largest family rank is 34.
2. The independently reviewed writer census exhausts current Violation routes;
   the adapter rejects any row outside it, proves the guarded writer-pair
   bijection, and validates every ordered Source/output response prefix.
3. Guarded Focused rows are the only negative licenses. Therefore
   `ordinary_positive & ~(finesse | two_save)` is the exact current classifier
   reduction, not heuristic pruning.
4. Exact sole-owner typing separates `PLAY` Finesse from `TWO_SAVE`, and every
   2-Save clause structurally implies its paired true-expected direct focus
   mask. The same 2-Save union is therefore valid both for Focused retraction
   and `S_s`; mapped other Save meanings fail the specialization.
5. Induction over the chronological scan proves `card_acc` contains exactly
   enabled earlier Sources grouped by Stable Card before each query.
6. Packed subset tests are Boolean universal quantification over the exact
   shared physical relation. Empty `X` is never reported universal because all
   outputs are satisfiability-gated.

These statements are conditional on all three certificates and the current-
writer schema. Invalid inputs return `valid_input=false` and zero semantic
outputs. This prototype has no latency-qualified general fallback.

## Complexity and memory

With `H=S=72`, `R=42`, `A=25^4`, pair-state width `Q=25^2`, packed width
`W=12,208`, fixed schema payload width `d_payload`, and supplied cut count `K`:

```text
primitive descriptor bytes  = H*R*4*4 = 48,384
pair-join work envelope      = H*R*Q^2 = 1,181,250,000 integer MACs
chronological Source work    = Theta(K*(H+S)*W)
query work                   = Theta(K*H*W + H*9)
ordered Source certificate   = Theta(H*L + H*FI*d_payload)
scalar route scatter         = Theta(L + H*9 output initialization)
guarded set/gate certificate = Theta(L + FI*set_capacity + FI*clauses*atoms)
retained family payload      = H*5*W*4 = 17,579,520 bytes
retained Source payload      = S*W*4   =  3,515,904 bytes
one root-local join result   = 5*Q^2*4 =  7,812,500 bytes
```

History cannot introduce a nested root-by-Source rectangle join: primitive
rank, `H`, `S`, `K`, and every array shape are fixed. The chronological term is
linear in the fixed logical prefixes. A valid no-positive lane pays the
certificates but zero runtime pair joins. These are proved operation/payload
bounds, not wall-clock claims or allocator peak measurements.

The pre-adapter, unbucketed component benchmark on the declared CPU measured
30 synchronized warmed samples at scalar width one: p50 `0.144698 s`, p99
`0.146920 s`, maximum `0.147015 s`; first execution after compilation was
`0.146910 s`. Whole-batch `vmap` width four measured p50 `0.551207 s`, p99
`0.557958 s`, maximum `0.558805 s`, and `7.2504` games/s. These numbers are
`MEASURED` for the fixed-IR component only, not the device adapter, accepted
history, context, complete selected action, or bucketed variant.

The pre-adapter executable memory report is a hard unresolved batch limitation: scalar
output/temporary storage was about `21.10/23.93 MB`; width-four `vmap` reported
about `84.39/95.91 MB`. Naively scaling this materialized-family API to a large
training batch is untenable. The integrated resolver returns only compact
Mistaken/disabled-Source state and may allow output dead-code elimination, but
it has not been executed or timed. The independently reviewed rejected
`H*L*FI` adapter reported 1,714,647,216 temporary bytes at width one. After the
ordered rewrite, an independent lower/compile-only B51 diagnostic reported
124,408,952 temporary bytes and a 1,406-byte compact output; that diagnostic
predates the present corrections. The new linear scalar scatter removes the
source-level `bool[72,9,L]` broadcast, and the explicit static chunk API
serializes active family joins, but neither post-correction HLO nor any chunk
width has been measured. Independent JAX re-review and measured complete chunk
widths are required before any batch-suitability claim.

## Modeled and unmodeled semantics

Modeled exactly within the declared seam:

- the reviewed shared all-false ONTIC physical base, including empty worlds;
- all current-emitted historical Violation classifiers;
- the sole negative-license family and positive-minus-negative reduction;
- canonical ordinary and guarded Save Source masks;
- Stable-Card chronology, Source availability, caller-supplied fixed cuts,
  query-before-add ordering, and bidirectional Source IDs;
- per-root 181-row/four-direct-predicate fit and global fit conjunction;
- `A_safe`, `A_complete`, and shared-base validity as separate gates;
- device-only retained chronology invocation, accepted-history/context
  construction, coordinate certification, canonical-plan normalization, writer
  authentication, pre-join no-positive guard, packing, stage-0 proof, monotone
  Source disabling, optional stage 1, stability check, and final Mistaken
  publication;
- nine classifier outputs, final universal Violation, and satisfiability; and
- static JIT shapes, exact rank buckets, and an explicit compacted/scalar-
  `lax.map` schedule for one fixed batch chunk.

Not modeled or not yet integrated:

- Follow masks or the current selected-action classifier;
- replay preparation before the private retained-history surface;
- diagnostics/work counters and a complete selected-action caller;
- convention output/state transitions beyond the historical Violation inputs;
- arbitrary generalized schema rows, predicate formulas, Decision/Guard-
  dependent licenses, non-ONTIC frames, more than four ambiguous cards, or a
  failed specialization/capacity certificate; and
- any universal claim over all legal games from the three captured prefixes.

The decisive remaining integration blockers are outside or around this seam:
complete selected-action composition and timing, wider convention/corpus
coverage, independent re-review, and measured memory-safe batch widths. The
adapter rejects a current-emitted plan outside the certified writer/rank/
frontier fragment; no hard-bounded general fallback is implemented or claimed.

## Tests and evidence

`test_factorized.py` includes:

- an exact differential between the five-family pair join and the prior
  independent rectangle row loop at all rank capacities;
- negative Focused retraction, Good Touch, and scalar hierarchy cases;
- chronological query-before-add behavior under two different cuts;
- malformed `A_safe`, `A_complete`, base, descriptor, scalar, Source-map, and
  root-capacity cases, plus Source-response payload corruption;
- exact boundary-adjacent rank equivalence with sparse cross-family layouts;
- compile-once queries at two cuts and the B51 on-device stage-0/derived-cut/
  optional-stage-1 resolution against an independent dense-row oracle;
- request/context/A-complete coordinate negatives, including a changed
  observer, stale Source-graph boundary, and tail-valid altered base barred
  from the selected surface;
- synthetic canonical Finesse and guarded 2-Save packages with missing,
  duplicate, and wrong-owner license-pair negatives;
- ordered Source-response duplicate, missing, extra, and reorder checks;
- MCVP-enabled differential coverage, empty exact base behavior, and exact
  selected-row counts 180/181/182;
- heterogeneous width-two `vmap`; and
- direct 25^4-world dense-row comparisons for every root/classifier/cut of
  trusted seed-0 B3, B18, and B51.

The first run exposed the global-`T=89` versus five-player-`H=72` map mismatch:
11 tests passed and all three captured cases were rejected before evaluation.
After the explicit logical-prefix correction, the three targeted captures and
then the full 14-test file passed. Later adapter testing retained two further
negative findings: a fixture-only discarded `request` binding, and an overly
broad Source multiset comparison that counted a payload-equal non-Save
interpretation even though the protected writer iterates Save meanings only.
After the source-grounded correction, B3/B18/B51 plus corrupted-Source tests
passed 4/4, then the complete prototype-local file passed **22/22** in one
process. Independent review then found the quadratic-broadcast memory blocker,
guarded-pair gap, and unauthenticated input surface. The first targeted rerun
retained five certificate/fixture failures; after two source-grounded narrow
corrections, the identical target passed 13/13 and the complete expanded file
passed **35/35** in one serialized process. This is component correctness
evidence, not end-to-end parity or latency evidence. The second re-review then
found the sole-owner/2-Save implication, raw-record provenance, precompile
Turn-0 guard, scalar broadcast, and explicit-batch gaps. `test_rereview.py` now
contains three guarded-package counterexamples, actor-mask/live-plan interface
negatives, B0 pre-join status, exact linear scatter, and scalar chunk-schedule
checks. Its first run passed 7/8 and exposed only a fixture assumption: the
literal compiler has no initial Action License row. After selecting its first
live Identity Restriction instead, that node passed 1/1 and the file passed
8/8. The frozen 35-case regression then passed 35/35 in about 258.97 seconds;
the process was not wrapped with an RSS collector, so no peak-RSS value is
available. No mismatch is hidden or deleted; completed runs are recorded in
the correctness JSON.

Machine-readable evidence:

- `results/captured-census.json` — B3/B18/B51 protected table census;
- `results/correctness-2026-08-26.json` — commands, initial failure, correction,
  and final test result;
- `results/benchmark-cpu-2026-08-26.json` — fresh-process pre-adapter,
  unbucketed component timing evidence; and
- `environment.json` — exact software/backend/hardware context.

## Reproduction

From the repository root:

```bash
uv sync
uv run python -c "import jax; print('JAX:', jax.__version__)"
uv run pytest prototypes/hsm-realtime/candidates/historical-factorized/test_rereview.py -q
uv run pytest prototypes/hsm-realtime/candidates/historical-factorized/test_factorized.py -q
uv run python prototypes/hsm-realtime/candidates/historical-factorized/census.py
uv run python prototypes/hsm-realtime/candidates/historical-factorized/benchmark.py
```

The benchmark prints JSON to standard output. It synchronizes every sample,
retains every raw duration, separates lowering/compilation/first/warm calls,
reports p50/p95/p99/maximum/variance/failures, and reports whole-batch latency
and throughput separately for widths 1, 2, and 4. It times the resident
factorized component only; its saved results must not be relabeled as atomic-
adapter, replay, context, host/device, or complete selected-action timing. Do
not rerun it until the corrected adapter passes independent review and a
serialized benchmark window is granted.

## Cache and invalidation behavior

The factor kernel uses no cross-turn hash or cache. The private integration
consumes the chronology prototype's opaque retained projection state, whose
profile/generation/mirror/repair/prefix checks define its exact invalidation
contract, then rebuilds accepted history, shared context, families, and Source
masks for this call. The independent fixed-IR surface still rebuilds from its
supplied exact IR. No lossy provenance hash is introduced. Observer rotation,
clue evidence, play/discard/reveal, draw, Repair, generation reset, writer/
capacity change, or changed Source metadata remains subject to the retained
compiler's fail-closed invalidation and the adapter's coordinate certificates.

## Present verdict

`VIABLE` only as an exact historical factorization component. It removes the
catastrophic sequential per-root 905/180 normalized join from this modeled
kernel and has a fixed hard work envelope. It is not a complete HSM turn, does
not preserve Follow because Follow is outside this historical Mistaken seam,
and cannot satisfy the hard sub-second qualification gates by itself.
