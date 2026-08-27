# Independent review: direct chronological Knowledge prototype

Date: 2026-08-26

Reviewer: `/root/chronology_direct_review`, independent of the candidate author

## Verdict

**REVISE before promotion beyond `CONCEPTUAL`.** The core specialization lemma
passes static source review under the explicit canonical-input premises below:
for a literal-plan `CURRENT_ACTOR` frame, the prepared historical-actor domains
and the born-by-frame validity mask are the complete physical constraint; the
generic relationship and Cardinality stages cannot further narrow those
domains; and the candidate's adaptive physical solver returns the same exact
supported identity domains. The current-root projection and both padded static
schedules preserve the returned `ChronologicalKnowledgeCompilation` value.

That pass is narrower than the candidate's present reusable surface and
evidence. There is one concrete supported-topology capacity counterexample:
the exact matching fallback arbitrarily reports `frontier_within_bound=false`
above eight ambiguous cards, and the direct compiler aggregates that flag as a
required fit. A reachable two- or three-player historical actor row can have
ten ambiguous cards (the historical actor's five-card hand plus the outer
observer's five-card hand). The physical result is still exact, but a caller
using the candidate's fit gate rejects it. The currently integrated wrapper is
hard-coded to five players, so its checked diagnostics do not expose this.

The authored test compares four eager five-player compilation cases: two
schedules at boundaries zero and three. It does not exercise either JIT
wrapper, outer lane batching, Grounded Repairs, privacy-equivalent hidden
layouts, two- through four-player topology, later history, MCVP, or complete
selected-output parity. The retained diagnostic samples likewise measure only
three scalar five-player coordinates and never compare their Follow/Violation
values with the canonical engine.

The candidate should remain isolated research. A production change must put
the specialization inside the one canonical chronological compiler/semantic
operation required by ADR-0024; `selected_path_direct.py` must not become a
parallel engine or external interface.

No protected source or candidate file was edited. Per the coordinator's JAX
serialization guardrail, I ran no pytest process, benchmark, Python/JAX probe,
lowering, or compilation. The author reported `4 passed`; that result is not an
independent execution by this reviewer.

## Frozen snapshot

Repository `HEAD` during review:

```text
b8cc6b2d1081167dc1232bfc49f4b9442cd52981
```

The author froze the candidate before this final reread. SHA-256 hashes of all
reviewable candidate artifacts are:

```text
README.md
  c586f0003a0eb9587433245b686278fdb5e9b8f3aaded7209af146fd9e2c5c99
benchmark.py
  80bd8d25cf2a224a38f9ecb4722f93c021f293631fbaccc9966b8df855f718fb
chronology_direct.py
  11b43b436e4989d75aef519e36cd35bc8b258aa0a1bf8e3eb7e5ba774ae0555c
selected_path_direct.py
  0f4ea9e8db26a7a98ca410f207196e496031708024200d45a99fc5cdffeef247
test_chronology_direct.py
  1b76be37dea91657050aa3c2907081e4b6d710ba4cc14f604d91d401800541a4
results/lax-diagnostic.json
  6f4530615a5f63acd5cfa3c017b487238c65987cb3d362e51773a17e14bba23c
results/vmap-diagnostic.json
  9f4a17db3ed140f2cd8faa8481cc6702cc02eb95a2e4c790dcad7f5becf441ef
```

Three generated, git-ignored bytecode files were also present. They are not
reviewable source or durable evidence and should be removed from the candidate
working directory before packaging:

```text
__pycache__/chronology_direct.cpython-311.pyc
  97890c7f57ff7533f6b2367a735edbd91ba9d7a5df5b6b8f7f95ce1b80fe2c52
__pycache__/selected_path_direct.cpython-311.pyc
  1c03aadf6c2705d1655eba4a3cfffbadee042f1ad077f819be83d25e1edfdbbc
__pycache__/test_chronology_direct.cpython-311-pytest-9.0.3.pyc
  19a45a9489b2a385ab0ced1f770aa9e7811d60a31ad37df8bb3969c1c20d885f
```

The proof is also snapshot-bound to the protected and imported owners. The
decisive current hashes are:

```text
solver/plan_compilation.py  67db60c0f50fe6f4bb606bc05d69f9857e1a0bacda371e030a7a240938014568
history/interpretation.py   61d522787f32fe0e4325b7e515c63e0924485ea398f0dab1b033b64e2fc483d4
replay/projection.py        b44d3094dc08de30ffc96fae8dc7dffa7b91a8ff68c48e47f36878cdf379cf06
replay/preparation.py       d8631b64e4098dcd760a8737990cddb1f3a540a6daacb21b7e163e33d3ff7421
solver/propagation.py       3dd5e19ef327ba198cf6a6c6a49f30cfdc4f2cfa8c46b9c3ae55e0ab7995b5bb
solver/cardinality.py       ef7b5f797fef446a00f702b9adb07ddcf8108da8daca9b3e350d515d076c6571
solver/matching.py          b89ecf79facbb788d1e169df3f21be5862fc6a070f73310bc601a7658b3f8801
solver/knowledge.py         bd8430122a451edc5e7f7bd01b0f6514782d25d6a39ca8a530a986a0a704f4a0
integrated/frame_solver.py  567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5
frontier_dp.py              5a7c893845579c5a6f17c8762db3e20116c96845b3cb56c9275741514ea8d7f4
```

## Authorities and review boundary

I read root `AGENTS.md`, root `CONTEXT.md`, ADR-0024, the H-Group runtime
contract and architecture, the evidence-label contract, the current
frontier-cardinality proof and its independent review, and the canonical
`docs/reference/hsm-runtime-complexity-audit.md` execution, pseudocode,
capacity, retention, and JAX/batching sections. The issue-220/221 descriptions
of a worklist and subset matcher are stale for the current tree, as the AUDIT
itself records; this review uses current `cardinality.py` and `matching.py` as
authority.

The runtime contract makes the following scope non-negotiable:

- semantic inputs are canonical, privacy-safe `PreparedReplayBoundary` values;
- topology and plan capacities are trusted internal coordinates;
- exact supported domains and Follow/Violation semantics may not change;
- selected training and Selected Rollout Timing share the same canonical
  operation; and
- no semantic plan, Knowledge answer, or solver continuation survives a turn.

This review proves or falsifies the candidate at that private chronological
seam. It does not re-review every alternative dense-engine component imported
by `selected_path_direct.py`.

## Claim disposition

| Claim | Result | Disposition |
| --- | --- | --- |
| Prepared actor domains are the literal `CURRENT_ACTOR` input | **PASS, semantically canonicalized** | Valid-card masks are identical. Generic invalid rows retain the full identity mask while the candidate zeros them before matching, so the raw 50-row matrices are not byte-identical; invalid payload is structurally irrelevant. |
| No literal Cardinality effect is omitted | **PASS on domains** | All emitted rows target outer-perspective `ONTIC` frames. For `CURRENT_ACTOR`, the scan leaves domains unchanged. Calling the pass is not literally a no-op in work/pass counters, and it can report inconsistency for empty input; those values are not retained in chronological compilation. |
| No relationship effect is omitted | **PASS, current writer snapshot** | The literal plan fills only Frames, restrictions, identity Decisions, and Cardinalities. Connection, Prerequisite, Witness, Provenance, Formula, and other relationship counts remain zero until later convention compilation. |
| No Decision/Guard/Source effect is omitted | **PASS for returned compilation** | Literal restrictions have null Guard/Source references and no relation reads identity Decisions. Global Decision consistency affects a discarded `FrameSolution.satisfiable` bit, not exact support; the protected `solver_state` itself is retained unchanged in the candidate compilation. |
| Direct physical support equals generic support | **PASS under canonical low-25-bit input** | Width at most four uses the reviewed exact subset DP; larger width calls the protected exact matcher. Both return all and only identity edges participating in a complete standard-copy assignment. |
| Current-root reuse preserves output | **PASS** | Protected code solves current once and reuses it in its prefix loop. The candidate obtains the target output from the one target coordinate in its root map and has `B+1` valid root projections, with no duplicate target result. Cross-root `vmap` may still execute padded physical branches. |
| Padded `lax.map` output | **PASS semantics; REVISE description** | The scalar condition selects canonical empty padding, but `lax.map` still traverses all `H+1` static coordinates. It is not the protected runtime-valid-prefix loop. |
| Padded cross-root `vmap` output | **PASS semantics, expensive schedule** | Invalid rows select empty results and are masked from fit/max reductions. Under batching, `lax.cond` may lower to selection and execute physical work for padded roots; source cannot promise suppression or physical SIMD. |
| JIT/static-shape construction | **PASS, narrow** | Shape is static, root/output axes are fixed, and the compiled body contains no callbacks, hashes, host sampling, or runtime Python branch. Dynamic module loading and variant selection occur before lowering. |
| Outer batch and production composition | **NOT ESTABLISHED** | Root-axis `vmap` is not a test of lane-axis `vmap`. The candidate benchmark is scalar five-player CPU; production is two-player and nested under 1,024-lane `vmap`, scans, and `pmap`. |
| Repair/privacy behavior | **PASS by dataflow; differential absent** | The direct path reads only projection birth facts and prepared actor domains, never hidden scalar identity truth. Grounded Repairs are already conjoined by projection/preparation. No candidate semantic result is retained across calls. |
| Fixed-observer old-root append stability | **CONDITIONAL PASS** | In one generation, accepted-transition append alone leaves the prepared actor domains, birth-valid set, hand geometry, and exact support at old root `r` unchanged. A Grounded Repair declared available at or before `r` is a valid counterexample and requires suffix invalidation. |
| Five-player retained-suffix bound | **PASS only under stated premises** | Starting at boundary zero, evaluating and committing every selected call in one repair-free linear generation means an observer's first fill is at most five roots and each return adds exactly five. Skipped calls, repair invalidation, cache loss, or same-generation branching falsifies the unqualified bound. |
| Complete selected-action parity | **NOT ESTABLISHED** | The wrapper uses an alternative integrated dense path, hard-codes five players and `mcvp_enabled=False`, and has no candidate-local differential against canonical `evaluate_selected_action`. |
| Universal sub-second result | **FALSIFIED and correctly disclaimed** | Lax exceeds one second at boundary 51; vmap exceeds one second in every retained sample. |

## Exact specialization proof

Fix a canonical request, a represented Replay Boundary `r <= B`, and the
historical actor `a = current_player[r]`.

### 1. Generic restriction input equals prepared actor input

`compile_action_local_plan` starts with an empty 17-table plan, creates every
Frame coordinate, and emits one Identity Restriction for each Frame/card
opportunity whose card is born by the relevant boundary
(`solver/plan_compilation.py:76-101,162-236`). For a non-ONTIC frame, the latest
relevant boundary is exactly the Frame boundary
(`solver/plan_compilation.py:186-196`). The allowed domain is:

```text
projection.observer_identity_mask_by_boundary[r, a, card]
```

(`solver/plan_compilation.py:204-220`).

`prepare_actor(r)` calls `observer_identity_domains` on the already privacy-safe
projection with the same `(evidence_boundary=r, perspective_player=a)` and
stores that result as `actors.identity_domains[r]`
(`replay/preparation.py:243-260,289-302,315-348`). For an
`ObserverReplayProjection`, the helper is exactly an index of
`observer_identity_mask_by_boundary[r,a]`
(`replay/projection.py:132-157`). Thus every born valid card receives exactly
the same mask.

`prepare_knowledge_frame_domains` initializes unused cards to the full mask and
marks them invalid, then applies the Frame-local restrictions
(`solver/propagation.py:484-528`). The candidate instead passes the prepared
domains plus:

```text
card_valid = (birth >= 0) & (birth <= r)
```

and its adaptive solver canonicalizes invalid rows to zero
(`chronology_direct.py:66-80`; imported `frame_solver.py:62-69`). Therefore the
raw invalid-row payload differs, but the physical CSP pair `(card_valid,
domains-on-valid-cards)` is identical. The protected matcher never assigns an
invalid card and zeroes invalid output rows (`solver/matching.py:170-190,
256-282`).

### 2. The bypassed tables cannot narrow this literal frame

The empty plan gives every literal restriction null Guard and Source IDs
(`solver/plan_storage.py:84-103`), and `compile_action_local_plan` does not
replace those columns. It emits identity Decisions, but no literal restriction
references them (`solver/plan_compilation.py:237-260`). It emits Cardinalities
only for Frame IDs of kind `ONTIC`, owned by the request perspective
(`solver/plan_compilation.py:104-159`). A `CURRENT_ACTOR` Frame ID therefore
matches no Cardinality row. The loop still scans rows and reports work, but its
domain result is the identity (`solver/cardinality.py:20-116`).

All typed relationship tables are still the empty tables at this stage.
`prepare_knowledge_frame_domains` has no Connection, Prerequisite, Witness, or
package row to apply (`solver/propagation.py:236-481,549-551`). Guards, Sources,
Provenance, formulas, and relationship Decisions consequently cannot affect
these domains.

One qualification matters: `initialize_solver_state` can mark the global
Decision table inconsistent (`solver/state.py:69-87`), and the generic solver
conjoins that flag into `FrameSolution.satisfiable`
(`solver/knowledge.py:74-85`). Chronological compilation discards
`satisfiable` and retains only supported hand domains, while retaining the
original protected `solver_state` separately
(`history/interpretation.py:187-193,307-314`). The candidate therefore proves
equivalence of `ChronologicalKnowledgeCompilation`, not interchangeability as
a general `solve_knowledge_frame` replacement on malformed plans.

### 3. Exact physical support is preserved

The imported adaptive solver first canonicalizes invalid rows. With at most
four ambiguous valid cards it uses the reviewed residual-copy subset DP; with
more than four it calls protected `enforce_copy_feasibility`
(`integrated-dense-engine/frame_solver.py:62-99`). The subset recurrence is
exact under the candidate's checked low-25-bit input: singleton cards consume
their standard copies, the DP assigns every ambiguous card without exceeding
residual multiplicities, and forward/reverse reachability returns every
identity edge belonging to at least one complete assignment
(`frontier-subset-dp/frontier_dp.py:96-217,239-306`). The fallback is literally
the protected exact matcher.

An empty valid domain or an over-consumed copy makes both routes unsatisfiable
and zeros support. On a feasible input both routes return the same complete
identity-level support; labels of indistinguishable physical copies are not an
observable. Gathering the Stable Card IDs in the actor's hand and masking
invalid hand slots therefore matches protected projection
(`chronology_direct.py:74-89`; `history/interpretation.py:244-259`).

### 4. Current row and padding are output-safe

Protected chronological compilation solves the current Frame once, then maps
the represented prefix and reuses that result for the target/current row
(`history/interpretation.py:181-193,195-306`). The candidate maps each
represented root exactly once and takes the target current fields from the
mapped target row (`chronology_direct.py:94-128`). Both populate `B+1` valid
root projections and return the same current row; the candidate does not add a
second target solve. The scalar schedule selects `B+1` physical branches,
whereas cross-root `vmap` may execute physical branches for padded coordinates
as well.

For `lax.map`, every invalid root takes `_empty_projection`; for the cross-root
`vmap`, batched conditional selection yields the same empty output even if the
backend executes both branches. The final validity reductions explicitly mask
invalid roots, the maximum frontier count masks them to zero, and the target
index is valid under the trusted shape (`chronology_direct.py:53-63,91,
99-127`). Padding cannot change the returned compilation.

## Required findings and patch-ready fixes

### 1. Matching fallback is exact but spuriously capped at eight

**Severity: promotion blocker for a topology-generic direct compiler.**

The matching branch returns exact protected support for any canonical
50-card frame, but sets:

```text
frontier_within_bound = frontier_count <= 8
```

(`integrated-dense-engine/frame_solver.py:81-92`). The direct compiler ANDs
that flag across all represented roots (`chronology_direct.py:123-127`), and
the integrated caller makes it part of `fit`
(`selected_path_direct.py:99-108`).

Reachable counterexample: in a two-player archive after the first action, let
the outer observer at target boundary one be player 1 and inspect historical
root zero, whose actor was player 0. Player 0's five cards use player 0's
literal domains. Player 1's five cards are visible to player 0, but the privacy
projection deliberately limits them to outer player 1's own nonsingleton
domains. All ten initial cards can therefore be ambiguous. The same construction
exists for three players. This follows directly from the historical-domain
projection (`replay/projection.py:259-287`) and five-card two-/three-player
topology (`solver/capacities.py:110-115`). The reviewed frontier theorem is
explicitly five-player and proves `2*4=8`, not a universal bound.

The fallback still computes the correct exact support; only the fit certificate
is false. Fix one of:

1. return `frontier_within_bound=true` from the exact matching fallback and
   reserve a width certificate only for the subset-DP branch; or
2. split `exact_result_valid` from a clearly named five-player frontier theorem
   flag, and gate only consumers that actually require the latter; or
3. explicitly type/scope this prototype to five-player inputs and reject other
   shapes at the host boundary rather than returning a misleading semantic fit.

Option 1 is preferable because the matching fallback has no eight-card
capacity and the direct projection itself works for every supported topology.

### 2. `lax.map` is not a valid-prefix loop

**Severity: documentation/performance-model correction.**

`lax.map(solve_one, coordinates)` maps the complete static `H+1` root axis
(`chronology_direct.py:99-111`). The scalar `lax.cond` avoids selecting physical
results for invalid roots, but the map iteration count remains `H+1`. The
protected owner instead preallocates padding and executes `lax.fori_loop(0,
sum(valid), ...)` (`history/interpretation.py:118-136`).

Either implement that actual prefix loop or rename the schedule everywhere to
"full-capacity sequential map with branch-masked physical work." Update
`README.md:20-22` and the docstrings at `chronology_direct.py:131-134` and
`selected_path_direct.py:121-124`. Do not infer physical work elimination
without inspected lowering/backend evidence.

### 3. The literal-plan premise has no drift guard

**Severity: semantic maintenance blocker.**

The shortcut is correct because the current literal writer emits a very narrow
row family. `chronology_direct.py` still compiles the protected plan but never
checks that `CURRENT_ACTOR` restrictions remain one-per-born-card, null-Guard,
null-Source, and free of applicable Cardinality/relationship rows. A future
writer change could silently invalidate the bypass while ordinary fixtures
continue to pass.

Add a differential/invariant test that enumerates every literal
`CURRENT_ACTOR` Frame for each topology and asserts:

- exact born-card membership and exact prepared-domain equality;
- null restriction Guard/Source references;
- all Cardinality Frame IDs are outer-perspective `ONTIC`;
- zero literal relationship/Provenance/Formula counts; and
- no Decision referenced by a domain-narrowing row.

Treat this as a source-snapshot premise, not a public extension contract.

### 4. Differential coverage is too narrow

**Severity: evidence blocker.**

`test_chronology_direct.py:51-69` checks only eager compilation at boundaries
zero and three, with `selected_runtime_shape(5)`, for both schedules. It proves
tree equality on those four coordinates but does not call either `*_jit`
wrapper or `selected_path_direct.py`.

Before promotion, add these exact differentials, keeping the H-Group guardrail
to one explicitly relevant test file/process at a time:

1. direct and vmap, eager and JIT, versus protected chronological compilation
   for topologies two through five at boundary zero, a historical root with
   `a != o`, a post-draw/compaction root, and a late reachable boundary;
2. the two-/three-player ten-card frontier coordinate above, requiring exact
   compilation equality and a true exact-input certificate after repair;
3. Grounded Repairs available at boundary zero and after a historical root,
   positive and negative literal clue narrowing, exact-copy Hall failure, and
   an empty-domain/malformed-input rejection case;
4. two hidden-truth-swapped archives with identical Observer-Legal Evidence,
   requiring identical direct outputs;
5. `jax.jit(jax.vmap(...))` over heterogeneous lanes, comparing each lane with
   its scalar result for both root schedules, including inactive representative
   padding; and
6. full `FollowViolation` parity with canonical `evaluate_selected_action` on
   the fixed corpus and focused workflow scenarios, including MCVP both false
   and true if the wrapper claims the full retained operation.

The current direct wrapper hard-codes `mcvp_enabled=False`
(`selected_path_direct.py:47-55`). Either expose it as the same static option as
the canonical operation or explicitly scope all complete-path claims to the
default-off five-player diagnostic.

### 5. Benchmark provenance is incomplete

**Severity: prevents baseline-relative or qualifying performance claims.**

The harness correctly separates lowering/compilation, reuses one executable,
synchronizes every first/warm/sample output, and retains raw samples
(`benchmark.py:46-105`; imported `benchmark_selected_path.py:92-127`). Because
the compiled path is pure and has no callbacks, output readiness is an adequate
timer boundary for this diagnostic.

However, `_hashes` covers only three locally owned files
(`benchmark.py:33-43`). The executable also depends on the complete integrated
dense engine, frontier DP, protected HSM source, fixture/corpus loader, JAXMARL,
and lock/configuration. A `source_hashes_match_after=true` value therefore does
not freeze the semantics that were compiled. Add at least repository commit,
dirty-tree digest or explicit transitive source hashes, `uv.lock` hash, corpus
identity, and benchmark-helper hash. Keep both schedule runs in separate fresh
processes as already documented.

Also add same-coordinate protected baseline results and exact output parity
before stating speedup. XLA `memory_analysis` is useful buffer-assignment
evidence, but it is not sampled process-tree RSS or a proof of peak physical
memory under the runtime performance contract.

The README reproduction path currently says `results/lax.json`, while the
retained artifact is `results/lax-diagnostic.json` (`README.md:48-56`). Align
the commands and artifact names.

## Diagnostic result disposition

The result files are internally candid: both use
`MEASURED_DIAGNOSTIC_NOT_QUALIFYING`, retain all seven warmed samples per
coordinate, record the source hashes they do cover, and do not claim a
universal result.

For the lax schedule:

| Boundary | p50 (s) | max (s) | samples `>=1s` |
| ---: | ---: | ---: | ---: |
| 18 | 0.381 | 0.384 | 0/7 |
| 33 | 0.643 | 0.644 | 0/7 |
| 51 | 1.038 | 1.085 | 7/7 |

For the cross-root vmap schedule:

| Boundary | p50 (s) | max (s) | samples `>=1s` |
| ---: | ---: | ---: | ---: |
| 18 | 1.454 | 1.498 | 7/7 |
| 33 | 1.541 | 1.543 | 7/7 |
| 51 | 1.664 | 1.677 | 7/7 |

Both executables report about 221.5 MB of XLA temporary allocation and about
16.15 MB of generated code. Lowering is 3.66/3.86 seconds and compilation is
14.51/14.87 seconds for lax/vmap. These are exact retained observations for
the declared Apple ARM CPU/JAX 0.4.33 environment. They do not predict the
two-player 1,024-lane production composition, a profiler callback bracket,
accelerator throughput, or process RSS. The vmap result falsifies a sub-second
schedule at every checked coordinate; the lax result falsifies a universal
sub-second claim by boundary 51. `README.md:33-35` correctly lists that claim
as unestablished.

## Retention, append stability, repair, and privacy

### Current candidate

The candidate introduces no archive-dependent cache or cross-turn semantic
state. Each call rebuilds the Observer Replay Projection, prepared actor rows,
literal plan, chronological projections, Sources, fixed point, and current
classification. That matches the AUDIT retention ledger: `HGroupLaneState`
contains only the archive, and all prepared/Knowledge values are rebuilt
(`hsm-runtime-complexity-audit.md:3892-3946`). A newly admitted Grounded Repair
is therefore present in the next fresh preparation without a
candidate-specific invalidation mechanism.

Privacy is preserved in the current candidate. The direct solve reads
`boundary.replay.card_birth_boundary` and
`boundary.actors.identity_domains`; both are products of the canonical privacy
boundary. It never reads archive Physical Card Identity, draw order, or a
Physical Truth Overlay (`chronology_direct.py:66-80`). Padded vmap computation
also consumes only these already privacy-safe arrays, so speculative execution
cannot introduce hidden truth into the result.

### Bounded append-stability theorem for the next prototype

Fix one Archive Generation, outer observer seat `o`, and root Replay Boundary
`r`. Let archive `A'` be obtained from `A` only by appending accepted ordinary
transitions after `r`, with no repair admission, reset, rollback, or alternate
same-generation branch. Let the earlier and later selected requests both use
outer observer `o`, and have target=evidence boundaries `B` and `B'`, where
`r <= B < B'`. Then the following values at root `r` are exactly equal:

```text
prepared.actors.identity_domains[r]
(projection.card_birth_boundary >= 0)
    & (projection.card_birth_boundary <= r)
prepared.actors.hand_card_ids[r]
prepared.actors.hand_valid[r]
exact supported identity masks gathered for that hand
```

Proof from current owners:

1. Archive boundary-indexed fields preserve earlier rows under append by
   contract (`replay/state.py:197-220`). Both card and clue reducers copy the
   current physical/literal/memory values only into `post=index+1`; neither
   overwrites an earlier checkpoint. Draws assign an immutable birth boundary
   equal to `post`, so a card born after `r` remains excluded by `birth <= r`
   (`replay/archive.py:364-445,480-568,578-723`).
2. At row `r`, `build_observer_projection` constructs the historical actor
   domains solely from row-`r` owner geometry, outer-`o` remembered/literal
   domains, every historical seat's row-`r` literal domains, and row-`r`
   Grounded Facts. It does not substitute the later evidence-boundary outer
   domain into an old actor row. Increasing evidence merely exposes a longer
   checkpoint suffix (`replay/projection.py:228-325`).
3. `_prepare_projected_boundary.prepare_actor(r)` indexes that same row for the
   actor seat, hand, validity, and identity domains. Its row validity remains
   true because `r <= B < B'` (`replay/preparation.py:220-260,289-348`).
4. The direct physical solve is a pure function of those actor domains and the
   birth-valid set, and its hand gather is a pure function of the stable row-`r`
   hand IDs/validity (`chronology_direct.py:66-89`). Exact supported hand masks
   therefore remain equal.

This theorem is deliberately about the direct literal `CURRENT_ACTOR`
projection. It does not make the literal plan, solver state, installed Sources,
Mistaken-Action fixed point, Decision search, current classification, or a full
`ChronologicalKnowledgeCompilation` append-stable. Those must still be rebuilt
or independently proved.

### Grounded Repair is the exact counterexample

The unconditional theorem is false. A repair may be admitted after a cached
solve while declaring `available_from_boundary=q` anywhere from the card's
birth through the current transition count. Admission monotonically rewrites
the repaired card's dense grounded rows for every boundary `>= q`
(`replay/archive.py:726-822,824-880`). `build_observer_projection` conjoins those
rows into every observer's historical actor domains
(`replay/projection.py:247-287`). For example, repairing a root-zero actor-hand
card to its true singleton with `q=0` changes its formerly broad root-zero
domain and can change exact support. Ordinary transition immutability does not
protect against this separate API.

Consequently a repair at `q` must invalidate cached hand support for **all
observers and every root `r >= q`**, not merely the repaired card's owner or
current hand. The physical matcher includes every born card, so restricting a
card that later left a hand can change copy support for another hand. Roots
`r < q` need not be invalidated by this direct-frame theorem. A repair-driven
recompute can contain `B+1-q` roots and therefore can exceed five.

### Five-player suffix-fill bound

Consider a retained fixed-shape cache whose semantic payload is supported hand
masks indexed by `[outer_observer, root_boundary, hand_slot]`, plus a validity
prefix for each observer. Assume a fresh empty cache at generation boundary
zero and commit the current observer's missing prefix on every selected call
before every accepted transition.

For the current five-player topology, `H=72`, so this narrow cache has
`5*73*5=1,825` `uint32` masks (7,300 payload bytes) plus 365 Boolean validity
cells per lane. Across 1,024 lanes that is about 7.5 MiB before alignment,
buffer donation/copies, and device replication. Retaining the complete actor
domains instead would add `5*73*50` `uint32` cells, 73,000 bytes per lane, and
is neither required by this reuse scheme nor justified by the theorem's narrow
output seam (`solver/capacities.py:110-115,238-248`).

Both accepted action reducers set:

```text
current_player[b + 1] = (current_player[b] + 1) % 5
```

(`replay/archive.py:500-506,664-669`). Selected evaluation occurs before the
transition, with target=evidence=`transition_count` and outer observer equal to
that boundary's current player (`projections/selected.py:125-149`;
`wrapper.py:88-107`).

Let `b0(o)` be observer `o`'s first call. Relative to the generation's arbitrary
first player, `0 <= b0(o) <= 4`, so its first fill solves roots
`0..b0(o)`: at most five. Subsequent calls for `o` occur exactly at
`b0(o)+5k`; the preceding call filled through `b0(o)+5(k-1)`, so exactly the
five new roots in between are missing. A terminal reset replaces the archive
with a new Generation ID and boundary zero (`wrapper.py:108-145`); with correct
reset invalidation, its first fill again solves one to five roots. Thus the
maximum newly solved roots is **at most five** under these premises.

The bound is false if evaluation/cache commit starts mid-generation, any
selected call is skipped while the archive advances, a committed cache is
lost, a repair invalidates an old suffix, or an archive can fork/rollback under
the same Generation ID. Terminal-before-return produces no counterexample: the
old observer simply has no later call in that generation.

### Exact invalidation, serialization, and privacy premises

A next prototype may claim the theorem and five-root bound only if it records
and differentially tests all of these premises:

- Retain only direct actor hand support and its validity prefix. Continue to
  compile the literal plan and solver state fresh; this theorem does not license
  caching Source graphs, Decisions, full plans, or Follow/Violation.
- Scope the cache to the exact archive instance/Generation ID, topology, schema,
  and specialization version. Clear it on generation reset, topology/schema
  change, restore from an unpaired checkpoint, rollback, or alternate archive
  branch. Generation ID alone is insufficient for two divergent archives that
  reuse it.
- On successful repair admission at `q`, atomically clear every observer's
  validity suffix from `q`; do so in the same owner operation that changes the
  archive. The
  current `admit_grounded_repair` returns only an archive, so an independently
  mutable side cache would be unsound.
- Thread cache updates as lane-local immutable JAX state through the same
  `scan`/`vmap`/`pmap` carry as its archive. Current
  `evaluate_selected_action` returns only `FollowViolation`, so retention
  requires an intentional state/API change; an unthreaded local value is not a
  cache. Serialize/restore archive and cache atomically.
- Preserve monotonically committed observer prefixes and accepted-turn order.
  Inactive/padded lanes must neither adopt a representative lane's cache nor
  advance a cache without their own archive. Never share cache rows across
  lanes, even when coordinates happen to match.
- At lookup, expose only row `o` selected from the current privacy-safe outer
  observer. Retaining all observers' past legal answers in one lane must not let
  the current observer read, combine, or branch on another observer's row.
  Cache payloads must derive only from `ObserverReplayProjection`, never hidden
  scalar truth.
- Re-run the append theorem differentially over draws/hand compaction, clues,
  plays/discards, first-player offsets, late boundaries, repair boundaries, and
  terminal reset. Add a negative test showing that a repair at `q` invalidates
  and can change a cached root `>=q`, plus a skipped-call case exceeding five.

Accordingly, `README.md:33` should distinguish source-correct fresh repair
propagation in the current candidate from this conditional future retention
theorem. Adding the cache to production would also require an explicit update
to the retained-state contract and AUDIT ledger; the current architecture says
that semantic Knowledge does not survive a turn.

## Promotion checklist

Promotion to `VIABLE` should require all of the following:

1. repair the topology-generic frontier certificate or explicitly narrow the
   candidate type/scope to five players;
2. implement or accurately name the sequential full-capacity schedule;
3. add the literal-writer drift guard and the six differential classes above;
4. demonstrate exact end-to-end selected parity, not only compilation-tree
   equality and plausible output values;
5. retain raw synchronized performance samples with complete executable
   provenance and a same-coordinate canonical baseline;
6. keep the optimization inside the canonical engine when promoted; and
7. remove generated bytecode artifacts and align README reproduction paths.

Until those items pass, the correct funnel status is **`CONCEPTUAL`**. The
direct literal `CURRENT_ACTOR` specialization itself is retained as a strong,
source-proved candidate; the REVISE verdict concerns its current capacity
contract, evidence, and promotion surface rather than a falsification of the
core exactness lemma.
