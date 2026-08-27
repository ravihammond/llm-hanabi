# Historical positive-row pruning independent review

Date: 2026-08-26

Reviewer: `/root/causal_epoch_review`

Scope: the necessary-condition predicate in
`candidates/integrated-dense-engine/historical_dense.py`, its root-loop use,
protected-source equivalence, and the supplied before/after diagnostics

Candidate authorship: none

Overall verdict: **REVISE** before VIABLE integration

## 1. Result first

The narrow semantic lemma is **PASS**:

> If the stored Action License table contains no valid, positive `VIOLATION`
> row for the exact `(root_boundary, action_id)`, that root cannot have final
> Violation in any verified world and therefore cannot be a universally
> violating historical root.

This remains true with arbitrary negative rows, Source activation/retraction,
an empty physical relation, or an unsatisfiable frame. The candidate predicate
is deliberately conservative: it tests stored row existence, not whether a row
is active in the current Source cut or physical world.

The current integration is nevertheless **REVISE**. A protected historical
pass computes root-local compact-capacity fit for every evaluable root, including
a root with no positive Violation row. The candidate folds that fit only inside
the branch guarded by the new predicate. A skipped root can therefore hide
`raw_count > 181` or `physical_predicate_count > 4`. Because protected
`pass_within_capacity` gates *all* roots' proofs, this is capable of changing
published Mistaken Actions and disabled Sources, not merely a diagnostic bit.

The current `sum(roots.valid)` loop bound also assumes a canonical valid prefix
without validating that prefix. Canonical compiler output has this geometry,
but malformed input can cause the candidate to omit a valid later root that the
protected full-capacity loop evaluates.

Consequently the pruning theorem may be retained, but the implementation is
**not yet safe for VIABLE integration**. This review does not approve the dense
classifier, two-stage theorem, accepted-plan certificates, or the complete
selected-action candidate.

## 2. Frozen evidence snapshot

The candidate changed once while this review was in progress: it moved from
SHA-256 `4ca08cbb...` (383 lines, filesystem mtime 17:24) to the snapshot below
(552 lines, mtime 17:32) as broader certificates were added. The reviewed
predicate and its use did not change. The coordinator was notified, and this
verdict is against the later snapshot.

| Artifact | SHA-256 |
| --- | --- |
| `historical_dense.py` | `ef61b3cade496e6230ad95b9d6ad6973d78e70eab50cc1619c0ff06286cfc96b` |
| `test_historical_dense.py` | `65b33a09acd0824d2d5328786ee6c19f594f42761032d24f688bf0e9d4003512` |
| `accepted_history.py` | `7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06` |
| `selected_path.py` | `3832f22c7b89f662be575392744ad097c4b263358e3cbec8f8986b5c29eb14cf` |
| protected `history/fixed_point.py` | `907c68426f0262da4f03d45d942c863ece06fcc02d6b334d3db2b634f51b6945` |
| protected `solver/activation.py` | `2209a8eced212829b7180810ab82d2ad26ab957229a321a3c4f80ccc49ea2153` |
| protected `solver/hierarchy.py` | `28c69b469f48be2d59e0fdc15a58744137cf886641ed55f061b41424131744e9` |
| protected `solver/fold.py` | `fae04441a6584ba3a5bc59e92f69e8d91d41711235e336b692a7e837babef02e` |
| protected `solver/solve.py` | `2734083746c82c7ff19ed9ba3dc5aa6aa8a85f718831c4cbd8d002003162dc51` |
| protected `solver/action_licenses.py` | `f51fef9f546df1a63d0597c6a8f0d52f89c1497482851b937cfcaa052453445e` |
| protected `projections/selected.py` | `809f36118d05e4a21d5fe53c16fd67f8d7124840318e24daf3049c19e91d5a75` |
| `AUDIT` | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |

No protected file was edited. The only test execution was the permitted single
prototype-local file:

```text
uv run pytest \
  prototypes/hsm-realtime/candidates/integrated-dense-engine/test_historical_dense.py \
  -q
... [100%], exit 0
```

This is three tests on one trusted boundary-3 prefix and structural mutations.
It contains no direct test of `_root_can_be_universally_violating`, no skipped
root-fit failure, no malformed root prefix, and no maximum-history case. No
protected H-Group test was run.

## 3. Direct source trace

`SOURCE FACT` findings were checked directly, not inferred from another review:

1. Protected `_prepare_action_plan` first changes Source validity, then selects
   Action Licenses solely by `valid`, exact `root_boundary`, and exact
   `action_id`. It computes `raw_count`, direct-physical width fit, and compact
   fit (`solver/solve.py:452-497`). Source activation cannot move a license
   between root/action coordinates.
2. In every verified cell, `activate_selected_action_licenses` makes an
   `asserted` bit only from an active **positive** row of the selected kind and a
   `retracted` bit only from an active negative row. Per classifier the result is
   `asserted & ~retracted` (`solver/activation.py:421-507`).
3. Final world Violation is `any(rule_violation)`; Follow cannot create
   Violation (`solver/hierarchy.py:22-41`).
4. The selected fold initializes count and both final facts false. For the first
   verified world it stores that world's hierarchy Violation, then intersects
   universal final Violation across later worlds (`solver/fold.py:42-91`).
5. A historical solve defines satisfiability as `aggregate.count > 0` and
   returns that fold's universal final/rule masks (`solver/solve.py:567-708`).
6. The protected pass evaluates every root slot, exact-solves every valid root
   with an ONTIC frame, and conjoins every evaluated `root_fit` into one scalar
   `pass_within_capacity` (`history/fixed_point.py:242-333`).
7. `_proven_historical_roots` broadcasts that scalar fit across all roots and
   also requires root validity, satisfiability, and universal final Violation
   (`history/fixed_point.py:82-99`). Only these proven roots can seed Source
   retraction (`history/fixed_point.py:159-239`).
8. The initial no-pass test is already the global positive historical
   Violation-row existence test. When it is false, protected code evaluates no
   roots and leaves capacity true (`history/fixed_point.py:358-390,440-469`).
9. Canonical accepted roots are a prefix: `accepted_boundary=arange(H)` and
   `accepted_valid=accepted_boundary < target_boundary`
   (`history/interpretation.py:317-435`). Protected root evaluation nevertheless
   scans the complete fixed axis.
10. Production selected classification discards fixed-point capacity and uses
    the returned disabled Sources (`projections/selected.py:49-96`). This does
    not neutralize a capacity bug that changes the disabled-Source or Mistaken
    proof state itself.

These facts agree with `AUDIT` lines 432-444, 479-504, 555-566,
1154-1233, 1908-2049, 2238-2272, 2800-2830, 2994-3047,
3438-3475, 3594-3644, 3858-3889, and 4329-4357. In particular, `AUDIT`
states both the scalar pass-capacity gate and the five-player limits
`H=72`, `L_s=181`, and physical width four.

## 4. Proof of the necessary condition

Fix one root coordinate `(b,a)`, one disabled-Source cut `D`, and one verified
world `w`. Let `R(b,a)` be the stored rows satisfying exactly the selection in
`_prepare_action_plan`. For classifier `c`, protected activation computes:

```text
A_c(w,D) = OR over l in R(b,a):
             l.kind=VIOLATION AND l.classifier=c
             AND l.positive AND gates_l(w,D)

N_c(w,D) = OR over l in R(b,a):
             l.kind=VIOLATION AND l.classifier=c
             AND NOT l.positive AND gates_l(w,D)

rule_violation_c(w,D) = A_c(w,D) AND NOT N_c(w,D)
final_violation(w,D) = OR_c rule_violation_c(w,D)
```

Suppose `_root_can_be_universally_violating(plan,b,a)` is false. There is no
valid positive Violation row in `R(b,a)`. Therefore `A_c(w,D)=false` for every
classifier, world, and Source cut. Negative rows can only affect `N_c`; they
cannot make `A_c` true. Hence every rule Violation and final Violation is false.

If at least one world is verified, the universal intersection contains a false
value and is false. If no world is verified, the protected fold remains at its
false initializer, `satisfiable=false`, and the proof gate is also false. Thus:

```text
not has_stored_positive_violation(b,a)
    implies not proven_historical_root(b,a,D)
```

for every `D`. Sources may remove rows, change feasibility, or change the set of
verified worlds; none of those operations can create a stored positive row or
change its root/action key. Another root's proof may change `D` on a later pass,
but the implication is invariant because the plan is immutable.

This establishes that all-false semantic arrays are sufficient for this root's
proof/publication contribution, subject to preserving the scalar pass fit and
the candidate's declared input-validation behavior separately.

## 5. Claim-by-claim verdicts

| Claim | Verdict | Reason |
| --- | --- | --- |
| Absence of matching valid positive Violation row makes final Violation impossible | **PASS** | Direct consequence of protected assertion/retraction and hierarchy algebra. |
| Predicate should check current Source/Guard/physical activity | **REJECT strengthening** | Not needed and potentially unsafe across worlds/cuts. The current coarser stored-row test is conservative. |
| Negative rows can create or invert a Violation | **PASS: impossible** | They only retract the matching classifier/kind after positive assertion. |
| Follow hierarchy can become Violation | **PASS: impossible** | Violation suppresses Follow; precedence never converts Follow to Violation. |
| Source retraction can invalidate the absence proof | **PASS: no** | It gates stored rows/feasibility but does not create or re-key licenses. |
| Empty or unsatisfiable worlds are vacuously universal | **PASS: no** | Empty fold is false and `_proven_historical_roots` requires satisfiable. |
| Exact boundary/action geometry | **PASS** | The predicate matches protected license compaction's two coordinate equalities. |
| Global no-positive branch | **PASS** | Candidate retains the protected zero-pass control and capacity-true behavior. |
| Skipped root may omit its protected root-local capacity result | **FAIL** | Current skip bypasses `_prepare_action_plan` and leaves the scalar aggregate true. |
| Capacity-truncated intended row absent from stored table | **REVISE scope** | Lemma is exact only over stored rows; `accepted_complete_fit`/fallback must reject or reproduce upstream truncation. |
| Canonical root prefix | **PASS for compiler output** | Protected compiler constructs it directly. |
| Malformed/non-prefix root validity | **FAIL for standalone candidate API** | Candidate loops only to `sum(valid)` and its plan-prefix certificate does not validate `historical_roots.valid`. |
| Worst-case historical explosion removed | **FAIL** | Every root with a positive row still takes the dense solve; the added existence test itself scans the full license table per visited root. |

## 6. Decisive capacity counterexample

The following fixed-shape represented state passes the *shape* of the new
positive-row test and demonstrates why semantic row absence is not enough for
the current pass integration:

1. Two historical roots `r0=(b0,a0)` and `r1=(b1,a1)` are valid, prior to the
   target, and have satisfiable ONTIC frames.
2. The global Action License table has a canonical valid prefix and ample global
   capacity.
3. `r0` owns 182 source-free, guard-free, formula-free positive **Follow** rows
   and no positive Violation row. All direct predicate counts fit four.
4. `r1` owns one unconditional positive Violation row that is true in every
   verified world.
5. Other structural certificate premises are canonical; no Source is required.

Protected behavior:

```text
root_fit(r0) = (182 <= 181) = false
root_fit(r1) = true
pass_within_capacity = false
proven_roots = false for every root       # scalar fit gate
disabled_sources = empty
published Mistaken Actions = empty
```

Candidate behavior:

```text
can_violate(r0) = false   # skips preparation and loses root_fit=false
can_violate(r1) = true    # evaluates and proves r1
pass.within_capacity = true
published Mistaken Actions contains r1
```

This counterexample needs no negative-row trick, Source edge, or vacuous world.
A variant uses one skipped row with `physical_predicate_count=5` on the
five-player width-four path. A still stronger variant attaches a canonical
nonliteral Source to `r1`'s transition, in which case the lost scalar fit can
also make the candidate disable a Source that protected code leaves enabled.

The root-local limit is a distinct capacity channel from accepted writer fit.
No reviewed implication currently shows that `accepted_complete_fit` rules out
every root-local compaction failure. If such an implication is intended, it
must be stated, proved from all writers and maximum history, and tested; it may
not be assumed from the global Action License prefix.

## 7. Malformed-prefix counterexample

Let `roots.valid=[false,true,false,...]`, with exactly one valid later root that
has its frame, a satisfiable world, and an unconditional positive Violation.
The protected loop reaches that root. The candidate upper bound is
`sum(roots.valid)=1`, so it visits only slot zero and omits the valid root.

Canonical accepted compilation cannot emit this layout, but
`accepted_plan_source_guard_certificate` validates plan-table prefixes only;
it does not reject this malformed `HistoricalActionRoots` value. Either scan the
same full root capacity as protected code or add a root-prefix/coordinate
certificate and require an exact fallback when it is false.

## 8. Patch-ready correction

Separate three predicates in `evaluate_root`:

```text
root_evaluable = roots.valid[root_id]
                 AND boundary < target
                 AND action_id >= 0
                 AND frame_exists

root_has_positive_violation = HAS_STORED_POSITIVE_VIOLATION(boundary, action)

root_fit = exact protected selected-row count/width capacity predicate
```

On every **executed Mistaken pass**, for every `root_evaluable`, conjoin
`root_fit` into the pass scalar whether or not the root has a positive row. Only
the dense semantic solve may be skipped. The most direct correctness patch is
to call `_prepare_action_plan` in both evaluable branches, retain `root_fit`, and
omit only `classify_dense_action_with_context` in the negative branch. A later
optimization may replace compaction with the exactly proved equivalent scans:

```text
selected = licenses.valid
           AND licenses.root_boundary == boundary
           AND licenses.action_id == action

root_fit = SUM(selected) <= L_s
           AND ALL(NOT selected OR physical_predicate_count <= hand_size)
```

`compact.count <= compact.valid.size` is currently tautological because
`compact_action_licenses` stores `min(selected_count, capacity)`, but retaining
or differentially testing that third protected term is safer against future
changes.

Do **not** perform these root-fit checks in the global no-positive/zero-pass
branch: protected code deliberately discovers no latent root fit there.

Also either:

- change the loop upper bound to the protected full `root_count`; or
- validate `roots.valid` as a canonical prefix (and preferably valid boundary
  coordinates) before using `sum(valid)`, propagating failure to a hard-bounded
  exact fallback.

Required prototype-local regressions before re-review:

1. negative-only, positive-Follow-only, wrong-boundary, wrong-action, and exact
   matching positive-Violation rows;
2. the two-root `182 + 1` counterexample above, compared with the protected
   fixed point for resolution, pass count, fit, and rule masks;
3. physical width five on a skipped five-player root;
4. global no-positive rows plus an over-capacity root, proving zero-pass capacity
   remains true;
5. satisfiable and unsatisfiable frames with no positive row;
6. positive/negative same-classifier rows and Source cuts;
7. non-prefix root validity; and
8. accepted-compilation truncation with `accepted_complete_fit=false` and an
   exercised exact fallback or explicit unsupported-result contract.

## 9. Diagnostic timing audit

Raw hashes:

| File | SHA-256 | Role inferred from filename/mtime |
| --- | --- | --- |
| `results/selected-path-diagnostic.json` | `47787bb7c01f9b7891240f9c3fdd6d9e216598410e107fa59b453379f8cf0d0c` | earlier boundaries 0/3/6 |
| `results/selected-path-late-diagnostic.json` | `09e1eaf8e103062133ab5bf2516a592a971db45389922a9aa94e0e00c8856b02` | earlier boundaries 9/12/15 |
| `results/selected-path-pruned-diagnostic.json` | `36958977dbe4cd826c2f0ebb31e68cb618bba0a44afec02f070fadc5aa9b9503` | post-pruning six-boundary run |

I recomputed every percentile and population variance from `samples_seconds`
with the benchmark's linear-interpolation formula. Stored values agree. The
following compares the earlier run for each boundary with the pruned run:

| Boundary | Earlier n | Earlier p50 / max (s) | Pruned n | Pruned p50 / max (s) | Max change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5 | 0.083108 / 0.083910 | 5 | 0.084706 / 0.088986 | 6.05% slower |
| 3 | 5 | 0.347510 / 0.357455 | 5 | 0.200457 / 0.202806 | 43.26% lower |
| 6 | 5 | 0.609195 / 0.636450 | 5 | 0.386583 / 0.388980 | 38.88% lower |
| 9 | 3 | 0.197793 / 0.205473 | 5 | 0.195187 / 0.197027 | 4.11% lower |
| 12 | 3 | 2.077978 / 2.139089 | 5 | 0.386282 / 0.390512 | 81.74% lower |
| 15 | 3 | 2.582128 / 2.585403 | 5 | 0.582565 / 0.589026 | 77.22% lower |

Across the heterogeneous pooled samples, the earlier files contain 24 values,
six at or above one second, with recomputed p99/max 2.584650/2.585403 seconds.
The pruned file contains 30 values, none at or above one second, with recomputed
p99/max 0.587586/0.589026 seconds. Pooling different states and unequal
repetition counts is descriptive only, not a per-state statistical estimate.

The recorded Follow/Violation/valid-input triples are identical before and
after at all six coordinates. This is a candidate-before/candidate-after check,
not a protected differential oracle.

Recorded executable analysis changed from 225,604,952 to 225,624,840 temporary
bytes (+19,888, +0.0088%) and from 15,927,136 to 15,930,344 generated-code bytes
(+3,208, +0.0201%). These are XLA-reported executable fields, not peak resident
memory. Lowering/compilation are excluded from the warmed target and were about
3.71/13.13 seconds in the pruned file.

### Timing-evidence limitations

The diagnostics do **not** support a benchmark promotion:

- none records a source hash, commit, command line, capture timestamp, or count
  of roots pruned/evaluated;
- the pruned JSON filesystem mtime (17:25) precedes the reviewed candidate
  snapshot mtime (17:32), so it cannot measure the current certificate-expanded
  source;
- the late earlier run used one warmup and three repetitions, while the pruned
  run used two warmups and five repetitions;
- there is one seed, six boundaries, width one, no adversarial capacity/root
  cases, no complete game, and no simultaneous-game result; and
- the raw comparison does not isolate this predicate from other source changes.

`MEASURED` therefore applies only to the saved earlier revision and declared six
coordinates. The 0.589026-second saved maximum is encouraging diagnostic
evidence, not evidence that the frozen candidate, every supported turn, or any
batch width is sub-second.

## 10. Complexity and promotion verdict

Let `K_t` be the number of evaluable roots in pass `t` that own at least one
stored positive Violation row. The pruning changes dense historical query count
from all evaluable roots to `sum_t K_t`, but the current predicate is evaluated
inside the root loop and scans the full original Action License capacity `L`.
It therefore retains `O(p*H*L)` existence-test work unless XLA proves and applies
sharing not established by source or HLO evidence.

In the worst case every historical root owns a positive Violation row, so
`K_t=B` in every pass. No dense solve is removed, the new scan is overhead, and
the historical worst-case is unchanged. This pruning is a potentially valuable
instance-sensitive necessary condition; it is not a bound against late-turn
explosion and cannot establish the hard latency gate.

Final funnel decision:

- semantic necessary-condition lemma: **PASS**;
- current implementation: **REVISE** for pass-capacity preservation and
  malformed root-prefix handling;
- safe as a component after the stated repair and adversarial differential
  tests: **potentially VIABLE**;
- current integrated candidate: **not promoted**;
- end-to-end `FINALIST`/`QUALIFYING`: **explicitly denied**.
