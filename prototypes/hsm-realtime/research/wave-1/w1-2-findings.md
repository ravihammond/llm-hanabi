# W1-2 findings: B1, B6, and C6

Access date: 2026-08-26. Families: F04 incremental/multi-query SAT and exact
finite-domain CSP; F05 watched literals/arc consistency/event-driven exact
propagation; F06 offline specialization with a bounded universal exact fallback.

## Result first

No W1-2 candidate is `VIABLE`: this wave produced no runnable prototype or
latency measurement. Generic incremental SAT is `SCREENED OUT` as a complete
answer because its worst case remains exponential. Propagation alone is also
incomplete. Runtime specialization and a current-solver fallback are screened
out.

The retained `CONCEPTUAL` architecture is:

```text
K1: use the reviewed current-fragment clue-branch collapse, then compile the
    reviewed physical-only all-false relation after quotienting dormant
    non-BRANCH Decisions;
K2: maintain exact local factors with watched/event-driven invalidation, while
    complete physical-relation evaluation remains the terminal exact authority;
K3: pre-lower proved schedule/layout variants and route every supported case to
    the hard-bounded `25^4` current-emitted route, pending implementation.
```

The current-emitted branch theorem and Decision quotient are independently
reviewed in
[`decision-source-collapse-review.md`](../../evidence/reviews/decision-source-collapse-review.md),
with the integrated quotient stated in
[`all-false-decision-quotient-lemma.md`](../../evidence/current/all-false-decision-quotient-lemma.md).
The exact factor compiler remains unproved and unimplemented. This is not a
sub-second claim. Detailed source reconstruction is in
[`w1-2-deep.md`](w1-2-deep.md); the ledger is
[`w1-2-ledger.jsonl`](w1-2-ledger.jsonl).

## 1. Formulations investigated

### B1: three shared counterexample queries

Compile an exact relation `Phi`, then answer `exists Phi`, `exists(Phi AND NOT
FinalFollow)`, and `exists(Phi AND FinalViolation)`. Historical universal
Violation is `sat AND NOT exists(Phi AND NOT V_j)`. The hard part is compiling
the exact relation without retaining the current Decision/Semantic
Cell/witness nesting.

Independent source/proof review narrows B1: Boolean clue branches only activate
current-emitted feasibility constraints, and every selected/historical Action
License has `decision_id=guard_id=-1`, including Save-response. Therefore one
all-false exact base relation over complete physical assignment `x` supplies
all current-fragment counterexample folds; `M_sv_guarded=0`. Non-BRANCH
Decisions disappear because all their consumers are dormant at this point, not
because Identity Decisions are fused with physical variables. This does not
prove residual tractability, full intended semantic coverage, or latency.

### B6: watched supports and exact event queues

Replace repeated full scans with static incidence, exact support residues, a
deterministic work queue, and explicit widening/retraction handling. Local
propagation may construct or update B1 factors, but cannot publish selected
output without a complete physical model test.

### C6: offline exact multiversioning

Pre-lower scheduling/layout variants selected by a collision-free discriminator.
The universal route must already be exact and bounded. Under the reviewed
current-emitted quotient and four-card frontier, a padded dense `25^4`
evaluator is the candidate universal physical route; specialization only
improves its margin. It remains unimplemented and unmeasured.

## 2. Analogous algorithmic problems

| HSM formulation | Closest researched problems | Transferable core | Fatal assumption if imported literally |
| --- | --- | --- | --- |
| B1 | incremental SAT under assumptions; ultimately incremental preprocessing; lazy clause generation; knowledge compilation; BDD/ZDD restriction; SAT counterexample generation | share immutable base state, use exact query assumptions, retain only dependency-valid nogoods, compile universal claims as absence of countermodels | generic SAT/DAG compilation can be exponential; a propositional model is not automatically an HSM world |
| B6 | two-watched literals; Minion dynamic triggers; AC-3/6/7/2001; STR2/3; Compact-Table; dynamic arc consistency after retraction | wake only invalidated supports, retain residues, use reversible sparse bitsets, reset on widening | arc/GAC consistency is local; monotone deletion proofs do not cover Source re-enable or Repair |
| C6 | Futamura projections; offline partial evaluation; Tempo/DyC; polymorphic inline caches; Truffle specialization; FFTW/SPIRAL code generation; CPU function multiversioning; typed multi-stage semantics | precompute residual kernels, exact class dispatch, default route, route-equivalence proof | runtime compilation is forbidden; typical-case coverage cannot bound fallback; code/class growth can explode |

Schaefer's dichotomy, Horn forward chaining, Sperner antichains, and knowledge
compilation attack the inference from positive guards to tractability. They
show that the reviewed source-specific quantifier collapse does not make the
residual joint relation Horn or otherwise polynomial.

## 3. Opened primary sources, ledger, and inspection evidence

### Corpus accounting

| Metric | B1 | B6 | C6 | Total |
| --- | ---: | ---: | ---: | ---: |
| directly mapped opened artifacts | 24 | 25 | 16 | 56 unique artifacts |
| exclusive primary-owner artifacts | 15 | 16 | 16 | 47 exclusive; 9 cross-owned |
| deep analyses | 6 | 7 | 3 | 12 sections |

All 56 locators and all 56 canonical locators are unique. Every ledger row has
`opened:true`, a substantive anchor, inspected content, authority/licence note,
assumptions, incompatible assumptions, and a disposition. No abstract-only or
metadata-only page is counted. The 9 cross-owned artifacts appear once, not
once per formulation. Dispositions are 12 `deep`, 38 `supporting`, and 6
`screened-out`.

### Inspection-evidence table

| ID | Owner | Direct artifact and exact inspected anchor | Claim supported or rejected |
| --- | --- | --- | --- |
| [001](https://ai.dmi.unibas.ch/research/reading_group/een-sorensson-sat2003.pdf) | B1 | §2 interface/assumptions pp.1-2; §3 architecture p.3; §4.5 pp.15-16; Fig.16 p.19 | assumption solving and reusable CDCL state; no hard bound |
| [002](https://github.com/niklasso/minisat/blob/37dc6c67e2af26379d88ce349eb9c4c6160e8543/minisat/core/Solver.h) | B1 | pinned `Solver.h` 54-235 and licence | concrete watches/trail/assumption API; dynamic C++ layout incompatible |
| [003](https://www.princeton.edu/~chaff/publication/DAC2001v56.pdf) | B1 | Chaff §§2-4, pp.531-535 | event-driven BCP/learning engineering, only empirical performance |
| [004](https://fmv.jku.at/papers/Biere-JSAT08.pdf) | B1 | PicoSAT §§2-4, pp.75-82 | compact literals/watches/trail and memory layout |
| [005](https://fmv.jku.at/picosat/) | B1 | official Releases/API/License headings | reentrant incremental API and MIT-style terms |
| [006](https://ofers.dds.technion.ac.il/publications/sat14.pdf) | B1 | §3 Invariants 1-3, Algorithms 3-6, especially 5-6, pp.7-10 | resolution-DAG recovery, restored subsumptions, and incremental T2P; deep D1 |
| [007](https://www.cril.univ-artois.fr/articles/xmain.pdf) | B1 | §§2-4, pp.1-6 | selector assumptions and learned-clause deletion tradeoffs |
| [008](https://fmv.jku.at/papers/FazekasBiereScholl-SAT19.pdf) | B1 | §§3-4, Fig.5, Props.2-4, Example 1 | incremental simplification needs reconstruction; deep D2 |
| [009](https://fmv.jku.at/incrinpr/) | B1 | official Source Code/Experiments sections | artifact layout and reproduction evidence |
| [010](https://github.com/biotomas/ipasir/blob/461a8f4611c41980037723d0e26856fb224ab188/ipasir.h) | B1 | pinned `ipasir.h` 31-206 and licence | exact add/assume/solve/failed contracts; host API only |
| [011](https://fmv.jku.at/papers/Biere-SAT-Race-2019-solvers.pdf) | B1 | CaDiCaL §§2-5, pp.1-7 | inprocessing/incremental engineering and MIT terms |
| [012](https://github.com/fkutzner/JamSAT/tree/226a8b3ba79a5450e96bd4b98015e1f6a187d290) | B1 | pinned README Features/Limitations and licence | modular incremental solver; missing fixed capacity/proof route |
| [013](https://people.eng.unimelb.edu.au/pstuckey/papers/cp07a.pdf) | B1+B6 | §§2-5, pp.544-558 | propagator explanations connect CSP pruning to clauses |
| [014](https://link.springer.com/article/10.1007/s10601-026-09390-9) | B1+B6 | §§2-4 explanations/architecture; §6 and Table 1 comparative example | LCG reuse and large family-specific reported gains, not a formal exponential-separation theorem; deep D3; CC BY 4.0 |
| [015](https://github.com/msoos/cryptominisat/tree/3970aaf24fad0e9bb0baa3dccdf7f75ce85b7dc2) | B1 | pinned README and licence | XOR/adaptive CDCL implementation; mixed licence and host dynamics |
| [016](https://www.msoos.org/wordpress/wp-content/uploads/2010/08/cryptominisat-2.5.1.pdf) | B1 | §§2-5, pp.1-8 | XOR watches and benchmark observations; no worst-case gate |
| [017](https://sites.cs.st-andrews.ac.uk/people/ipg1/papers/CP06WatchedLiteralsPublishedVersion.pdf) | B6 | §§2-5, Fig.1 and Boolean-sum/Element/Table propagators, pp.182-197 | dynamic triggers and backtrack-stable supports |
| [018](https://research-repository.st-andrews.ac.uk/bitstream/10023/4132/1/Gent13a.pdf) | B6 | Procedure 3, Thms.10/12/13, Prop.14 | circular-watch correctness and `2N-2` bound; deep D4 |
| [019](https://www.cs.ubc.ca/~mack/Publications/AI77.pdf) | B6 | §§3-5, AC-1/AC-3/PC | local-consistency queues and explicit completeness limits |
| [020](https://www.lirmm.fr/~bessiere/Site/stock/aij94.pdf) | B6 | §3 algorithm/proof, §4 complexity | AC-6 support lists and `O(ed^2)`/`O(ed)` envelope |
| [021](https://www.lirmm.fr/~bessiere/Site/stock/ijcai95.pdf) | B6 | §§2-4 AC-Inference/AC-7 | inferred/bidirectional support reductions |
| [022](https://www.lirmm.fr/~bessiere/Site/stock/aij05-ac2001.pdf) | B6 | §3 Fig.3, Thms.2-3 | AC2001 residue equivalence and bounds; deep D5 |
| [023](https://cse.unl.edu/~choueiry/Documents/STR2-Lecoutre-Long.pdf) | B6 | STR2 algorithm, §§4-6 | changed-variable filtering and reversible shrinking table |
| [024](https://cse.unl.edu/~choueiry/Documents/Lecoutre-2012-STR3.pdf) | B6 | §§2-4, Algorithms 1-2 | tuple partitions, dependents, path-optimal GAC claim |
| [025](https://arxiv.org/html/1604.06641) | B6 | §§5-6, Algorithms 1-2 | reversible sparse bitset table invariant; deep D6 |
| [026](https://www.ijcai.org/Proceedings/16/Papers/117.pdf) | B6 | §§3.1-3.2, Algorithm 1, Theorem 1 | STRbit masks/restoration and path bound |
| [027](https://ojs.aaai.org/index.php/AAAI/article/download/11127/10986) | B6 | §§2-5, CTneg/CTshort | negative and short table support semantics |
| [028](https://hverhaeghe.bitbucket.io/pdf/2017/CP17-verhaeghe.pdf) | B6 | §§2-4, Algorithm 1 | smart tuples and compressed validity masks |
| [029](https://arxiv.org/pdf/1402.0559) | B6 | §§3-6, ShortGAC/HaggisGAC | short/long supports, triggers, backtracking failure cases |
| [030](https://ktiml.mff.cuni.cz/~bartak/downloads/CP2004_DynAC.pdf) | B6 | §§2-4, AC-DC-2 | exact recovery after constraint retraction via justifications |
| [031](https://ktiml.mff.cuni.cz/~bartak/downloads/FLAIRS2005.pdf) | B6 | Improved Algorithm, Figs.1-3, Table 1 | timestamped restored-value filtering and stated envelope |
| [032](https://www-users.york.ac.uk/~pwn503/AAAI07.pdf) | B6 | §§3-5, next-difference/trie algorithms | extensional support data layouts and lookup |
| [033](https://www.jstage.jst.go.jp/article/jssst/21/5/21_5_343/_pdf/-char/en) | C6 | 2004 republication §§2-4, equations (1)-(2), journal pp.343-351 | Futamura equivalence and compiler generation |
| [034](https://www.researchgate.net/profile/Peter-Sestoft/publication/213882771_Partial_Evaluation_and_Automatic_Program_Generation/links/5704f27108ae13eb88b92a5f/Partial-Evaluation-and-Automatic-Program-Generation.pdf) | C6 | author-uploaded full book, Chapters 4-8, pp.57-203 | offline BTA, memoization, termination/polyvariance; deep D7 |
| [035](https://imagine.enpc.fr/~marletr/LaBRI/papers/SOPE98-Consel-et-al-2.pdf) | C6 | Tempo §§1-4, pp.1-5 | static/runtime-invariant split in systems specialization |
| [036](https://projectsweb.cs.washington.edu/research/projects/unisw/DynComp/www/Papers/tr-97-03-03.pdf) | C6 | §5.3 pp.7-8; §7.5 p.16; §8.3 p.18; §9 p.19 | caches/polyvariance, data weaknesses, and distinct exponential linearization/analysis limits; deep D8 |
| [037](https://www.cs.cmu.edu/afs/cs/academic/class/15745-s06/web/handouts/grant-pldi99.pdf) | C6 | §§3-6, Tables 2-6 | staged-runtime empirical gains and policy dependence |
| [038](https://brenocon.com/self%20-%20polymorphic%20inline%20caching%20-%20ecoop91.pdf) | C6 | §§3-8, pp.5-18 | PIC chains, miss path, feedback; typical-case only |
| [039](https://bibliography.selflanguage.org/_static/implementation.pdf) | C6 | SELF §§3-6, pp.49-70 | customization/splitting, fallback and code-size cost |
| [040](https://peps.python.org/pep-0659/) | C6 | Quickening/Adaptive/Specialization/Costs | exact family/fallback vocabulary; CC0 |
| [041](https://github.com/python/cpython/blob/bcee1c322115c581da27600f2ae55e5439c027eb/Python/bytecodes.c) | C6 | pinned lines 54-60, 326-337, 418-582, 626-694 | concrete guards/cache widths/deoptimization; PSF-2.0 |
| [042](https://chrisseaton.com/truffleruby/pldi17-truffle/pldi17-truffle.pdf) | C6 | §§1-5, pp.662-669 | partial evaluation and code-explosion/deoptimization dilemma |
| [043](https://fftw.org/pub/fftw/pldi99.pdf) | C6 | §§1-5, pp.1-10 | offline codelets/plans as safe schedule specialization analogy |
| [044](https://spiral.ece.cmu.edu/pub-spiral/pubfile/paper_1.pdf) | C6 | §§II-III, Eq.(1), Fig.1 | code generation/search and exponential implementation space |
| [045](https://gcc.gnu.org/onlinedocs/gcc/Function-Multiversioning.html) | C6 | GCC manual §8.8 | precompiled resolver/default version; GFDL |
| [046](https://arm-software.github.io/acle/main/acle.html#function-multi-versioning-fmv) | C6 | pinned FMV/Selection 2158-2179, 2408-2415 | required default and deterministic precedence; CC BY-SA 4.0 |
| [047](https://arxiv.org/html/2309.08207) | C6 | §§2-3.1, Figs.2-3, translation props. | staged typing/translation, weaker than HSM equivalence |
| [048](https://arxiv.org/html/2606.30854v2) | C6 | v2 §5.2 Thm.5.5; §5.3 Lemma 5.7/Thms.5.8,5.10; §§6.1-6.3 | base-calculus equivalence, mutable-store failure, and restricted-reference repair; deep D9; CC BY 4.0 |
| [049](http://www.khoury.northeastern.edu/home/lieber/courses/csg260/f06/materials/papers/max-sat/p216-schaefer.pdf) | B1+B6 | Intro, Thm.2.1, pp.217-218 examples | positivity is not tractability; deep D10 |
| [050](https://www.seas.upenn.edu/~cis5110/Dowling-Gallier-Horn-sat.pdf) | B1+B6 | Thm.1, Algorithm 2, §4.2, pp.268-283 | linear Horn queue only after full Horn proof; deep D11 |
| [051](https://arxiv.org/pdf/1106.1819) | B1+B6 | §§3-5, Defs.4.1-4.6/5.4-5.5, Tables 5/7 | conditioning/counterquery support versus succinctness; deep D12 |
| [052](https://www.cs.cmu.edu/~bryant/pubdir/ieeetc86.pdf) | B1+B6 | §§1-4, Thm.1, Fig.6, appendix | canonical restriction/Apply and unavoidable OBDD blowups |
| [053](https://cdn.aaai.org/AAAI/2002/AAAI02-094.pdf) | B1+B6 | Fig.2, compiler/caching/dtree sections | d-DNNF sharing and unbounded compilation/output size |
| [054](https://faculty.sist.shanghaitech.edu.cn/faculty/songfu/cav/TACAS99.pdf) | B1 | §§2-4, Lemmas 7-8, Thm.9, Def.10 | universal property as absence of SAT counterexample |
| [055](https://sites.math.rutgers.edu/~zeilberg/akherim/lubell1966.pdf) | B1+B6 | single-page theorem/double count | downward-family boundary can have middle-binomial size |
| [056](https://eprints.lib.hokudai.ac.jp/dspace/bitstream/2115/16895/1/IJSTTT3-2.pdf) | B1+B6 | §§2.2-2.4, Figs.7-9 | ZBDD combination-set sharing but no universal compression bound |

### Query and exclusion log

Search families were deliberately disjoint before the branch-lemma redirect:

1. incremental CDCL assumptions, selectors, APIs, preprocessing, inprocessing,
   proof reconstruction, LCG, XOR reasoning, and authoritative solver source;
2. watched CNF and finite-domain supports, AC-3/6/7/2001, STR2/3/bit,
   Compact-Table variants, short supports, dynamic retraction, tries, and
   next-difference lists;
3. partial evaluation/Futamura, offline BTA, Tempo/DyC, inline caches,
   Truffle, FFTW/SPIRAL, function multiversioning, MetaOCaml, and
   semantics-preserving staging; and
4. after the redirect, Boolean CSP dichotomies, Horn least models,
   positive/monotone guards, downward-closed antichains, OBDD/ZBDD/DNNF
   knowledge compilation, conditioning, and exact counterexample encodings.

Ledger-level deduplication is exact: 56 admitted works, 56 unique canonical
locators, 56 unique direct locators, and zero duplicate rows. Alternative
publisher/arXiv/mirror representations were collapsed to one work unless the
second artifact was independently inspectable implementation evidence. Examples
not counted include abstract-only ResearchGate/publisher pages, the 403-only
Woeginger MON-CSP page, secondary Fredman--Khachiyan citations without an
opened original, and duplicate Schaefer/Darwiche representations. Search
snippets were discovery aids, never ledger artifacts, so no fabricated “hit
count” is reported.

## 4. Proposed algorithm and exact data structures

### K1: branch/Decision-collapsed physical relation

Under the independently reviewed current-emitted theorem:

- validate the reviewed current-writer census and capacity-fit assumptions;
- set every clue branch false and omit every now-dormant non-BRANCH Decision
  axis without equating it to a physical variable;
- compile the complete physical relation `X0` over Stable Card assignments;
- store hierarchy-resolved `Follow` and `Violation` over `X0`;
- use a base-25 index over four padded physical axes under the reviewed ONTIC
  frontier and reject any plan outside that source-scoped proof;
- key retained artifacts by the full observer/evidence coordinate and exact
  capacity status.

The dense relation is the safety representation. OBDD/ZBDD/d-DNNF sharing may
be compared as optional preprocessing only if arena overflow returns to the
dense route within the same bound.

### K2: event-driven exact factor maintenance

Use flattened `incidence_offsets`, `incidence_rows`, fixed support tuples or
residue indices, `guard_status`, `source_epoch`, dirty bitsets, a deterministic
ring queue, and a reversible trail where search remains. Constraint-specific
revisions include exact binary/table support and a global copy/cardinality
check; no local value survives merely because independent supports exist.

For relation construction, each exact factor can produce or update an
assignment mask, which is ANDed into the current relation. Deactivation or
widening reawakens/rebuilds affected factors; it cannot invert a deletion-only
trail. Streaming masks avoid retaining `F_cap*12208` words per game.

### K3: proof-carrying offline kernels

Pre-lower schedule/layout variants for `n=0..4`, clue versus play/discard
geometry, and bounded factor layouts after their premises are proved. The class
ID may select only evaluation schedule/layout; all semantic data remain dynamic.
A shape-compatible `lax.switch` selects a precompiled route. Every specialized
route carries an overlap differential and a case proof against a separately
hard-bounded exact universal route. The reviewed `25^4` universe supplies the
physical safety envelope, but W1-2 has not supplied its complete factor
compiler, scope validator, or implementation.

## 5. Bidirectional HSM mapping

| Common invariant(s) | HSM to K1/K2/K3 | Candidate state back to HSM observable |
| --- | --- | --- |
| 1 | deck multiplicities, stacks/discards/tokens/lives/final round are exact factor inputs | a relation bit exists only for a legal complete physical state |
| 2 | Stable Card, never slot alone, indexes identity axes and retained factors | decoded assignment restores the same card meanings through shifts |
| 3-5 | observer-safe projection and literal/grounded/remembered distinctions are immutable query inputs in the full key | no factor or cache answer can contain own-card/future/teaching leakage |
| 6 | exact assignment bits and a global copy factor replace Cartesian supported masks | nonempty means one joint copy-respecting witness, not per-card support |
| 7-11 | focus, side-touch, delayed route order, Prompt, and Finesse are correlated factors/support tuples | a surviving bit retains the same route/prerequisite/target alternative |
| 12-13 | Source/provenance dependencies and Mistaken ever-disabled state are versioned dynamic inputs | relation rebuild/retraction yields the same surviving Applications and never retracts literal facts |
| 14-20 | every convention writer, priority, hierarchy, Decision/Guard effect, tie-break, and capacity quirk is compiled from the same semantic IR | mask labels reduce exactly as the protected oracle where authority is closed |
| 21 | FALSE/TRUE/UNRESOLVED is an explicit status/factor coordinate; peers are not one-hot absent Meaning Constraints | decoded worlds reproduce supported Application truth without flattening |
| 22 | Counterfactual Post-Clue input contains only allowed literal/joint meaning facts | no selected route advances, reveals, or draws while answering the query |
| D01-D20 | unresolved authority is carried as policy/scope metadata, not solved by the algorithm | reports remain current-policy differential claims, never normative resolution |

Reverse mapping is mandatory: every variable, bit, factor, watch, residue,
queue event, specialized class, and overflow flag must identify its owning HSM
table/coordinate. An auxiliary atom with no reverse map is rejected.

## 6. Correctness invariant and proof sketch

### K1, source-scoped conditional proof

Require a quotient from complete protected models to physical assignments
`x`. Downward branch feasibility makes every feasible `(x,b)` project to
`(x,0)`. At all-false, every relationship Decision consumer is behind a false
true-only Guard, literal/copy feasibility is Decision-independent, and every
selected license Decision/Guard is null. Non-BRANCH Decision multiplicity
therefore cannot change feasibility or hierarchy labels at fixed `x`, giving
the D12 physical-base-only folds.

The current-fragment theorem does not extend if a semantically required writer
emits a false-activated restriction, guarded license, non-null license Decision,
positive-minimum Meaning Constraint, or output label not constant on the
claimed physical quotient. These shapes must fail the scope validator or use a
separately bounded exact route.

### K2 local soundness and completeness seam

Every deletion must have no support under its exact owning constraint. Every
sleeping constraint retains a checked support or is queued. That proves a sound
local fixed point only. Completeness comes from K1's exhaustive dense assignment
relation (or another independently proved complete terminal), never from arc
consistency.

### K3 case proof

If the discriminator is total and collision-free, and each route is
observationally equivalent to the universal route over its class, then equality
follows by case analysis. The output equality includes next retained state,
capacity status, and deterministic tie-breaking.

## 7. Executable-style pseudocode

```text
UPDATE(versioned_state, delta):
  if observer/generation/Repair/authority changed:
    invalidate every derived relation, watch, reason, and specialization state
  if delta widens a domain or deactivates a Source/factor:
    enqueue all constraints whose former impossibility may reverse
  else:
    enqueue exact incidence of each deleted value/status change
  run bounded deterministic event queue; publish no output on overflow

BUILD_BASE(plan, frame):
  verify current-writer scope and every capacity status
  set every BRANCH Decision false
  verify every non-BRANCH Decision consumer is dormant at all-false
  valid := exact bounded relation over complete physical assignment x
  for physical_assignment_index in static bounded chunks of [0, 25^4):
    x := decode_physical_assignment(index)
    ok := exact domains AND exact residual copies AND every active unguarded
          restriction/route/prerequisite/witness/cardinality/formula factor
    label_F, label_V := exact unguarded license and hierarchy evaluation at x
    set valid[x], follow[x], violation[x] when ok
  return X0=valid, HF=follow, HV=violation

QUERY_SELECTED(base):
  sat := any(X0)
  bad := any(X0 AND NOT HF)
  violation := any(X0 AND HV)
  return (sat AND NOT bad, violation)

DISPATCH(state):
  class := collision_free_schedule_class(state)  # semantics remain dynamic
  return lax.switch(class, prelowered_n0_to_n4_and_layout_routes, state)
  # every unsupported/sparse-overflow class selects padded dense n=4 route
```

All loops above must become static scans or bounded `lax.while_loop`; the
pseudocode's `for` is not permission for a Python timed-path loop.

## 8. Worst-case and amortized time

Let `n_x<=4` be the reviewed ONTIC physical frontier, `A_x=25^n_x` the padded
physical assignment count, `R` the exact number/cost of active factor checks,
`E_inc` the actual static incidence count, and `T_rev(c)` the revision cost of
constraint `c`. The reviewed capacity-fit current-emitted quotient gives
`A_x<=25^4=390,625`. The former loose `25^8` Decision-by-physical product is a
screened pre-review construction, not a remaining route.

- K1 branch/Decision collapse: `O(T_base(x))` with shared
  existential/universal Boolean
  reductions and `M_sv_guarded=0`; it removes the clue-branch `2^M` factor for
  current emitted rows and the dormant Decision axis, not factor/history
  preparation.
- A dense physical rebuild is `O(A_x*R)` scalar predicate checks. Compiled masks
  take `O(R*12,208)` word work and the three shared
  selected reductions take `O(12,208)` word work.
- K2 shrink-only propagation per branch: `O(sum T_rev(c))` over awakened
  incidences and at most 35,106 deletions. AC2001's binary special case is
  `O(e*d^2)` time/`O(e*d)` space; Gent's support-list bound is conditional on
  monotone DFS. Additions require explicit reactivation/rebuild.
- Any K2 exact branching fallback remains exponential. It survives only when
  K1 dense assignment evaluation is the bounded terminal.
- K3 worst route is `T_dispatch + max_k T_k`; no coverage-weighted average is
  relevant. The dense universal route owns the qualification gate.

Known nested reference payloads alone include `Z*50=91,250`, `L*5=99,310`,
`V*4=14,400`, and `PS*5*20=336,000`, totaling 540,960 references before other
tables. Exact clause/factor/incidence and device-step capacities remain
unresolved. Therefore there is no proved complete-turn sub-second bound.

## 9. Space and preprocessing complexity

Under the reviewed current-emitted quotient, one dense `25^4` bitset uses
12,208 `uint32` words = 48,832 bytes. The loose `25^8` bit relation at about
19.1 GB/game is retained only as a screened historical alternative.
OBDD/ZBDD/d-DNNF arenas are optional and must declare a fixed cap.

Preprocessing may build topology-constant schedules, base-25 decode tables,
factor metadata, incidence arrays, exact class tables, and pre-lowered kernels.
Per-turn dynamic relation construction, Source changes, invalidation, and
synchronization stay inside timing. Memory still needs exact counts for plan
arrays, factor metadata, queue/trail, retained roots, batch lanes, and compiler
executables.

## 10. Dependence on history and ambiguity

K1's current-fragment relation has neither clue-branch nor non-BRANCH Decision
axes. Its reviewed physical width is four. Work can still grow with factor rows/history
until audited caps and with the number of historical roots that are rebuilt.
The branch lemma explicitly does not remove chronological Knowledge solves,
Source graph builds, replay preparation, or final Source maintenance.

Repeated identical coordinates may reuse a relation only under full equality
and unchanged dependencies. Source retraction, Repair, generation change,
domain widening, or authority change invalidates affected state. The full
390,625-assignment physical route with every factor surviving remains the
required adversary; reduced-instance cross-products of `i` and `x` remain a
quotient falsifier only.

## 11. JAX representation and bounded control

Use fixed `uint32` domain/relation arrays; `int32` offsets, incidences, queue,
resume positions, trail, and class IDs; Boolean/enum status arrays; active masks;
and explicit overflow/capacity flags. Base-25 decode can be arithmetic or a
fixed constant table. All queue and reduction control lowers through
`lax.scan`, `lax.fori_loop`, or a statically capped `lax.while_loop`.

No host SAT/CP solver, callback, pointer DAG, Python loop, unchecked hash,
runtime compilation, or data-dependent shape is permitted. Queue/arena
exhaustion cannot return an approximate answer. All `lax.switch` branches must
lower before gameplay and have shape-compatible state.

## 12. Batch behavior, memory, and divergence

Dense enumeration is regular across lanes and attractive for `vmap`; active
factor/guard masks avoid semantic shortcuts. A masked while-loop still runs to
the hardest lane's step count. Heterogeneous specialized classes may lower to
predication or separate branch work; both require measurement of whole-batch
makespan.

The physical `25^4` route is about 48,832 bytes per unlabelled mask before
factor/compiler state and batch replication. Report batch widths `1,2,4,8,...`
to saturation, whole-step latency, throughput, peak memory, and a
declared production width. Never divide batch makespan and call it measured
per-turn latency.

## 13. Incompatible assumptions and semantic gaps

1. The Decision/Guard/license census and separate frontiers are independently
   reviewed for current emitted rows; D01-D20 still limit normative authority.
2. Downward guard feasibility does not imply Horn/dual-Horn/tractable CSP and
   does not bound a generic boundary antichain.
3. Identity Decisions and physical variables remain distinct, but the reviewed
   all-false theorem quotients the Decision axis by dormancy. Runnable
   differential validation of that quotient remains missing.
4. Exact factor/occurrence capacities and a deterministic overflow path are
   missing.
5. K2 local propagation cannot replace global physical witnesses, copy limits,
   or exhaustive terminal evaluation.
6. Source/Mistaken ever-disabled history is not a final Boolean snapshot and
   cannot be used as a cache shortcut.
7. Current-writer specialization may reject schema-valid but unemitted cases;
   supported scope must be declared and authority-approved.
8. The proposal does not yet integrate retained replay, chronological
   Knowledge, Source graphs, plan construction, or caller synchronization.
9. No JAX prototype, compilation result, memory measurement, batch run, or
   warmed latency exists.

## 14. Concrete counterexamples and adversarial tests

- Two cards locally support a rare identity but only one physical copy remains.
- A Connection with two correlated route alternatives is flattened into
  independent application/identity atoms.
- A Guard changes FALSE/TRUE/UNKNOWN and a formula NOT child changes both
  possible and proven truth channels.
- A Source is re-enabled after a watch exhausted its support list; no wakeup
  occurs.
- Two histories have the same final disabled-Source snapshot but different
  ever-disabled Mistaken state.
- A cached clause from one outer observer/evidence boundary is reused by
  another, leaking a private or future identity.
- A synthetic future-schema guarded license, false-activated factor, non-null
  license Decision, or positive-minimum Meaning Constraint is accepted instead
  of rejected or routed to an exact fallback.
- Unguarded Source-sensitive Save-response rows have different physical
  predicates and duplicate-copy interactions across disabled-Source masks.
- All four physical axes remain maximally ambiguous, every relevant factor row
  is active, and no counterexample appears early. Separately enumerate
  non-BRANCH Decision values at fixed `x` on reduced instances to falsify the
  dormancy quotient.
- Queue, trail, DAG, factor, or decode arena reaches its exact last slot and
  then overflows.
- A heterogeneous batch has one dense fallback lane and many fast lanes; the
  full batch makespan is the evidence.
- Specialized and universal routes meet at every class boundary, Source
  transition, Repair, final round, and capacity-status case.

## 15. Proposed isolated prototypes and differential oracles

### P1: `branch-collapse-relation`

Capture reduced current-schema plans without modifying protected code. Build
both exhaustive branch/Decision enumeration and the proposed base-only physical relation. First
exhaust all reduced domains; then differentially query bounded protected
`classify_action_plan`/historical solves for clue, play, discard, Save-response,
empty worlds, exact copies, NOT formulas, Source states, and all observable
labels. Force schema-valid counterwriters and require explicit rejection.

Use explicit `(i,x,b)` enumeration as the reduced-instance oracle and require
the physical-only mask to agree for every `i` at fixed `x`. Then test the
full-capacity base-25 mask, a fixed-arena ZBDD/OBDD, and exact frontier subset DP
where their premises hold. The reviewed `25^4` universe is an acceptable
source-scoped safety design, but not yet an implemented fallback.

### P2: `event-factor-queue`

Implement each constraint family's exact support/event table in isolation.
Exhaustively compare fixed points with full rescans on reduced instances; then
test backtracking, widening, Source re-enable, Repair, queue deduplication, and
forced overflow. Integrate only after P1 supplies the complete terminal query.

### P3: `offline-kernel-switch`

Pre-lower `n=0..4` and a few schedule/layout routes around the same P1 semantic
IR. Differentially compare every overlap and class transition with the padded
universal route, measure compile size/first call/warmed paths, then test batches.
No route may hide relation construction or invalidation outside timing.

Promotion path: fixed-seed invariants -> exhaustive reduced parity -> bounded
protected differential -> full selected-path JAX prototype -> every-turn and
adversarial benchmarks -> independent semantic/complexity/JAX/benchmark review.

## 16. Funnel verdicts

| Formulation/candidate | Verdict | Evidence |
| --- | --- | --- |
| B1 generic incremental SAT/LCG | `SCREENED OUT` as complete algorithm | exact generic search remains exponential; no static clause/step ceiling; old nested or host fallback is disallowed |
| B1 K1 branch/Decision-collapsed physical relation | `CONCEPTUAL` | current-emitted physical-only equations and `25^4` universe independently reviewed; scope validator, factor cap, integration, prototype, differential, and timing absent |
| B6 K2 watched/event-driven factor maintenance | `CONCEPTUAL` component | precise local soundness patterns and per-event savings; propagation alone incomplete and widening/global-copy seams unresolved |
| C6 runtime/adaptive specialization or current fallback | `SCREENED OUT` | runtime compilation violates JAX contract; default work remains catastrophic; typical coverage cannot qualify |
| C6 K3 precompiled proved routes plus exact fallback | `CONCEPTUAL` | route-equivalence proof shape and physical `25^4` envelope only; complete factor compiler, class proof, prototype, compile/memory/batch/latency evidence absent |

Research recommendation: prototype K1's physical-only all-false projection
first and use explicit `(i,x,b)` enumeration only as its reduced differential
oracle. The reviewed theorem supplies a finite `25^4` current-emitted universe,
but no implementation or complete factor compiler yet. Use K2 only to reduce
factor/update work, and K3 only after the
universal K1 path is exact and measured. None may be
reported as `VIABLE`, exact-semantics proven, sub-second, or production-suitable
on this evidence.
