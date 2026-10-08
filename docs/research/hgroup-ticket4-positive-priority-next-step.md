# Ticket 4: complete singleton-live discard priority

This records the historical TDD slice after the non-self observation-request
checkpoint. Follow the [master checklist](hgroup-tickets-4-5-checklist.md) in strict
numeric order and use its current criterion. This is not a separate work queue.
The broader discard predicate, repeated cross-identity bounds, and
removal of all runtime search remain open. The occurrence-table implementation
and exact two-checkpoint reduction are now integrated after all eight compiled
resource cases passed. Main-workspace selected behavior and exact persistent
state checks and all seven strengthened four-card queries pass. Protected
verification has completed with 8,803 individually reviewed differences and zero
replay errors; the clean-pass requirement remains unmet. Earlier failed experiments
below remain recorded as history; their rejected changes are absent.

## Predicate and sufficient premises

Fix a receiving observer's complete compatible hand assignment X. Let E be
the actor's occupied slots before the discarded target. Every member of E has
a receiver-visible actual Trash identity allowed by its ordinary actor domain;
all later actor cards are fixed. Ordinary domains are public literal masks
intersected with the shared raw direct-record masks. Public actor guards are
checked against the public literal masks separately.

Require shared direct records, no Routes, no private actor guards or actor-owned
relationships, and no useful-copy lower bounds. The receiver's complete SELF
feasibility certificate must admit the parked actual actor hand, including its
direct restrictions and strong useful-copy charges, for every compatible X.
Marginal feasibility alone is insufficient. Retain the original trusted Follow,
no-Violation/no-overflow checks and the public all-Trash target premise.

For each live identity j define:

```text
W_j(X) = count_j(C, X) <= V_j - 1
         AND count_j(P_j, X) = 0
         AND no fixed visible independent positive j supplier.
```

C is the original receiver cohort. V_j is the physical supply remaining after
public and visible nonreceiver cards are charged. P_j contains receiver cards
whose independent raw positive evidence supplies j when assigned j. Read those
roles from `raw.promised` or raw GOOD_TOUCH reasons, not displayed Good Touch.
IDENTITY_ONLY facts constrain domains but do not create positive suppliers.

The complete earlier-slot priority condition in this fragment is:

```text
for every earlier slot s, there exists j in its ordinary live domain: W_j(X).
```

Necessity requires both an ordinary live witness and an omitted-target absence
witness. Sufficiency parks every other earlier card at its certified actual
Trash identity and moves only s to j. This releases a Trash copy and consumes
one spare j. If s is strong, W_j excludes every competing positive j supplier,
so its one useful charge fits. Its own charge disappears in the omitted-target
comparison. Different earlier slots need different witnesses, not one joint
assignment making all earlier cards live.

With no Routes, omitting s changes only its own direct fields. That card belongs
to the actor, so it cannot affect receiver subset P_j; its visible actual Trash
identity cannot supply live j either. The discarded target is also publicly
Trash. Therefore the producer can reuse the ordinary raw promises and domains
already compiled by `_retain_dead_relationships`. The separate existing
live-target coverage producer still needs its own omission.

## Singleton case and proposed representation

When every earlier live domain is the same singleton {j}, the exact predicate
is one identity-local occurrence function:

```text
T(S) = popcount(S) <= k AND (S & positive_source_positions) == 0.
```

The cohort has at most five cards, so an arbitrary such function fits in one
32-bit truth table. Existing occurrence grounding already accepts arbitrary
identity-local subset allowances. Repeated records for the same identity
intersect after coordinate mapping; different identities use their respective
factors. This adds no cross-identity continuation state (Q=1 for these unary
factors), regardless of the number of retained events. Existing NAND factors
keep their separate requirements.

The simplest proposed codec keeps the existing 50-bit source bitmap, nine-bit
payload, and five-bit owner/kind code, adding one truth-table word. The existing
count/exclusion kind becomes a generic occurrence kind with identity payload
0–24. Coverage/count APIs construct equivalent tables. NAND/equality retain
their existing metadata and initialize the third word to zero.

Table coordinates follow ascending original Stable Card IDs. A public reveal
conditions the removed coordinate to one iff it matches the record identity,
then compresses the remaining coordinates before deleting that Stable ID.
Unrelated reveals therefore condition zero; fresh draws never join the cohort.
An all-true table retires, while an all-false table remains active contradiction.
Existing equality/NAND reveal transitions initialize the corresponding unary
table. All clauses for one event are composed before its single atomic insert;
different conflicting insertions must still fail atomically.

Word cofactoring needs no record-by-32 Boolean expansion. For coordinate p and
value b, shift right by `b*(1<<p)` and mask with the pth entry of
`55555555,33333333,0f0f0f0f,00ff00ff,0000ffff` (hexadecimal). For k=p through 3,
replace u with `(u | (u >> (1<<k))) & mask[k+1]`. The resulting low 16 bits are
the compressed cofactor; then clear bits above the surviving arity.

One additional word per event slot adds 200/400/600/800 persistent bytes for
2/3/4/5 players, giving projected totals 6,468/7,073/7,290/7,894 bytes.
These are arithmetic estimates; every compiled temporary and persistent gate
still needs measurement before integration.

A two-word alternative can rank all cohorts of size at most five in 22 bits:
`sum(C(50,k), k=0..5) = 2,369,936 < 2^22`. With a 32-bit table, five-bit identity,
and five-bit metadata it fits exactly 64 bits. This adds combinatorial decoding
and reranking to every reader and reveal. The bitmap proposal is simpler;
neither alternative has a newly measured runtime or temporary-memory result.

Local guards/direct facts are not automatically an equivalent representation:
omitted-target comparisons remove those target fields but retain independent
action relationships. Any alternative must preserve the full event predicate
under omission as well as ordinary queries and public lifecycle.

## Production test

Use the existing physically consistent two-earlier-card boundary. Alice has
actual `(R1,R1,R2,Y3,G3)` with both earlier domains `{R1,B1}` and fireworks R2.
Bob has `(B1,B1,Y1,G1,W1)`. Add a shared weak or strong positive `{Y1,B1}` record
on Bob's slot-two Y1, with consistent literal knowledge and rank-one clue flag.
This is a controlled selected boundary, not a reconstructed native clue history.

Alice's slot-two R2 discard originally Follows without Violation or overflow.
Afterward, require these production joint-query results:

- Preserve Bob `(B1,B1,Y1,G1,W1)`.
- Reject `(B1,Y1,B1,G1,W1)`: two B1s leave spare physical capacity, but the
  positive supplier would make Alice's earlier live alternative Duplicated.
- Reject three B1s in unmarked slots 0/1/3: physical capacity is exhausted while
  the positive slot two is forced to Y1, independently satisfying absence.

The expected five-source table has 11 allowed patterns: zero, four singleton
patterns, and six pairs excluding the positive source. Both weak and strong
cases are tested through the existing selected-turn and joint-query seams.
The unchanged-runtime run fails in both weak and strong cases at the intended
post-discard positive-supplier assertion. Both originally Follow without
Violation or overflow, and the valid two-unmarked-copy assignment remains
feasible. The failure log is
`/private/tmp/hgroup-ticket4-positive-priority-red.log`.

Independent review confirmed that guards and identity-only direct facts survive
ordinary lifecycle but are removed by omitted-target queries. They cannot replace
the complete independent relationship without new provenance semantics. The
isolated implementation will therefore use the three-word occurrence record.

The first isolated candidate passes both weak and strong production cases.
Only `identity_relationships.py`, `discard_semantics.py`, and the state-field
documentation in `hsm_types.py` differ from its recorded base. It reuses the
existing direct promises and actor certificates, and combines the quota and
source absence in one generic unary table. The reader computes only the 32
outer-hand patterns, then reuses their packed word across owner-slot choices;
four-card hands naturally repeat their 16 patterns within that word.

Independent source review found the producer and reveal/cofactor logic sound,
and requested two fixes before further validation: reject excluded-source flags
outside the declared cohort, and canonicalize false tables at insertion as well
as on reveals. Both fixes are applied in the isolated candidate. A follow-up
run passed all six cases: the new weak/strong cases, existing matching/unrelated
reveal conditioning, prior-record allocation failure, and factual-only rollback.
An independent packing review also found no defect: H4/H5 observer patterns
repeat exactly across owner choices, ascending-ID coordinates agree for unsorted
hands, and the cofactor removes the original coordinate before compaction.
Compiled resource measurements and the new combined-predicate middle-source
removal case are pending. No candidate runtime is integrated.
The candidate and logs are under `/private/tmp/hgroup-ticket4-positive-priority/`.

The first exact three-player selected memory case failed: 29,219 argument,
7,300 output, **700,952 temporary**, zero alias, and 2,809,256 generated-code
bytes. This is 952 bytes above the unchanged strict ceiling; integration is
blocked on a measured reduction. The previous integrated executable used
698,632 temporary bytes. No other candidate resource pass is claimed.

The follow-up isolated memory experiment replaces the 24-column pair-payload
decode with five fixed integer threshold steps and canonicalizes false unary
metadata with a bit mask. Both preserve existing encodings exactly; neither
changes relation applicability, truth tables, or overflow. Their allocation
measurement leaves temporary memory unchanged at 700,952 bytes. Generated code
falls to 2,808,560 bytes, and measured three-player persistent state is 7,073
bytes. The compiler allocation report is retained in `integer-decoder/` under
the candidate directory. This experiment does not satisfy the temporary gate.

The combined lifecycle test is RED on the unchanged runtime at its intended
assertion. Alice's original discard follows; Bob's later positive Y1 discard
violates but still reveals/removes that middle original source. Two surviving
original B1s plus a fresh B1 draw remain feasible, while three original B1s
incorrectly remain feasible without the new retained predicate. The failure
log is `lifecycle-red.log` in the candidate directory. The weak/strong production
cases also now require the positive card's omitted-target comparison to preserve
the independent action-derived B1 exclusion.

All three revised candidate cases pass: weak and strong positive-source
exclusion, including their omitted-target assertions, and the combined
middle-source removal/fresh-draw case. The log is `omission-lifecycle-green.log`.

All seven four-card query compatibility cases also pass (`h4-codec-green.log`).
The observer's unsorted original IDs are `[40,2,33,7]`, its quota is one R1,
and ID33 cannot supply R1. Six independently specified complete assignments
cover both halves of a packed word, a later joint-frame word, the fourth
observer coordinate, quota rejection, and exclusion rejection. Owner R1s
remain outside the quota. The unpinned query preserves every supported marginal
and removes R1 only from the excluded source.

Five existing coverage/equality/NAND lifecycle cases also pass on the candidate
(`compatibility-green.log`). This includes matching and unrelated public reveals
and preservation of the original correlated alternatives.

The next isolated resource experiment compacts only read-only single-observer
query banks. A real removal's event block has at most one record for each
receiving observer; selecting that owner and OR-reducing the block therefore
copies exactly one complete record, not a conjunction of different clauses.
The canonical bank becomes 50 records regardless of player count. Persistent
storage and insertion coordinates stay intact. Already compact/shortened banks
retain their layout, and two-player banks need no reduction. Every caller keeps
the selected outer observer even when its modeled owner changes. Independent
source review confirms those premises; arbitrary synthetic canonical banks
with duplicate same-owner records in one event block are outside this invariant.
The four-card fixture now also puts a different observer's contradiction in
the same removal block; its revised checks are pending.

Observer compaction measures 700,904 temporary bytes, only 48 bytes less, with
2,813,672 generated-code bytes. It is rejected and removed from the candidate:
the small measured improvement does not justify another layout contract.
The detailed allocation comparison finds only eight fewer live scalar bytes
at the array-heap peak; the action-loop tuple loses two pointers. Four live
1,200-byte arrays remain, so source-bank arithmetic did not predict the peak.

A separate probe reduces `route_state.group_masks`' query tile from eight rows
to four. Every query still unions every original record; no predicate or game
axis is shortened. Two 65,536-byte compiler intermediates originate there,
but the subsequent lifetime review finds neither is live at the array peak.
The measurement confirms no temporary reduction: 700,952 bytes, with 2,810,128
generated-code bytes. This probe is rejected and reverted. The next allocation
target is the two simultaneously live three-row cross-identity checkpoint banks;
retaining boundaries 5 and 15 would remove one row from each and reconstruct
boundaries 10 and 20 with the existing fixed warmup path.

The isolated checkpoint change passes the four existing cross-identity oracle
geometries, the five-identity-domain oracle, and both randomized unary-factor
oracle modes. A further five-identity case uses alternatives 9/10/14/19/20 and
fixed cards 0/5/15/21/24; it also passes, exercising nonempty work across the
newly reconstructed boundary rather than only the early identity block.
The implementation retains checkpoints 5/15 and warms blocks two/four by five
identities before normal reverse reconstruction. Total forward transitions
become 60 instead of 55; the maximum local rebuild remains ten steps. Q,
canonical frontier keys, support, and witness recovery are unchanged.

The selected-three checkpoint measurement passes: **687,480 temporary bytes**,
29,219 argument bytes, 7,300 output bytes, zero aliases, 2,811,496 generated-code
bytes, and 7,073 persistent bytes. The 13,472-byte temporary reduction closely
matches the 13,456-byte simultaneously live checkpoint payload reduction;
it is measured on the complete production executable. All eight standard
selected/catalogue resource cases are now being checked. No integration or
other resource result is implied by this one passing geometry.

The serial resource sweep has now passed all four selected geometries with
`XLA_FLAGS` unset, the same CPU backend, and the shared enabled JAX cache:

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,402 | 6,695 | 644,136 | 0 | 2,800,720 |
| 3 | selected | 29,219 | 7,300 | 687,480 | 0 | 2,811,496 |
| 4 | selected | 29,888 | 7,517 | 603,736 | 0 | 2,547,592 |
| 5 | selected | 32,264 | 8,121 | 674,984 | 0 | 2,569,792 |
| 2 | catalogue | 13,997 | 28,213 | 505,656 | 0 | 1,924,496 |
| 3 | catalogue | 15,816 | 42,076 | 559,112 | 0 | 1,922,088 |
| 4 | catalogue | 16,285 | 55,401 | 435,272 | 0 | 1,683,392 |
| 5 | catalogue | 17,863 | 69,193 | 481,184 | 0 | 1,700,480 |

All eight cases passed in one serial process (`all8-memory.log`). These are
compilation measurements, not synchronized call timing or cold-compilation
measurements. The integration patch was applied only after all recorded base
hashes matched; it changes four runtime files and includes neither rejected
query-bank compaction nor the rejected four-row group-union tile. Independent
source review found no blocking issue or test-specific runtime branch. Its one
comment clarification distinguishes earlier Trash cards from other fixed visible
cards, which may still be live and are counted or excluded by the existing proof.

All eight selected main-workspace behavior cases pass after integration:
weak/strong positive-source exclusion and omitted-target retention, middle-source
removal/fresh draw, NAND conditioning, both equality variants, and the two
coverage reveal paths (`integrated-behavior.log`). The integrated four runtime
files match the measured candidate byte for byte. Fixed-revision size checking
passes across 157 final-tree files. Exact persistent-size checking also passes:
6,468 / 7,073 / 7,290 / 7,894 bytes for 2–5 players. All seven strengthened
four-card observer-isolation checks pass (`integrated-h4.log`), including an
unrelated observer's contradiction in the same original removal block.
Protected verification completed in
`/private/tmp/hgroup-ticket4-positive-priority-verifier.log`: exit 1, zero games
passed, four failed, 8,803 differences, and zero replay errors. All 169 selected
actions retain Follow=true and Violation=false. The only changed catalogue
verdict is still unselected B4 action 5 at seed 0 boundary 46 (selected action 7).
The complete substantive report has 17,160 lines and 442,997 characters; its
SHA256 is `5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Direct report-body comparison also establishes equality with the preceding
non-self checkpoint, but equality alone is not semantic acceptance.

Fresh root and independent reviews classify all 8,803 differences: 6,884 schema
additions, 1,845 category partitions, 17 witness-supported corrections, 14 other
justified fields, 31 side warnings, and 12 Minimum Value changes. The category
audit checks all 3,442 cards with zero failures and 17 nonpartition exceptions.
Review rechecks 23 ordinary and 22 absence assignments across 23 choices and
all 43 side/value contexts. Saved witnesses validate their captured constraints;
they do not validate the current compiler or the new positive-priority predicate.
The production tests and independent oracles above cover that new behavior.
Protected verifier/comparator and approved game bytes remain untouched. The
separate clean-pass requirement remains unmet.

## Limits of the broader formula

For multiple live identities, a true W_j covers the earlier slots admitting j.
One event has at most 16 coverage states; identical or implied obligations can
be removed exactly. That per-event bound does not remain 16 after repetition.
An exact general continuation state can carry occupied slots and unmet
obligations, but its unreduced bound grows exponentially with the number of
obligations. No acceptable global work/storage bound is proved by this proposal.
Full derivation and independent reviews are retained in
`/private/tmp/hgroup-ticket4-witness-coverage-and-unary-tables.md`.

## Catalogue purity checkpoint

After nonfocus omission integration, the production `HSM.evaluate_actions`
test `test_hypothetical_discard_preserves_retained_knowledge_across_catalogues`
passes in `test_batch_interface.py`. It reuses the weak-positive boundary above,
where actually selecting Alice's slot-two discard excludes Bob's assignment
`(B1,Y1,B1)` in slots 0/1/2. Before and after repeated catalogue inspection,
that same assignment remains feasible. Queries `[2,0,2,1]`, their repetition,
and their reversed order have exactly corresponding Follow/Violation/overflow
masks; both slot-two queries Follow. Every input state and authority leaf is
unchanged, and evaluation returns no next state. The existing selected-action
test supplies the contrasting real-observation control.

Source review confirms evaluation returns only the classifier result and carries
no updated state across action columns. Discard inference and reveal conditioning
are called only from selected advancement. Independent review confirms the
test covers the previously missing hypothetical-teaching case. No runtime code
changed for this checkpoint. Log: `/private/tmp/hgroup-ticket4-catalogue-purity.log`.
Criterion 4.19 is checked for the current revision and requires revalidation if
later changes affect evaluation. Fixed-revision size checking passes 158 files.

## Next extension: one required live witness shared by broader domains

The next isolated producer change admits different earlier live domains L_s
when one earlier slot has L_a={j} and every L_s contains j. All other shared
direct-record premises remain, including no Routes or actor-owned relationships,
public actor guards, fixed target/later cards, and complete receiver SELF
certification. The visible actual identity of each parked earlier card must be
public Trash and admitted by its ordinary domain. No receiver hidden physical
identity is consulted.

Under these premises, priority is `AND_s OR_{k in L_s} W_k`. The singleton
requires W_j; conversely W_j independently witnesses every earlier card, using
the same spare copy in different explanations while parking all others at their
certified Trash identities. Thus the complete fragment reduces exactly to the
existing quota-and-positive-absence table W_j. A mere common intersection would
not prove necessity: when both earlier cards also permit G1, a separate G1
witness must remain available even if Bob exhausts B1.

The candidate selects nonempty singleton live domains using population count,
requires their union to be singleton, and requires that identity in every
earlier live domain. Conflicting singleton identities or no singleton anchor
decline this fragment. Receiver certification now explicitly checks public
Trash containment; disjointness from j is no longer used to establish Trash
when a broader domain admits other live identities. Existing SELF checks still
exclude empty or ambiguous visible identities. The record codec, truth tables,
source cohort, lifecycle conditioning, omission persistence, and equality/NAND
producer conditions remain unchanged. No persistent field or test-specific
runtime path is introduced.

The production selected-step test broadens only Alice's second earlier domain
from {R1,B1} to {R1,B1,G1}, leaving her first domain {R1,B1}. Main runtime fails
the intended post-discard exclusion of Bob's three original B1s, while the
original Follow/noViolation/noOverflow checks pass. RED log:
`/private/tmp/hgroup-ticket4-singleton-anchor-red.log`.

The isolated candidate passes all three cases in `green.log`: equal domains,
one broader domain, and two broader domains. The last preserves Bob's three-B1
possibility through the available G1 explanation. All four weak/strong positive
supplier cases also pass (`positive-green.log`), including quota, source absence,
and omission of the positive card's own evidence. Independent source reviews
found no correctness concern. A live parked G1 would be excluded by this
conservative premise; that fact is not itself a semantic counterexample to
quota soundness and is not asserted as such in the tests.

Candidate: `/private/tmp/hgroup-ticket4-singleton-anchor/src/rl/`.
Only `discard_semantics.py` differs, with 250 code lines and a largest decorated
callable of 29. All eight compiled resource cases pass, and the reviewed change
is integrated after checking the original main source hash. Integrated runtime
bytes equal the measured candidate; the official size check passes 158 files.
All eight main-workspace behavior cases pass (`integrated-behavior.log`): the
three earlier-domain cases, four weak/strong positive-source cases, and existing
source-removal/fresh-draw lifecycle. Protected verification completed in
`/private/tmp/hgroup-ticket4-singleton-anchor-verifier.log`; the fresh audit
is recorded below.
The complete derivation is in
`/private/tmp/hgroup-ticket4-singleton-anchor-next-step.md`. This extension does
not solve general multi-live disjunctions or establish their repeated-action
state bound.

Every argument/output/temporary/alias allocation and persistent size matches
the preceding nonfocus omission checkpoint. CPU measurements use the same
enabled JAX cache and unchanged compiler flags:

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,402 | 6,695 | 644,136 | 0 | 2,801,856 |
| 3 | selected | 29,219 | 7,300 | 687,480 | 0 | 2,812,904 |
| 4 | selected | 29,888 | 7,517 | 603,736 | 0 | 2,548,584 |
| 5 | selected | 32,264 | 8,121 | 674,984 | 0 | 2,570,848 |
| 2 | catalogue | 13,997 | 28,213 | 505,656 | 0 | 1,925,648 |
| 3 | catalogue | 15,816 | 42,076 | 559,112 | 0 | 1,923,264 |
| 4 | catalogue | 16,285 | 55,401 | 435,272 | 0 | 1,684,800 |
| 5 | catalogue | 17,863 | 69,193 | 481,184 | 0 | 1,701,568 |

Persistent state remains 6,468 / 7,073 / 7,290 / 7,894 bytes. Log:
`/private/tmp/hgroup-ticket4-singleton-anchor/all8-memory.log`. These measurements
do not establish synchronized latency or cold compilation time.

Protected verification exits 1 with zero games passed, four failed, 8,803
differences, and zero replay errors. Its 17,160-line substantive report has
442,997 characters and SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Direct complete-body comparison confirms equality with the nonfocus omission
report. All 169 selected actions remain Follow=true and Violation=false. The
only changed catalogue verdict remains unselected B4 at seed 0 boundary 46,
action 5, versus selected action 7.

Fresh root and independent reviews classify every row: 6,884 schema additions,
1,845 category partitions, 17 witnessed corrections, 14 other justified fields,
31 side warnings, and 12 Minimum Value changes. The fresh category audit checks
3,442 cards with zero failures and 17 nonpartition exceptions. Both reviews
recheck 23 ordinary and 22 absence assignments across 23 choices plus all 43
side/value contexts. The other fields remain seven strict-knowledge losses,
six independent B4 playability corrections, and one unsupported giver-owned
Y2 connector removal. No new incompatible result was found. Saved witnesses
validate captured constraints, not the current singleton producer/compiler or
nontrivial occurrence factors. The focused production tests and the predicate
reduction above separately support the new fragment. The clean-pass requirement
remains unmet; report equality is not blanket acceptance. Fresh artifact:
`/private/tmp/hgroup-ticket4-singleton-anchor-category-audit.json`.

## Multiple singleton requirements

The next production RED has public R3, Alice's actual hand
`R1 R2 R3 Y3 G3`, and Bob's actual hand `B1 B1 B2 Y1 G1`. Alice's two
earlier ordinary domains are `{R1,B1}` and `{R2,B2}`; her remaining cards
are fixed. These are disjoint rank rectangles, with a physically completed
deck charging the three public red plays. This controlled boundary does not
claim a reconstructed clue history. Both an exhausted-B1 hand and an
exhausted-B2 hand are feasible before the trusted slot-two discard. The
previous producer learns neither restriction, causing the intended
post-discard assertion to fail. RED log:
`/private/tmp/hgroup-ticket4-multiple-singleton-red.log`.

Let A be the set of singleton earlier live domains. Require A to be nonempty
and every earlier live domain to contain an element of A. Each member j of A
has an earlier singleton anchor, so its witness predicate W_j is necessary.
Conversely, satisfying every W_j gives every broader earlier domain an
available witness. Thus complete priority in this fragment is exactly
`AND(j in A) W_j`, where W_j combines a spare physical copy with absence of
an independent positive supplier. Different earlier slots use separate actor
counterexamples. All other earlier cards are parked at their certified visible
public-Trash identities, preserving the prior proof's shared-domain, fixed
later-card, no-Route, no-actor-relation, and SELF-feasibility gates.

At most H-1 earlier occupied cards precede a target, giving at most four
distinct anchors. This structural bound does not truncate a history or a
domain. The producer extracts distinct anchors in ascending identity order,
reuses the existing SELF certificate, and emits one complete conjunction only
after every required identity passes the receiver's visibility and positive
supplier checks. General multi-live disjunctions and full actor elimination
remain unsolved.

The isolated candidate expands the existing record from three to four uint32
words. Source bits and owner metadata remain in the first two words. Kind 4
stores four 16-bit lanes in the remaining words: identity in bits 11–15,
quota in bits 8–10, reserved zero bits 5–7, and source exclusions in bits 0–4.
Unused lanes are `0xf800`. Quotas normalize against the common original
source cohort; false conjunctions become active canonical unary false records,
and tautological factors retire. Legacy kinds have a zero fourth word.
Repeated conjunctions remain intersections of per-identity occurrence tables,
so this fragment introduces no additional cross-identity continuation state.

Public removal decrements only the matching identity's quota, rejects an
excluded matching source, and removes that source's position from every
exclusion mask. Unrelated reveals preserve the original record. New draws
never enter the old cohort. All enabled observers share the existing atomic
allocator. Duplicate active identities are rejected rather than merged;
the producer already emits distinct identities. Strict static shape validation
prevents more than four lanes from silently losing requirements.

Candidate source: `/private/tmp/hgroup-ticket4-multiple-singleton/src/rl/`.
The first production GREEN passes in `green.log`, preserving both restrictions
and the actual Bob hand. Independent source reviews found the producer and
conditioning algebra sound and caught the now-fixed oversized-lane validation
gap. All eight compiled resource cases pass in `all8-memory.log`. The three
measured runtime files are integrated after exact base and candidate hash
checks. All five main-workspace production cases pass in
`integrated-behavior.log`. The exact-size test also passes in
`integrated-persistent.log`: 6,668 / 7,473 / 7,890 / 8,694 bytes for 2–5 players.
Protected verification and the fresh full-report audit are complete below.
No new synchronized timing or cold-compilation claim is made.

| Players | Operation | Arguments | Outputs | Temporaries | Aliases | Generated code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | selected | 26,602 | 6,895 | 646,024 | 0 | 2,820,928 |
| 3 | selected | 29,619 | 7,700 | 690,200 | 0 | 2,828,776 |
| 4 | selected | 30,488 | 8,117 | 608,248 | 0 | 2,567,128 |
| 5 | selected | 33,064 | 8,921 | 679,304 | 0 | 2,588,936 |
| 2 | catalogue | 14,197 | 28,213 | 506,440 | 0 | 1,936,296 |
| 3 | catalogue | 16,216 | 42,076 | 559,896 | 0 | 1,934,176 |
| 4 | catalogue | 16,885 | 55,401 | 436,056 | 0 | 1,694,616 |
| 5 | catalogue | 18,663 | 69,193 | 481,968 | 0 | 1,711,480 |

Measurements use the same CPU, enabled JAX cache, and unchanged compiler flags.
Source hashes and the three-file candidate patch are saved alongside the log.

The maximum four-label fixture also produces the intended old-runtime RED
(`four-red.log`) and passes with the two-label case (`two-four-green.log`).
It uses public R4, actor `R1 R2 R3 R4 R1`, four earlier rank-specific red/blue
domains, and receiver `B1 B2 B3 B4 Y1`. Separate physically feasible hands
exhaust B1, B2, B3, or B4; all four are rejected after the trusted last-slot
discard, while the actual hand remains supported.

The weak and strong positive-source variants use the ordinary rectangle
`{Y1,Y2,B1,B2}` on receiver slot three, actually Y1, with matching shared
direct positive evidence. Four probes independently violate B1 count, B2
count, positive B1 absence, and positive B2 absence. Each is feasible before
learning, then excluded; the actual hand remains. The weak case fails at the
intended old-runtime assertion in `positive-red.log`; both variants pass in
`positive-green.log`.

A real subsequent receiver discard reveals original B1 and draws a fresh B1.
Seven independent complete assignments check that only the B1 quota decreases,
both historical positive exclusions move with their original source from slot
three to two, and the new draw inherits neither restriction. The old runtime
fails the first surviving-original count exclusion (`lifecycle-red.log`);
the candidate passes every assignment (`lifecycle-green.log`).

All fourteen H4 occurrence-query checks pass (`h4-green.log`) across legacy
tables and structured bundles. They preserve source coordinates for unsorted
Stable IDs 40/2/33/7, independence from modeled-owner assignments across packed
word boundaries, complete supported marginals, and isolation from another
observer's contradictory record at the same event. The bundle includes a
second Y1 factor whose three-copy bound is already implied by physical counts;
the independent expected assignments therefore remain the original oracle.

All thirteen focused compatibility cases pass (`compatibility.log`), covering
the existing singleton-anchor and no-anchor behavior, weak/strong positive
suppliers, source removal/fresh draws, allocation failure, coverage and equality
reveals, and cross-identity exclusion. Runtime source hashes still exactly
match the candidate measured in the all-eight resource run.

Protected verification exits 1 with zero games passed, four failed, 8,803
differences, and zero replay errors. Log:
`/private/tmp/hgroup-ticket4-multiple-singleton-verifier.log`. Its complete
17,160-line substantive report has 442,997 characters and SHA256
`5147e79391209d154acc33221fa0c4c3aa5c9fd66903a0a8763662c434cc5ae8`.
Direct full-body comparison confirms equality with the preceding singleton
witness report. All 169 selected actions remain Follow=true and Violation=false;
the only changed catalogue verdict is unselected B4 at seed 0 boundary 46,
action 5, where the selected action is 7.

Fresh root and independent reviews account for every row: 6,884 schema
additions, 1,845 category partitions, 17 witnessed corrections, 14 other fields,
31 side warnings, and 12 Minimum Value changes. The new category artifact
`/private/tmp/hgroup-ticket4-multiple-singleton-category-audit.json` checks
3,442 cards with zero invariant failures and 17 nonpartition exceptions.
Both reviews revalidate 23 ordinary and 22 absence assignments across 23 choices
plus all 43 side/value contexts. The 14 other fields remain seven strict-knowledge
losses, six independent B4 playability corrections, and one unsupported
giver-owned Y2 connector removal. No new incompatible report change was found.

The saved assignments validate their captured constraints, whose occurrence
factors are unrestricted. They do not independently validate the current
four-word compiler or new bundles; the new production cases, H4 query oracles,
and explicit predicate/cofactor derivations provide that separate evidence.
Complete report equality is not blanket acceptance, and the separate clean-pass
requirement remains unmet. Approved bytes and protected code remain unchanged.
The official fixed-revision size check passes all 159 final-tree files.
