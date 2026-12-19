# Algorithms for a 200 µs H-Group turn

One call advances 1,024 games. All games finish. Compare [complete replays](pallas.csv)
by the average added time across all turns that start with 1,024 active games.
[Job 9629669](portable/pallasl40dedstripe.csv) needed 2.106 ms on that measure.
A 10.53× reduction would bring that draw to 200 µs. The corresponding estimates
of 34 events and 544 visible compiler operations assume proportional costs.
Pallas code inside custom calls is invisible to those compiler counts.

## Determine which questions are actually asked

The [Codeforces bitset tutorial](https://codeforces.com/blog/entry/100910?locale=en&mobile=false)
and [AtCoder Typical 90 problem 059](https://atcoder.jp/contests/typical90/editorial/2284?lang=en)
propagate many graph queries together in a word. We can reverse the direction.
Start with the consumers of an action and mark their prerequisites. All 25
observer and hand combinations fit in one 32-bit mask. A real clue can affect
all 25. A card action needs the five self deductions and the acting hand as
seen by five observers, with one overlap. Early discard questions add the
acting observer's other four hands. The three resulting masks request 25, 9
or 13 pairs. These are upper bounds on who needs to reason about a hand.
Even fewer consumers need the final role assignment.

The experiment moves inference across the turn boundary. Once the policy
chooses, the tracker derives facts from the unchanged pre-action state.
Only after freezing the decision can it learn from the action. The public
state must still be available on every turn, including terminal and frozen
positions. This removes 14,958,592 bytes of private carry at width 1,024.
The replay of [job 9629012](portable/pallasl40carryanswers.csv) implies
805,152 to 845,136 requested pairs out of 1,356,400. Executing a masked
array expression can still cost as much as the original dense expression.
Check the kernels and the wall time separately.

## Reuse one boundary across response versions

[Differential dataflow](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/01/differentialdataflow.pdf)
distinguishes versions within iterative computations. The
[materialization maintenance algorithms of Hu, Motik and Horrocks](https://www.cs.ox.ac.uk/boris.motik/pubs/hmh18optimised-maintenance.pdf)
explain why removal can require deriving a fact again when other proofs
remain. Passing a clue response changes cursor positions or live alternatives.
The physical hands are identical in the two versions. Reuse those hands and
the original facts for unaffected observers. Recompute an affected proof even
when its final domain is unchanged. In particular, a veto can disappear before
the last support for an identity disappears.

## Change the representation of history

The [Codeforces Round 368 editorial for D](https://codeforces.com/blog/entry/46662)
shares unchanged shelves across versions. The [ABC278 D solution](https://atcoder.jp/contests/ABC278/editorial/5240?lang=en)
represents exceptions to a common reset value.
[Briggs and Torczon's sparse sets](https://www.dcs.gla.ac.uk/~pat/ads2/papers/sparseSets.pdf)
check addresses against a live prefix. Use stable card IDs, one append per actual
clue and small mutable response fields. For the five-player private representation,
two words mark up to 40 records in chronological order. A departed focus can
leave independent side evidence. A reset must still expose canonical blank
records. [Job 9629584](portable/pallasl40carryretain.csv) reduced visible work
but cost 2.205 ms on fully active turns. The next test removes the materialized
response geometry itself.

## Compose chronological rules

The [ABC261 E editorial](https://atcoder.jp/contests/abc261/editorial/4490?lang=en)
represents a per-bit transformation by its two possible outputs.
A mask update can be written as `(input & keep) | grant`. Two such updates
compose by intersecting their keep masks and applying the second function to
the first grant. [Al.Cash's Codeforces article](https://codeforces.com/blog/entry/18051/?locale=en)
explains the importance of order for noncommuting operators.
[Blelloch's parallel reduction](https://www.cs.cmu.edu/afs/cs/academic/class/15750-s09/www/Handouts/PrefixSumBlelloch.pdf)
reduces depth to logarithmic with linear work. Preserve order for later focus
overrides, cheapest proof ties, the last hearing and irreversible conflicts.
The initial tree passed 117,600 CPU output comparisons but failed GPU
lowering in job 9630225. It supplies no timing.

## Solve all copy constraints from one matching

[ICPC NERC Dominoes](https://nerc.icpc.global/archive/2022/nef-2022-tutorial.pdf#page=2)
uses alternating reachability to reason about changes to a matching.
[Codeforces Round 810](https://codeforces.com/blog/entry/105232?locale=en)
considers vertices required by maximum matchings.
[Tassa's allowed-edge algorithm](https://www.openu.ac.il/Lists/MediaServer_Documents/PersonalSites/TamirTassa/maxmatch.pdf)
finds the supported edges from a maximum matching. Hanabi adds copy counts
and a requirement to retain evidence. Use capacities to isolate tightly
constrained slots, assign available copies in parallel, repair unmatched
slots along alternating paths, then derive all supported identities and
mandatory copies from packed residual reachability. Free copies count as
escape paths. Test infeasibility, competing singleton claims, multiple copies
and changed proofs. The first implementation matched 16,384 CPU frames
across six outputs and 300 owners across 55 fields.

## Answer the existence question using two words per game

[Adamant's Fenwick bitset](https://codeforces.com/blog/entry/136180?locale=en&mobile=true)
splits a set into words, counts the members of each word and resolves local
ranks with bit operations. The [ABC258 G editorial](https://atcoder.jp/contests/abc258/editorial/4254)
uses word intersections and population counts to count common neighbors.
For a five-player discard, the candidates fit in one 20-bit color word and
one 20-bit rank word. A bit's position in its game is the population count
of occupied lower bits plus the number of candidates in earlier words.

A prefix sum across the games assigns every question in a wave a unique
address. [Merrill and Garland](https://research.nvidia.com/index.php/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back)
show how scan supports compaction. Our 1,024 counts fit in one Pallas
program. If the candidates exceed the available workers, give every
remaining game at least one slot. Each game folds its own interval of
answers, remembers incomplete evaluations and clears the visited bits.
A witness retires that game's remaining questions. At most 40 waves can
be needed, even if no game ever finds a witness. The CPU interpreter
handled all 40,960 questions in this worst case without a repeated address.
This check concerns scheduling. The full independent GPU replay decides
whether the implementation preserves the tracker.

## Separate records by the number of dependencies

[Errichto’s Codeforces tutorial](https://codeforces.com/blog/entry/96713?locale=en)
and the [ABC219 G editorial](https://atcoder.jp/contests/abc219/editorial/2664)
divide vertices by degree. The AtCoder algorithm forwards changes from a
small neighborhood immediately. It stores changes from large neighborhoods
at the source and applies them on demand. A shared card can occur in many
historical wait proofs without appearing in any active requirement.

The first cut separates records with no prerequisite from those requiring
the ordered stage calculation. Test the low 22 bits of the packed stage
words together. If they are all clear, there is no identity, role,
conditional or enabled candidate. For the five original alternatives let
A be the union of alive Plays and Saves, E the union of eligible alive
Plays and all alive Saves, and U the unretired part of A evaluated per
alternative. The six reader masks are (A, E, 0, 0, 0, A). The four
projection masks are (A, U, 0, 0). Take these unions before combining
alternative identities. A retired Play can share an identity with a live
Save. Preserve the original focus, every wait reader, side beliefs and
reservations. The CPU interpreter matched 20,800 group comparisons with
the general implementation, including mixed groups and aliased refreshes.

## Reuse a matching across a visible draw

A public clue supplies its own post-clue literal support, regardless of
the convention verdict. If both concealed hands stay fixed across a
card action, the departing card was already visible. Only the replacement
draw can reduce the available stock. Count the concealed slots that had
any support for that face. When this upper bound fits the remaining copies
and no old edge vanished, every previous assignment is still valid.
No new assignment can appear under reduced stock. Recompute the pair
whenever the certificate fails, including missing support or a new deal.

## Resolve public cards once for every observer

A [solution to Codeforces 914F](https://ddosvoid.github.io/2022/08/14/CF-914F-Substrings-in-a-String/)
keeps a bit for each original position, then aligns and intersects sets of
positions for each query. The [USACO bitset guide](https://usaco.guide/plat/bitsets)
also covers using intersections to process many candidates at once.
In a clue history the low 32 and high eight bits name original records.
Two observer queries can share a supplier decision when the focus card
has been publicly revealed. Its identity can never be narrowed again.

For each observer, intersect accepted records with the records whose
revealed identity is possible. Intersect those with the supplier permission
for that identity to get the two words of historical suppliers. Separately
record whether any public reading can write a constraint without a simple
alternative. An owner reads the remaining focuses against their own hidden
premises, then unions both results. Keep every later chronological visit
at its original ordinal. A known focus may still restrict another card.

The [admission run](portable/pallasl39admitted.csv) averaged 21,521 accepted
records per synchronized turn while all games were active. Only 4,976
focused on a card still in hand. These are counts of observer records in the
untimed post-action replay. They suggest sharing most initial permission
tests. They do not bound the number of later visits. A compact list holds
eight live records per observer. More than eight takes the original full
path. In 3,200 CPU comparisons against the full permission calculation the
two evidence words, membership count and all three initial conditions
agreed, including records at both ends of a full 40-record history.

## Which readings can consume an entire side card?

[Codeforces 165E](https://codeforces.com/problemset/problem/165/E) asks whether
a word has a disjoint partner. Here a local reading conflicts when the side
card's useful identities have no overlap with the complement of its reservation.
Every eligible reservation is either a singleton or all ranks of one colour
up to some rank. That structure lets the reader answer four queries without
creating a tensor for every pair of a reading and a card.

1. Retain only readings consistent with the original visible focus. Record
   the empty case and the case in which live readings exist but none apply.
2. Union the singleton reservations. Separately union the prefixes. In each
   colour the union of prefixes is the longest actual prefix.
3. An empty useful set always conflicts with an applicable reading. A
   singleton conflicts when its bit is reserved. For a nonempty set of a
   single colour, test whether the longest prefix covers every bit. No one
   reading can consume a set spanning more than one colour.
4. Test exceptions for completion, Trash, duplication, and excess copies
   separately. A reservation common to *all* live readings still requires
   intersection, including the veto of an unqualified reading.

The CPU comparison exercised 1,024 synthetic decisions for five observers
and checked 42 output fields, including 2,079 factual acceptances and 1,301
nonzero touch masks. This checks the algorithm independently from timing.

## When a count can replace the whole matching

The [ABC363 editorial](https://atcoder.jp/contests/abc363/editorial/10495?lang=en)
uses nested deadlines to reduce Hall's condition to counts on prefixes.
The [Potluck competition slides](https://codeforces.com/gym/105698/attachments/download/29920/day-5-potluck-slides.pdf)
state the more general matching condition.
[Zhang, Li and Zhang](https://ijcai.org/Proceedings/2018/194)
partition the value graph to limit the edges that need filtering.
Our two experiments use the particular shapes of the card domains.

* In the first, spend each forced copy and order remaining cards by the
  number of copies they could use. Peel the longest suffix where every
  card has strictly more options than its one-based rank. Reinsert those
  cards in increasing order. Each can still fit after any one additional
  copy has been reserved. Only the unpeeled cards need a matching.
* In the second, count the cards whose domains fit inside each original
  domain. If they exceed its supply, the hand is impossible. If they use
  up its supply, block the whole domain for every outside card. A mandatory
  identity's evidence comes from the cards that belong to every saturated
  set containing that identity.

The second rule suffices if every connected tight or deficient family has
a greatest domain. Otherwise take a maximal domain of greatest supply
and an overlapping, incomparable maximal neighbor. Their union would have
to fit in the number of cards whose supply is at most that of the first.
Count one extra copy per new identity as a lower bound. If a pair could
fit, use the original exact graph. Disconnected families charge disjoint
supplies, so any deficit occurs in a component and a feasible tight family
has only tight components.

The two CPU comparisons covered 98,304 and 262,144 cases respectively.
They included impossible hands, repeated identities, mandatory copies,
the card sets behind those copies and the corresponding proof words.
