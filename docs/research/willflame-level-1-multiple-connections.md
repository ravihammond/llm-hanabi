# Willflame H-Group Level 1: multiple prompts and finesses

Investigated on 2026-09-14 against the clean vendored checkout at
`0e4c0ea8188e3907f408eeb49410e64422141a77` in
`third_party/willflame-bot`. Parent repository revision:
`3bb4c47bf92b25f94ab47ef8aa5f5284f25bb1cd`.

This is a documentation and source-code investigation. Tests were inspected,
but no tests or game simulations were executed, following the repository's
rule for analysis-only work. Statements about untested combinations below
are deductions from the identified code paths.

## Answer

**Willflame Level 1 does not have a universal one-connecting-card limit.**
Its restrictions depend on connection type and on whether the bot can see
the connecting card or must infer it in its own hidden hand.

| One clue requires… | What the Level 1 code does |
| --- | --- |
| Two, three, or four ordinary prompted cards | Permits repeated prompt connections; there is no Level 1 prompt-count cap. Actual clues must still satisfy the normal identity, focus, ordering, and interpretation checks. |
| Two, three, or four new finesse cards | Explicitly blocks the second finesse in the main colour/rank interpretation searches. Longer finesse chains cannot pass those searches, whether the cards are in one hand or several; recipient fallback can nevertheless retain them. Not consistent support across players. |
| A prompt and a finesse | Inconsistently gated. Visible-card searches can construct the combination, but hidden-own-hand inference explicitly rejects important cases, including the official same-player example. It is not reliable general Level 1 support. |
| Several already established play connections | Connection length alone is not prohibited. These are distinct from newly prompted or finessed cards. |

The evidence and exceptions below matter: the second row describes the
normal search boundary, not an invariant enforced on every internal array.
The mixed-case row cannot accurately be reduced to an unconditional yes or no.

## What the names mean

The official guide places multiple prompts, multiple finesses, and
Prompt + Finesse under Level 2. A double/triple/quadruple counts two/three/four
prerequisite cards induced by one clue, excluding its focused card.
Prompt prerequisites are already clued; finesse prerequisites are blind
plays. Several finesses can belong to one player or different players.
One player supplying several cards needs several turns. The official mixed
example prompts a player's clued card, then has them blind-play their original finesse card;
the recipient waits for the second response. A replacement draw is not
the original finesse card. Triple and quadruple extend the same mechanism;
the page does not give separate worked examples for every count.
[Official Level 2 guide](https://hanabi.github.io/level-2).

The diagram sources make the distinction concrete:

| Pattern | Red stack before clue | Prerequisites | Clued focus |
| --- | --- | --- | --- |
| Double prompt | R1 | Bob's red-clued R2, then red-clued R3 | Cathy's R4 |
| Double finesse, different players | R1 | Bob's unclued R2, then Cathy's unclued R3 | Donald's R4 |
| Double finesse, same player | Empty | Bob's unclued R1, then unclued R2 | Cathy's R3 |
| Prompt + Finesse | R1 | Bob's red-clued R2, then unclued R3 | Cathy's R4 |

Sources for these four rows:
[double prompt diagram](https://raw.githubusercontent.com/hanabi/hanabi.github.io/main/docs/level-2/double-prompt.yml),
[distributed double finesse diagram](https://raw.githubusercontent.com/hanabi/hanabi.github.io/main/docs/level-2/double-finesse-1.yml),
[same-player double finesse diagram](https://raw.githubusercontent.com/hanabi/hanabi.github.io/main/docs/level-2/double-finesse-2.yml),
[mixed diagram](https://raw.githubusercontent.com/hanabi/hanabi.github.io/main/docs/level-2/prompt-finesse.yml).

## Why multiple prompts are permitted

The main colour search starts at the next unplayed rank and repeatedly
looks for connections. After accepting one, it advances the hypothetical
stack and searches again. Its Level 1 count check increments only for
`type === 'finesse'`. The rank search also counts only finesse connections.
Neither introduces a prompt counter or a maximum total chain length of one.
See [focus-possible.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/focus-possible.js),
lines 117–172 and 286–353.

Each successive prompt search excludes the cards already connected, allowing
another eligible previously clued card in the same hand to supply the next
rank. See [h-player.js](../../third_party/willflame-bot/src/conventions/h-player.js),
`find_prompt`, lines 154–172.

This also extends to ordinary hidden-own-hand prompt inference. Its rank
loop can call `own_prompt` repeatedly, and that helper rejects a previous
**finesse**, not a previous prompt. Thus P→P, P→P→P, and P→P→P→P are not
disabled just because `level === 1`.
See [own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js),
lines 34–54 and 241–309.

This is support in the algorithm, not a claim that every invented
four-prompt clue is valid or tested. Required cards, eligible prior clues,
rank bounds, focus/save rules, alternative interpretations, and game timing
still matter. Already known or playable cards can instead be classified
`known` or `playable`; observing four prerequisite plays does not establish
that the bot represented four new prompts.
See [connecting-cards.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connecting-cards.js),
`find_known_connecting` and lines 342–356.

## Exactly where multiple finesses are blocked

The colour search contains:

```js
finesses++;
if (game.level === 1 && finesses === 2) {
    // Reject extending this search through a second finesse.
    break;
}
```

The rank search counts finesse entries in each returned connection and makes
the same check. Both stop before adding the second finesse to the accepted
chain. No test of the reacting player's identity makes an exception for
different seats. See
[focus-possible.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/focus-possible.js),
lines 145–150 and 324–328. The comment in the excerpt is explanatory.

There are additional restrictions. Ordinary visible-card finesse discovery
at Level 1 requires its player to sit between the giver and recipient in
turn order. Hidden-own-hand finesse inference rejects a finesse after any
previous prerequisite. See
[connecting-cards.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connecting-cards.js),
lines 273–280, and
[own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js),
lines 450–454.

**Qualification:** the own-hand fallback loop does not itself enforce a
global finesse count. It first accepts visible connections returned by
`find_connecting`, before reaching its own-hand checks. Some observer/fallback
paths can therefore construct arrays that the main search would refuse.
This includes ordinary recipient fallback, not just unusual internal calls.
For example, when A clues C's R3 with an empty red stack and B has unclued
R1/R2 in finesse order, C's main search stops at its second finesse. But
C's focus is hidden: its ordinary `ActualCard.matches` check is false, so
the interpreter can enter fallback and reconstruct both visible B cards
for the R3 possibility. The fallback has no total finesse-count check.
A sees the actual R3 and cannot justify it through the main search; B must
infer two own-hand finesse cards and encounters the own-hand rejection.
This is a static control-flow example, not an executed game trace.

That is an implementation inconsistency, not evidence of dependable
double/triple/quadruple-finesse play at Level 1. In particular, the fact that
a recipient can retain the interpretation does not mean the giver will
choose it or the reacting bot will complete it.
See [own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js),
lines 71–79, 223–224, and 251–285;
[interpret-clue.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/interpret-clue.js),
lines 685–741 and 792–815;
[Card.js](../../third_party/willflame-bot/src/basics/Card.js), lines 92–96;
and [connection-helper.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connection-helper.js),
lines 475–516.

## Why Prompt + Finesse is inconsistent

Use P for a new prompt, F for a new finesse, and K for an established
connection. Two different mechanisms are involved:

| Search mechanism | Level 1 check |
| --- | --- |
| Visible-card main colour/rank search | Counts F only. P→F or F→P contains one F, so this particular gate permits it. |
| Infer a prompt in the bot's own hidden hand | `finesses >= 1` rejects it if any earlier connector was F. |
| Infer a finesse in the bot's own hidden hand | `connected.length > 1` rejects it if any prerequisite was already added. `connected` starts with the focus, so its initial length is one. |
| Infer a connection in the alternate `ignorePlayer` hand | Additional Level 1 checks reject prompts after F and reject its finesse branch with `connected.length >= 1`. |

Sources: [focus-possible.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/focus-possible.js),
lines 145–150 and 324–328;
[own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js),
lines 34–38, 157–176, 241–242, and 450–454.

In the official same-player example, Alice and Cathy can see Bob's two
cards and can construct P(R2)→F(R3). Bob must infer both cards in his hidden
hand. Once his solver adds P(R2), it refuses the subsequent own F(R3).
Consequently, those perspectives do not have consistent Level 1 support
for the requested chain. This traces construction of the interpretation;
it does not claim a particular observed misplay or discard.

Distributing the cards does not provide a general escape. In P(Bob)→F(Cathy),
Cathy's own finesse follows an earlier connector and meets the rejection.
In F(Bob)→P(Cathy), Cathy's own prompt follows a finesse and meets the other
rejection. Other perspectives can still build the visible portions. Already
established cards or other inference routes can change which branch is used,
so these checks should not be described as an unconditional ban on every
internal mixed array. The same reasoning applies to longer mixed chains.
See [own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js),
`connect`, `own_prompt`, and `find_self_finesse`.

The own-finesse check is broader than its log message suggests: K→own F is
also rejected by this branch, even though it contains just one newly
finessed card. Conversely, repeated P connections contain no F and do not
trigger either of these mixed-chain checks. This is why replacing the code's
behavior with a single rule about total connection count would be inaccurate.

Setting Level 2 disables these particular `level === 1` restrictions. That
does not enable every advanced prompt/finesse variation: hidden/layered
connections have separate higher-level gates. See
[own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js),
lines 37–46 and 430–454, and
[connecting-cards.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connecting-cards.js),
lines 225 and 284.

## Giving a clue and resolving it are separate questions

Clue evaluation simulates the interpreter, checks the resulting focus and
other affected cards, and evaluates safety/value. Its simulation retains
the current bot viewpoint; it does not rerun hidden-hand inference as every
reacting player. Therefore, finding a mixed chain from the giver's visible
view is insufficient to show that all Level 1 bots will respond correctly.
There is no blanket mixed-chain or prompt-count check in the clue evaluator.
See [determine-clue.js](../../third_party/willflame-bot/src/conventions/h-group/clue-finder/determine-clue.js),
lines 31–119 and 127–177, and
[Game.js](../../third_party/willflame-bot/src/basics/Game.js), lines 457–471.

Once accepted, connections are stored as arrays with a cursor. Resolution can
advance to the next surviving prerequisite and carry the remaining suffix
forward. That machinery is not limited to one connector at Level 1.
Representability of a long chain therefore does not establish that its
initial interpretation was valid from every player's perspective.
See [interpret-clue.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/interpret-clue.js),
lines 149–167, and
[update-wcs.js](../../third_party/willflame-bot/src/conventions/h-group/update-wcs.js),
lines 322–363.

## Implications for your local convention specification

Your local Level 1 guide and Willflame's `level: 1` should be compared
explicitly. The upstream teaching level is not a complete description of
the implementation's feature gates.

- **One focus is not one prerequisite.**
  [single-card-focus.md](../h-group/single-card-focus.md), lines 3–9, limits
  the focused card, not the length of its connecting chain.
- **Your guide already illustrates two prompted ranks.**
  [figure-layout.md](../h-group/figure-layout.md), lines 423–444, shows
  R2 as the current Prompt and R3 as a waiting Prompt before the same
  player's R4 focus. The figure lacks the pre-clue history needed to prove
  both obligations were newly introduced by this clue; it does not by
  itself settle a per-clue limit on new prompts.
- **Several candidate plays can still seek one identity.**
  [prompt.md](../h-group/prompt.md), lines 111–146, describes playing
  different-suit rank-3 candidates while seeking R3. That differs from
  establishing two successive ranks such as R2 and R3. Do not use it as
  evidence of the particular multi-rank convention examined here.
- **Established play dependencies are separate.**
  [delayed-play-clues.md](../h-group/delayed-play-clues.md), lines 3–6,
  distinguishes an already established play from a newly created Prompt.
  Likewise, separate clues creating separate finesse obligations are not
  one clue creating a double finesse.

For a faithful comparison, record the ordered connection types, each card's
owner, and the observing player. A single `maximum_connectors = 1` rule
does not reproduce Willflame Level 1. A clean intended Level 1 specification
would also need an explicit decision about mixed chains; Willflame's
inconsistent paths cannot supply one unambiguous rule.

## Evidence scope

The documentation subagent read all 17 files in `docs/h-group`, starting
with `overview.md`, including examples and solutions. It also read the
complete upstream Level 2 page and the four relevant diagram sources.
The code-reading subagent and its supporting reader covered all 72 source
files and all 49 test/helper files, plus root scripts, configuration, CI,
and README material. Generated dependency-lock metadata is not part of
that source-code reading claim. The implementation investigation traced
interpretation, own-hand fallback, clue generation, connection assignment,
waiting resolution, and action selection; the parent independently checked
the decisive gates and their callers.

Existing tests provide useful adjacent evidence, but do not prove every row
of the support table:

- [Level 1 play-clue tests](../../third_party/willflame-bot/test/h-group/level-1/play-clues.js),
  lines 235–258, assert a prompted G3 inference and playability in a longer
  connection. This is not a complete dedicated double/triple/quadruple-prompt
  sequence test.
- [Level 2 tests](../../third_party/willflame-bot/test/h-group/level-2.js),
  lines 286–306, assert that a clue using two finesses is available;
  lines 674–691 assert a waiting interpretation requiring two finesse cards
  in one hand. They use a minimum level of two, so they cannot establish
  Level 1 support.

A smallest relevant existing check, proposed but not run, is:

```sh
cd third_party/willflame-bot
HANABI_LEVEL=1 node --experimental-strip-types --test --test-name-pattern 'understands a play/prompt with bad touch' test/h-group/level-1/play-clues.js
```

That command covers only the adjacent prompt behavior described above.
Dedicated 2/3/4-card cases with all player viewpoints would be needed to
turn the broader source deductions into runtime regression evidence.

Runtime claims are deliberately limited: this report identifies source
capabilities and explicit restrictions, and does not report newly passing
tests. Any future reproduction should pin `level: { min: 1, max: 1 }` and
check giver, recipient, and each reacting player separately. The existing
test helper otherwise allows `HANABI_LEVEL` to select a higher level within
the supplied bounds. See
[test-utils.js](../../third_party/willflame-bot/test/test-utils.js),
lines 64 and 90–98.
