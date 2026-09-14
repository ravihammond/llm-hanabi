# Prompt candidates versus multiple prompted ranks

Source investigation on 2026-09-14 against Willflame commit
`0e4c0ea8188e3907f408eeb49410e64422141a77`. No tests or game simulations ran.
This clarifies [the earlier report](willflame-level-1-multiple-connections.md).

## The two patterns

**Yes, the local Level 1 guide explicitly says to continue trying eligible
previously clued cards left-to-right after a successful wrong-identity play.**
Its example plays B3, then G3, then R3 before the recipient plays R4.
Only R3 is the missing red prerequisite. B3 and G3 are extra successful plays
while locating that one identity. See [prompt.md](../h-group/prompt.md),
lines 111–146. The same rule appears in the
[official beginner Prompt guide](https://hanabi.github.io/beginner/prompt),
which the official Level 1 page references.

**The Level 2 double prompt introduces two distinct required prompted
identities with one clue.** Its example starts with R1 played and clues R4;
two previously held red cards become R2 and R3, and both must play. Triple
and quadruple extend the number of required prompted connectors. They are
different from trying several candidates for one required identity.
[Official multiple prompts](https://hanabi.github.io/level-2#the-double-prompt--triple-prompt--quadruple-prompt).

| Pattern | Initial red stack | Focus | Plays before focus | Newly prompted red prerequisites |
| --- | --- | --- | --- | --- |
| Basic candidate search | R2 | R4 | B3, G3, R3 | One: R3 |
| Double prompt | R1 | R4 | R2, R3 | Two |
| Triple prompt, illustrative extension | Empty | R4 | R1, R2, R3 | Three |
| Quadruple prompt, illustrative extension | Empty | R5 | R1, R2, R3, R4 | Four |

The first row assumes blue and green stacks permit those plays. All rows
assume valid clue focus and eligible prior information; these are not complete
game fixtures. The last two rows illustrate the definition rather than
reproduce separate upstream examples. The count excludes the focus.

In a same-hand sequence, eligible cards must be in the required left-to-right
order, not necessarily adjacent. Willflame can also find successive ranks
in different hands. All required cards must already be present and accounted
for; these conventions do not rely on future lucky draws. See
[h-player.js](../../third_party/willflame-bot/src/conventions/h-player.js),
lines 154–172;
[connecting-cards.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connecting-cards.js),
lines 397–453; and
[delayed-play-clues.md](../h-group/delayed-play-clues.md), line 13.

## A one-away-from-the-current-stack limit would be wrong

The user's R4 example with R2 played is a basic prompt for one R3.
However, a Level 1 delayed clue can span several unplayed ranks whose plays
were already established. The local guide explicitly permits Y4 when Y1 is
on the stack and Y2/Y3 already carry Play/Delayed Play meanings. Two cards
must play, but the later clue introduces no new Prompts on them. See
[delayed-play-clues.md](../h-group/delayed-play-clues.md), lines 200–232.

The guide also allows established plays and new Prompts in one connection.
An established R2 followed by one newly prompted R3 before R4 therefore
does not become a new double prompt simply because two red ranks are unplayed.
See [delayed-play-clues.md](../h-group/delayed-play-clues.md), lines 3–6,
and [prompt.md](../h-group/prompt.md), lines 38–40.

Distinguish three quantities: missing ranks, newly prompted prerequisite
identities, and candidate cards tried for one such identity. Number of turns
and raw rank gap do not determine the prompt's level.

## The local guide leaves the exact level boundary underspecified

The candidate-retry paragraph does not by itself authorize Level 2
double/triple/quadruple prompts. Conversely, the complete local guide does
not state a maximum of one newly prompted identity per clue.

One figure has R1 on the stack, newly clued R4 as focus, R2 marked Prompt
Current, and R3 marked Prompt Waiting. That depicts two prompted rank
prerequisites, not several candidates for one rank. However, its missing
pre-clue history means it does not prove both obligations were first created
by the R4 clue. See [figure-layout.md](../h-group/figure-layout.md),
lines 423–444. There is no explicit general triple/quadruple-prompt rule.

For strict upstream Level 1 scope, the appropriate implementation decision
is to retain candidate retries and established delayed connections while
excluding clues that newly introduce two or more distinct prompted
prerequisites. This is a scope recommendation aligned with the upstream
teaching categories, not a numeric rule quoted from the local guide.

## Willflame's Level 1 setting does not reproduce that boundary

**Ordinary repeated matching prompts are enabled at Level 1.**
The matching-card branch returns `type: 'prompt'` without a level gate;
the main searches advance the hypothetical stack and seek the next rank.
Their Level 1 count checks count finesses, not prompts. Own-hand prompts
likewise reject preceding finesses rather than preceding prompts. This is
the basis of the earlier positive finding for genuine multi-rank prompts,
not merely for candidate retries. See
[connecting-cards.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connecting-cards.js),
lines 214–222;
[focus-possible.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/focus-possible.js),
lines 119–171 and 286–353; and
[own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js),
lines 34–54 and 241–309.

**Successful wrong-identity prompt layers use a different, Level 5 branch.**
When its first eligible visible prompt card is another identity but can play,
the unknown-prompt search accepts it as `hidden` only at
`INTERMEDIATE_FINESSES = 5`; below that level it returns `terminate`.
The hidden-connection loop then continues seeking the same original identity.
See [connecting-cards.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connecting-cards.js),
lines 224–234 and 424–431, and
[h-constants.js](../../third_party/willflame-bot/src/conventions/h-group/h-constants.js), line 5.

Rewinding a wrong own-card play does not supply unrestricted Level 1 retries:
the replay identifies the revealed card, but `own_prompt` rejects a rewound
different-suit playable layer below Level 5. Waiting resolution also removes
connections contradicted by the played identity. See
[interpret-play.js](../../third_party/willflame-bot/src/conventions/h-group/interpret-play.js), lines 64–75;
[own-finesses.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/own-finesses.js), lines 44–46;
[update-turn.js](../../third_party/willflame-bot/src/conventions/h-group/update-turn.js), lines 24–40 and 58–61.

Already-known/playable cards can instead use another connection path,
including linked `playable` cards. Thus the finding concerns the hidden
candidate-search mechanism; it does not make every physically similar
B3/G3/R3 sequence impossible at Level 1. See
[connecting-cards.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/connecting-cards.js), lines 32–145.

## The current local HSM stores both kinds of progress separately

`ConnectionPlan` has prerequisite stages, each with its own candidate list.
`prerequisite_identities` computes missing same-suit ranks; the planner can
assign Prompt at multiple stages, without a one-new-Prompt-count gate.
`MAX_PREREQUISITES` is four. See
[connection_semantics.py](../../src/obl/obl_train/conventions/h_group/connection_semantics.py),
lines 28–60, 552–582, and 619–755, and
[hsm_types.py](../../src/obl/obl_train/conventions/h_group/hsm_types.py), line 27.

Separately, `_candidate_progress` advances the candidate index after a
successful wrong-identity Prompt while retaining that stage's required
identity. It does not count the wrong card as satisfying a different missing
rank. See
[relationship_lifecycle.py](../../src/obl/obl_train/conventions/h_group/relationship_lifecycle.py), lines 100–160.

These are source-structure findings, not a claim that every combination passes
all observer, clue-validity, and route-consistency checks. They identify
where a strict scope rule differs from a candidate-count or storage limit.
No implementation changes were made.

## Reading and validation scope

A documentation subagent reread all 17 local guide files in the overview's
stated order, beginning with `overview.md`, including examples and solutions.
The parent compared the official Level 1, Level 2, and beginner Prompt pages,
rechecked the relevant Willflame source, and inspected the local HSM's
prerequisite/candidate machinery. A code subagent independently checked
Willflame's matching, hidden-layer, rewind, and waiting paths.

The prior investigation covered all vendored source/test files; this follow-up
reread the paths relevant to the new distinction. Source deductions were not
converted into runtime claims: no tests, simulations, or JAX execution occurred.
