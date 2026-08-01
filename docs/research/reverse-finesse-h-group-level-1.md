# Reverse Finesse at H-Group Level 1

## Conclusion

Under the official H-Group convention documentation, a **Reverse Finesse is not a
Level-1 convention**. It is introduced at **Level 2**. The official learning-path
rule says that a table should use only conventions at its declared level, and its
level table assigns ordinary Finesses to Level 1 while assigning Reverse Finesses
to Level 2. Therefore, a bot that faithfully implements official H-Group Level 1
should neither give nor interpret Reverse Finesses.

This conclusion is about the official convention levels. The official docs contain
no reference to `WillFlame`, `Willflame`, or `Will Flame`, so they do not by
themselves prove which convention set a Willflame Bot actually uses. That second
question requires bot source/configuration evidence.

## Primary-source evidence

The research snapshot is the official `hanabi/hanabi.github.io` repository at
commit [`d1f3543`](https://github.com/hanabi/hanabi.github.io/commit/d1f3543095c0815481dd5750e1a532846af17790)
(2026-07-19).

1. The learning path says players declare a level and everyone should "stick to
   using only conventions at that level". It then assigns ordinary Finesses to
   Level 1 and Reverse Finesses to Level 2. See
   [`docs/learning-path.mdx`, "Intro" and "Level Summary", lines 11-28](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/learning-path.mdx#L11-L28).

2. The Level-2 chapter says its strategies come after Level-1 practice and warns
   Level-1 players not to continue into the extra moves yet. See
   [`docs/level-2.mdx`, introduction, lines 13-14](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-2.mdx#L13-L14).

3. Level 1 defines an ordinary Finesse and says the finessed player should
   blind-play immediately. See
   [`docs/level-1.mdx`, "The Finesse", lines 128-139](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-1.mdx#L128-L139).
   The beginner guide likewise shows the normal sequence as clue, immediate
   blind-play, then clued-card play, and explains Finesse urgency. See
   [`docs/beginner/finesse.mdx`, lines 11-24 and 34-38](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/beginner/finesse.mdx#L11-L38).

4. Level 2 defines the Reverse Finesse by turn order:

   - ordinary: clue -> blind-play -> clued-card plays;
   - reverse: clue -> clued player takes an unrelated action -> blind-play ->
     clued-card plays.

   The clue recipient must inspect other players' Finesse Positions, defer the
   clued card for at least one round if a connecting playable card is visible,
   and wait to see whether that player blind-plays. See
   [`docs/level-2.mdx`, "The Reverse Finesse", lines 75-97](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-2.mdx#L75-L97).

5. The official Level-2 example is substantively the same as the user's example:
   on turn one, Alice clues Bob's red 2; Bob acts next, sees Cathy's red 1 in
   Finesse Position, waits by discarding, and Cathy blind-plays the red 1. If
   Cathy instead takes an unrelated action, Bob concludes his clued card is the
   red 1. See
   [`docs/level-2.mdx`, lines 83-97](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-2.mdx#L83-L97).

## Terminology boundary

The user's concrete blue-2/blue-1 scenario is an official **Reverse Finesse**.
However, "giving finesses out of order" can also sound like the distinct
**Out-of-Order Finesse**, a Level-20 technique where a color clue focuses the
wrong card and a later Fix Clue is required. The docs even combine the two in an
"Out-of-Order Reverse Finesse" example, showing that they are independent
properties. See
[`docs/level-20.mdx`, "The Out-of-Order Finesse", lines 54-89](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-20.mdx#L54-L89).

## Later-level and variant qualifications

None of these qualifications move ordinary Reverse Finesses into Level 1:

- Level 3 uses the now-learned Reverse Finesse possibility when locking in a
  card's identity; this is consistent with it having been introduced at Level 2.
  See [`docs/level-3.mdx`, lines 194-200](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-3.mdx#L194-L200).
- Level 5 adds Reverse Layered Finesses and a broader requirement to wait when a
  Prompt or Reverse Finesse remains possible. See
  [`docs/level-5.mdx`, lines 56-70](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-5.mdx#L56-L70)
  and [lines 147-154](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-5.mdx#L147-L154).
- Level 10 applies the Reverse Finesse inside Certain-Finesse reasoning and uses
  the history of missed Reverse-Finesse opportunities to disambiguate identity.
  See [`docs/level-10.mdx`, lines 97-112](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-10.mdx#L97-L112)
  and [lines 131-145](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-10.mdx#L131-L145).
- Level 11 says a player can rule out a Reverse Finesse when no other hand has a
  connecting card. See
  [`docs/level-11.mdx`, lines 227-244](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-11.mdx#L227-L244).
- Level 14 says Trash Push Prompts/Finesses cannot be reverse. It separately
  introduces the Reverse Trash Finesse, constrains it to a potential Gentleman's
  Discard, prohibits using it to blind-play a matching critical card, and turns
  it off near the end-game. See
  [`docs/level-14.mdx`, lines 58-62](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-14.mdx#L58-L62)
  and [lines 92-124](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-14.mdx#L92-L124).
- Level 15 resolves a Reverse-Finesse-versus-Double-Bluff ambiguity in favor of
  the truthful Reverse Finesse under Bob's Truth Principle. See
  [`docs/level-15.mdx`, lines 106-118](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-15.mdx#L106-L118).
- Level 18 adds the Reverse Elimination Finesse, which targets the oldest
  elimination-noted card instead of normal Finesse Position. See
  [`docs/level-18.mdx`, lines 150-174](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-18.mdx#L150-L174).
- Level 19 says a 5 Pull may not initiate a Reverse Finesse, but a 5 Pull Double
  Finesse can have a Reverse Finesse component. See
  [`docs/level-19.mdx`, lines 85-104](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-19.mdx#L85-L104).
- Level 20's Out-of-Order Finesse can independently also be reverse, and the
  chapter gives a precedence rule for 5 Color Ejections. See
  [`docs/level-20.mdx`, lines 72-93](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-20.mdx#L72-L93).
- Level 23 introduces the Hesitation Blind-Play, which can react to someone
  visibly waiting for a Prompt or Reverse Finesse, with several stated ambiguity
  restrictions. See
  [`docs/level-23.mdx`, lines 84-110](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/level-23.mdx#L84-L110).
- In Cow & Pig, a first-turn Reverse Finesse may not use a rank clue. See
  [`docs/variant-specific/cow-pig.mdx`, lines 5-14](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/variant-specific/cow-pig.mdx#L5-L14).
- In Color Blind variants, every color clue must be treated as a potential
  Reverse Finesse. See
  [`docs/variant-specific/color-blind.mdx`, lines 7-18](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/variant-specific/color-blind.mdx#L7-L18).
- In Pink & Omni majority variants, Positional Clues may be Reverse Finesses. See
  [`docs/variant-specific/pink-omni.mdx`, lines 5-11](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/variant-specific/pink-omni.mdx#L5-L11).
- Null mentions an Unnecessary Reverse Trash Finesse as one possible multi-card
  save, but supplies no override to the base Reverse-Finesse level. See
  [`docs/variant-specific/null.mdx`, lines 75-90](https://github.com/hanabi/hanabi.github.io/blob/d1f3543095c0815481dd5750e1a532846af17790/docs/variant-specific/null.mdx#L75-L90).
- The Reversed-suit page uses "reversed" for stack direction and does not change
  the Reverse-Finesse level.

## Completeness audit

The audit enumerated all **211 Markdown/MDX files** under `docs/` and searched
their complete contents case-insensitively for `finesse`, `reverse`, level
references, `out-of-order`, and Willflame spellings. It also searched all **695
files** under `docs/`, including the YAML examples. Every term-matching
Markdown/MDX page was checked in full, with special attention to every page
containing Reverse Finesse language and every main level chapter. Results:

- 211 Markdown/MDX files: 37 at `docs/` root, 69 under `docs/beginner/`, 45 under
  `docs/challenge-questions/`, 7 under `docs/examples/`, 13 under `docs/extras/`,
  and 40 under `docs/variant-specific/`.
- 29 files anywhere under `docs/` contain Reverse-Finesse language.
- 0 files anywhere under `docs/` contain a Willflame spelling.
- `docs/level-1.mdx` and all `docs/beginner/**/*.mdx` contain no occurrence of
  `reverse`.

The Markdown/MDX inventory checked was:

- Root: `about.mdx`, `beginner.mdx`, `challenge-questions.mdx`,
  `convention-attribution.mdx`, `example-images.mdx`, `extras.mdx`,
  `glossary.mdx`, `how-to-join.mdx`, `learning-path.mdx`, `level-1.mdx` through
  `level-25.mdx`, `reference.mdx`, `summary.mdx`, and `variant-specific.mdx`.
- Beginner: every `.mdx` file under `docs/beginner/`, covering all guide pages
  and every question page (69 files).
- Challenge questions: every `.mdx` file under `docs/challenge-questions/`,
  covering all index and question pages for Levels 2-8 (45 files).
- Examples: `5-pull-double-finesse.mdx`, `pestilent-double-bluff.mdx`,
  `purge-bluff.mdx`, `rank-choice-ejection.mdx`, `self-color-bluffs.mdx`,
  `surreptitious-finesse.mdx`, and `unnecessary.mdx`.
- Extras: `charms.mdx`, `chop-moves.mdx`, `discards-misplays.mdx`,
  `discharges.mdx`, `ejection-extensions.mdx`, `ejections.mdx`, `fix-clues.mdx`,
  `miscellaneous.mdx`, `play-clues.mdx`, `pushes-pulls.mdx`, `save-clues.mdx`,
  `special-bluffs.mdx`, and `special-finesses.mdx`.
- Variant-specific: every `.mdx` file under `docs/variant-specific/`, namely
  `3-suits.mdx`, `black-rainbow.mdx`, `black.mdx`, `brown.mdx`,
  `chimneys-funnels.mdx`, `clue-starved.mdx`, `color-blind.mdx`, `cow-pig.mdx`,
  `critical-fours.mdx`, `dark-omni-gray-pink.mdx`, `dark-pink.mdx`,
  `dark-prism.mdx`, `dark-rainbow.mdx`, `dual-color-3-suits.mdx`,
  `dual-color-6-suits.mdx`, `dual-color.mdx`, `duck.mdx`,
  `extremely-ambiguous.mdx`, `gray.mdx`, `light-pink.mdx`,
  `muddy-rainbow-cocoa-rainbow.mdx`, `no-positive-clues.mdx`, `null.mdx`,
  `number-blind.mdx`, `odds-and-evens.mdx`, `omni.mdx`, `orange.mdx`,
  `pink-omni.mdx`, `pink.mdx`, `prism.mdx`, `rainbow-muddy-rainbow.mdx`,
  `rainbow.mdx`, `reversed.mdx`, `special-fives.mdx`, `special-ones.mdx`,
  `sudoku.mdx`, `throw-it-in-a-hole.mdx`, `totally-blind.mdx`,
  `up-or-down.mdx`, and `white.mdx`.

The grouped inventory above enumerates every checked Markdown/MDX file while
keeping the question-heavy beginner and challenge directories readable; their
individual paths were generated from the snapshot and checked without exclusions.
