# HSM profiler Preset Game data

Preset Game data is trusted committed input to Selected Rollout Timing. The
asset identified as `willflame_hgroup_level1_5p_v1` contains only ten ordered
Canonical Action ID sequences. Review and commit establish trust in the same
way as source code and configuration.

The asset order establishes Game Indexes `0..9`. Run Seed zero and the
JAXMARL Seed Contract derive Game Seeds `0..9`; the corpus identity and each
Game Index derive case identity. The asset does not duplicate those values,
game count, action counts, Seeded Initial Layouts, or terminal results.

## Installed lifecycle

The installed loader accepts the requested game count, decodes the committed
sequence collection, and materializes only that ordered prefix. Selected
Rollout Timing follows one direct lifecycle:

**load → prepare → lower → compile → execute**

Preparation direct-resets each derived Game Seed and initializes Game
Authority plus `CanonicalReplay`. During execution, every selected action is
checked for authority legality and Replay Boundary chronology, classified with
`evaluate_selected_action` before transition when HSM is enabled, recorded in
the canonical archive, and advanced through both state owners. Terminal
actions are recorded before completed lanes freeze.

Terminal facts and completion state come from actual Game Authority and
`CanonicalReplay` execution. The report derives action counts, scores,
fireworks, tokens, remaining deck state, terminal causes, authority turns, and
Canonical Transition counts from that requested run.

## Offline authoring

Corpus generation and publication belong to offline authoring tooling under
`scripts/`, outside the installed profiler package. Generation uses offline
five-player native self-play with the pinned Willflame bot, resolves each Game
Seed through the real JAXMARL authority, and removes exactly one final
Willflame END marker. It converts natural actions to Canonical Action IDs and
replays them through the real Game Authority and `CanonicalReplay` transition
path while producing a candidate.

The authoring tool projects the ten ordered candidates to action sequences and
publishes the reviewed bytes by atomic replacement. It does not call a shared
production verifier. Regeneration is a deliberate offline maintenance action;
ordinary installed execution reads only the requested committed prefix.
