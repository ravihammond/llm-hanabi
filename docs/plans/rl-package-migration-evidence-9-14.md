# Verified RL migration evidence: Tickets 9–14

## Ticket 9 preparation

Ticket 8 was committed as 28396ac before Ticket 9 began. Fresh ticket9_live
and ticket9_willflame agents own their respective source and affected tests.
Root owns the Live adapter test relocation, resource audit, and serialized
validation. A third fresh audit-agent spawn was unavailable under the current
thread limit, so root performs that independent work directly. No earlier-ticket
agent is reused. Ticket 9 criteria are verified individually below.

Ticket 9 criterion 1: the committed-checkpoint Live adapter test passed after
relocation to tests/hanabi_live/test_obl_model_adapter.py. All twelve expanded
adapter/direct-inference cases passed in the same focused pytest process.
Nine Live cases now live with the adapter; two direct evaluation cases remain
with RL. Three original shared fixture helpers have one owner in
tests/checkpoint_test_support.py. The external proof preserves all sixteen
top-level definitions and their executable bodies, nested fakes, assertions,
and parameterization; all eleven original named tests remain. Evidence:
/tmp/ticket9-adapter-tests.log and /tmp/ticket9_verify_adapter_split.py.

Ticket 9 criterion 2: forty configuration/pregame cases and twenty-four CLI,
preset, layout, action-codec, and protocol-payload cases passed. The exact
Live module reconstruction passes against both revisions after nine phase
extractions and only established helper-owner import substitutions. Pregame
bridge construction stays outside cleanup ownership, failure artifacts retain
the current game context, and bridge shutdown remains in the enclosing finally.
Evidence: /tmp/ticket9-live-config-pregame-tests.log,
/tmp/ticket9-live-consumer-tests.log, and /tmp/ticket9_verify_live.py.

Ticket 9 criterion 5: complete executable module comparisons preserve
algorithm-specific class identifiers, including OblModelPathAdapter and
OblModelAdapterError, and checkpoint-name/path expressions. Shared helper
imports change ownership only; no algorithm identifier or saved model was
renamed. The resource audit preserves the original checkpoint filenames and
bytes. Both Live and Willflame structural proofs were rerun by root.

Ticket 9 criterion 3: twenty-seven focused Willflame bridge/evaluation cases
passed. The existing native-bot parity case then passed for both bot seats,
checking every requested action against the native action trace and matching
the final fireworks score. The existing real-loop smoke case completed its
three games and verified aggregation, persisted results, and adapter cleanup.
Both real-toolchain cases ran with the available local Node 25.2.1 toolchain;
neither was skipped. Existing jax.tree_map deprecation warnings remain; no
compatibility or algorithm change was made. Evidence:
/tmp/ticket9-willflame-focused-tests.log and /tmp/ticket9-willflame-real-tests.log.

Ticket 9 criterion 4: the nine adapter integration cases now reside in
tests/hanabi_live/test_obl_model_adapter.py. All existing Live tests remain
under that consumer root. Willflame's twenty-three evaluation scenarios remain
under tests/willflame_interface, split into smoke, results, lifecycle, actions,
and policy modules. Shared checkpoint fixture construction has one neutral
test-support owner; no Live or interface test was moved into the RL package.

Ticket 9 criterion 9: source diff inspection confirms no changes to profiler
integration, HSM, verifier, capture-destination safeguards, or approved games.
Validation used local adapter/evaluation workflows only; no capture command or
approval regeneration ran. Approved data is included in the retained-resource
hash audit and remains byte-identical.

Ticket 9 criterion 7: root and independent static reviews preserve numerical
expressions and update order across both consumers. Willflame keeps every
policy-state tick, including bot turns, followed by the same action conversion,
environment step, notification, hand-order update, and mask refresh. Public
seed scheduling, runtime key splitting, float32 aggregation, array expressions,
dataclass/JSON shape, and checkpoint interfaces remain unchanged. Supplemental
binding analysis checks all 36 Willflame extractions and split-test preludes;
no lost live-out or closure binding was found. No arithmetic normalization or
algorithmic optimization is used by the proof or implementation. Evidence:
/tmp/ticket9-willflame-independent-review.md and
/tmp/ticket9_willflame_static_audit.py, alongside the passing behavioral cases.

Ticket 9 criterion 8: the independent inventory preserves 1,271 named tests,
5,148 assertions, signatures, decorators, and pytest marks across 194 files.
All 135 retained resources match both revisions byte-for-byte. Root reviewed
/tmp/ticket9-resource-test-review.md and reran both extraction proofs.

Ticket 9 criterion 6: complete changed-size check against the fixed revision
passed for 141 final-tree files. All 320 affected callables have docstrings,
argument documentation where applicable, and narrative comments; final scoped
diff whitespace check passes. Independent source review and root reconstruction
proofs confirm the last documentation edits did not change executable behavior.
Historical evidence was archived without changing any master checklist state.

Ticket 9 criterion 10: the uncontended exact benchmark completed 54 actions,
score 20, terminal, with arithmetic mean 20.079 ms and persistent state 5,046 B.
Rollout selected temporaries measured 650,952 B. The subsequent sole explicit
compilation-memory test passed both original cases: selected 677,048 B and
catalogue 520,040 B, persistent state 5,046 B each. Catalogue measurement was
separate from rollout timing. Both processes exited zero; all Ticket 9 agents
are complete. Report: /tmp/ticket9-final-performance-review.md.

Ticket 9 complete: all ten criteria verified; 105 focused runtime cases passed.

## Ticket 10 namespace migration

Ticket 9 committed as d8865a8 before this ticket began. Fresh agents
ticket10_namespace_audit and ticket10_resource_audit own independent source,
test, and preservation work; no earlier-ticket agent is reused. A third fresh
agent was unavailable under the thread limit, so root owns protected source,
consumer wiring, runtime validation, and independent proof review.

An explicit 374-file tracked-file manifest moves retained source and tests to
src/rl and tests/rl. The 183 excluded files remain in place, including AH2AC2,
slow HSM, approved data, and recorded manual games. Generated outputs and saved
source snapshots are excluded because the move enumerates tracked files only.
Existing read protections were extended to every intermediate verifier source
and test location before moving those files. Entry points now select rl; uv sync
succeeded without changing the lockfile.

Criteria 4 and 5: all six generated output/snapshot files retain their original
hashes, and the sole approved game remains byte-identical at its original path.
No parent directory was moved; only enumerated files were moved individually.
Criterion 8: all 135 retained resource hashes remain unchanged; the audit also
confirms every excluded original remains present and unchanged. Evidence:
/tmp/ticket10-move-manifest.json, /tmp/ticket10-inventory-baseline.json, and
/tmp/ticket10-current-inventory-review.json. Test metadata deltas are separately
reviewed and are not treated as resource changes.

Criterion 9: normal verifier output equals the original output byte-for-byte.
Verbose output equals the original after replacing only the actual relocated
snapshot.py and action_report.py source-reference paths; their line numbers
still identify real producer definitions. Both modes exited 1, preserving 32
differences (21 ADDED, 11 CHANGED) and zero replay errors. Evidence:
/tmp/ticket10-verifier-normal.log, /tmp/ticket10-verifier-verbose.log, and
/tmp/ticket10-verifier-verbose.diff. Approved JSON source paths and lines remain
unchanged. No capture or regeneration command ran.

Criteria 1, 3, and 7 were checked separately: all three supported production
training configurations completed bounded updates through installed rl imports.
Exact references match IPPO (7 records, 623 leaves), high-entropy IPPO (12 records,
638 leaves), and HSM RCPO (5 records, 747 leaves), including full array values,
dtypes, pytree paths, and stable structures. Only process addresses and the
authorized module prefix are normalized in structure descriptions. The twelve
checkpoint/Live adapter cases and twenty-two focused Willflame cases passed.

Root reran the source proofs: 102 ordinary modules match Ticket 9 after explicit
namespace/bootstrap/module-launch normalization. The protected-source proof
compares 89 files to both Ticket 9 and the fixed revision, validating every
extracted argument, return binding, and contiguous original block. HSM
calculation statements are unchanged. Reports: /tmp/ticket10-ordinary-proof.json,
/tmp/ticket10-protected-review.md, /tmp/ticket10-protected-proof.json, and
/tmp/ticket10-training-comparison.log.

Criterion 2: full reconstructed ordinary test ASTs preserve every scenario,
marker, fixture scope, and assertion. The ordinary RL suite passed 246 cases.
All seven named workflow scenarios passed through a plain Python driver, which
ran their nine existing pytest nodes serially without a parent pytest process.
Other focused results: 12 checkpoint/Live adapter cases, 22 Willflame cases,
22 Live profiler cases, and the single extracted verifier-output case passed.

The HSM-isolation file passed 23 cases and retained one pre-existing failure:
test_hsm_production_graph_and_physical_sizes_conform reports the package's own
submodule imports as a self-cycle. The original committed Ticket 9 test and HSM
source reproduce the identical failure. The entire original and current graph
match after namespace mapping. No assertion was weakened and the failure is
not reported as a pass. Proof: /tmp/ticket10-baseline-graph-proof.json.

Criterion 10: the complete test inventory preserves 1,271 named tests and 5,148
assertions across 196 files; no test retires in this ticket. All 60 relocated
HSM/profiler/verifier modules match by full executable AST after the reviewed
namespace changes and the single exact verifier fixture extraction. Both
original selected/catalogue memory cases retain dimensions, markers, IDs, and
thresholds. The global audit exits zero with no unexplained differences.
Report: /tmp/ticket10-resource-test-review.md.

Criterion 6: complete changed-size check against the fixed revision passed for
428 final-tree files. The complete documentation audit covers 309 Python files
and 3,223 callables with no missing docstrings, Args, value-return descriptions,
or own-scope narrative comments. Previously incomplete checker documentation
was completed without changing executable AST, tests, or fixture source.
Evidence: /tmp/ticket10-complete-tree-doc-audit.json and
/tmp/ticket10-size-checker-doc-proof.json. Scoped diff whitespace check passes.

Criterion 11: exact uncontended benchmark completed 54 turns, score 20 terminal,
with arithmetic mean 20.093 ms, persistent state 5,046 B, and rollout selected
temporaries 650,952 B. The subsequent sole explicit memory test passed both
original cases: selected temporaries 677,048 B; catalogue 520,040 B; persistent
state 5,046 B each. Catalogue measurement remained separate from rollout timing.
Both processes exited zero and final process scan was clear. Evidence:
/tmp/ticket10-final-performance-review.md and associated benchmark/memory logs.

Ticket 10 complete: all eleven criteria independently verified. Both fresh
Ticket 10 agents finished their work before any Ticket 11 delegation.

## Ticket 11 profiler consolidation

Ticket 10 committed as c91aea3 before this ticket began. Fresh agents
ticket11_profiler_source and ticket11_profiler_tests own profiler source and
test consolidation. Root owns protected verifier references, remaining
consumers, independent source/resource review, and serialized validation.
No Ticket 10 agent is reused.

Ticket 11 criterion 3: profiler_evidence.py remains with the HSM and is
byte-identical to c91aea3. Root reran the independent source proof successfully.

Ticket 11 criterion 7: all twelve calculation modules retain identical executable
ASTs after namespace substitution. Startup and worker preserve local import scopes;
merged dispatch preserves branches and diagnostic contexts. Engine imports are
lazy after the capture guard. No arithmetic, RNG, JAX, state, or clock expression
changed, and rollout timing adds no catalogue work. Evidence: the root-rerun
/tmp/ticket11_verify_profiler_source.py and source review.

Ticket 11 criterion 1: seven existing public CLI cases pass, including fresh-process
help without JAX, a worker-client report with a JAX import blocker, stale-socket
failure without fallback, listener readiness, and diagnostic dispatch context.
Evidence: /tmp/ticket11-cli-tests.log.

Ticket 11 criterion 4: root reran source and full test preservation proofs.
All four corpus hashes match c91aea3 and the fixed original revision. The test
inventory preserves 1,271 named cases, 5,148 assertions, and 1,824 top-level
definitions; only explicit namespace and three command monkeypatch-owner
substitutions are normalized. No test was retired.

Ticket 11 criterion 8: full definition/assertion/fixture comparison passes for
all retained tests, including mixed semantic/reporting splits and shared builders.
The independent binding audit passes. All 135 retained resources match the prior
validated hash inventory byte-for-byte; only the four corpus locations changed.
Evidence: /tmp/ticket11-resource-proof.json and profiler test review.

Ticket 11 criterion 5: root reran the independent transitive import audit.
The train, production_step, and HSM training roots reach 95, 3, and 57 local
modules respectively, with no profiler or verifier dependency and no dynamic
load/execution or loader references. All 56 remaining HSM files are byte-identical
to c91aea3. Evidence: /tmp/ticket11-training-dependency-audit.json.

Ticket 11 criterion 10: both verifier modes exited 1 with the same 32 differences
(21 ADDED, 11 CHANGED), zero replay errors. Normal output is byte-identical to
Ticket 10 and thus the fixed baseline. Verbose output differs only in the two
actual relocated producer paths repeated four times; AST checks confirm unchanged
producer line numbers 393 and 334. All protected source changes are import-only.
Evidence: /tmp/ticket11-verifier-{normal,verbose}.log and verbose.diff.

Ticket 11 criterion 9: original memory cases retain their full executable AST,
parameterization, dimensions, and thresholds after import substitution only.
Capture output/protection source is byte-identical. Verifier discovery remains at
the original approved-game directory and both modes found the same sole game.
Its original hash remains unchanged. No approval move, regeneration, or capture
command was performed.

Ticket 11 criterion 2: focused tests passed: CLI 7, compiler dispatch 4,
worker reset/protocol 12, cache diagnostics 7, shared-builder snapshot 1, Live
reporting 22. Both verifier replays preserve inspection results and the complete
rollout benchmark finishes 54 turns, score 20, terminal. Full moved-module AST
proof preserves rendering/runtime behavior beyond the selected runtime checks.
The external corpus-validation operational script remains assigned to Ticket 13;
its relocated test is retained without pretending that launcher is migrated yet.

Ticket 11 criterion 6: full changed-size check passes for 434 final-tree files
against the fixed revision. Root reran the complete documentation audit: 319
Python files, 3,260 callables, maximum 785 file code lines and 50 callable code
lines, with no missing Args/Returns/Yields, docstrings, or own-scope comments.
One inherited missing Returns section in the seed test helper was completed
without executable changes. Scoped whitespace check passes.

Ticket 11 criterion 11: exact uncontended benchmark completed 54 turns, score 20,
terminal, with arithmetic mean 19.141 ms, persistent state 5,046 B, rollout
selected temporaries 650,952 B. Subsequent sole memory pytest passed both
original cases: selected 677,048 B and catalogue 520,040 B, persistent 5,046 B
each. Catalogue was measured separately. Both commands exited zero. Evidence:
/tmp/ticket11-final-{benchmark,memory}.log and final-measurements.json.

Ticket 11 complete: all eleven criteria verified, 55 targeted cases passed.
Both fresh agents and their same-ticket follow-ups are finished.

## Ticket 12 verifier consolidation

Ticket 11 committed as 61d5903. Fresh ticket12 agents own verifier source and
test relocation; root owns the single direct approved-game move, directory
protections, workflow/size-exemption references, and serialized validation.
Directory protection entries were added before relocating protected files.
The current session is unrestricted; configured coverage is not claimed as
runtime sandbox enforcement, which remains a Ticket 14 gate.

Ticket 12 criterion 7: the sole approved JSON moved by one direct rename from
its original directory to tests/rl/hgroup_verifier/approved/games. Filename,
bytes, inode, and SHA-256 were checked before and after; the original games
directory is absent (its parent retains only ignored Python cache files).
No intermediate approval location, regeneration, or capture was used. Evidence:
/tmp/ticket12-approved-direct-move.json.

Ticket 12 criterion 1: the approved inventory still contains exactly one file,
0-5-28-7-9.json, with 518,189 bytes and 19,039 physical lines. Its SHA-256
remains 346f1f421dd694b01eac3db7b3955164675837c752f452a0b5b67ad5b122db2c.
Byte identity preserves formatting and every JSON source line.

Ticket 12 criterion 2: the lightweight verifier package owns the sole approval
root. Both verifier discovery and profiler destination validation use that exact
constant; only the final games directory contains approved JSON. Fresh imports
of the package, verifier seams, and profiler output remain JAX-free.

Ticket 12 criterion 5: configured read-only directory coverage encompasses all
verifier implementation, tests, support, and approvals. Old/intermediate entries
remain. Root and approved-directory instructions preserve capture/regeneration
prohibitions. The approval workflow now links to a real final instruction file.
This verifies configuration coverage; actual sandbox enforcement remains the
separate Ticket 14 requirement because this session is unrestricted.

Ticket 12 criterion 4: both public seams import from their canonical command
and comparison modules. Eleven comparison cases and six verifier error/replay
cases pass through those existing seams, preserving missing/type/order/error
behavior. Evidence: /tmp/ticket12-{comparison,error}-tests.log.

Ticket 12 criterion 9: root reran the independent complete source and test
proofs. All five moved test/support files match after exact import substitution:
24 named tests, 171 assertions, 48 callables; fixtures, marks, parameters, and
bindings are preserved. No assertion required source-coordinate changes. All
five source modules and profiler destination validation preserve executable AST
after import/root mapping only. Comparator and JSON indexing are byte-identical.
Size-checker source and tests differ only in the approved-location constant.

Ticket 12 criterion 6: complete changed-size check passes for 438 final-tree
files against the fixed revision. Complete Google documentation and own-scope
comment audit covers 320 Python files and 3,260 callables with no gaps; maximum
file/callable code counts remain 785/50. Six approval size-exemption cases pass
at the new location; the existing destination guard case also passes without
running capture. Evidence: /tmp/ticket12-complete-tree-doc-audit.json and
/tmp/ticket12-{size-exemption,destination}-tests.log.

Ticket 12 criterion 3: installed normal and verbose verifier modes both exit 1
with the preserved 32 differences (21 ADDED, 11 CHANGED) and zero replay errors.
Normal output is byte-identical to Ticket 11. Verbose output is byte-identical
after replacing only the moved approved JSON source filename prefix. Evidence:
/tmp/ticket12-verifier-{normal,verbose}.log and verbose.diff.

Ticket 12 criterion 8: full output comparison retains every diagnostic value,
category, order, action context, missing/type representation, and replay status.
All 32 relocated approved-file references retain their original line/column
coordinates and identical source lines; profiler producer references are unchanged.
The existing absent/minified-source test passes through the moved verifier.
Evidence: /tmp/ticket12-source-location-tests.log and full verifier comparison.

Ticket 12 criterion 10: exact uncontended benchmark completed 54 turns, score 20,
terminal, with arithmetic mean 18.985 ms and persistent state 5,046 B. Rollout
selected temporaries were 650,952 B. Subsequent sole memory pytest passed both
original cases separately from rollout: selected 677,048 B and catalogue
520,040 B, persistent 5,046 B each. Both commands exited zero. Evidence:
/tmp/ticket12-final-{benchmark,memory}.log and final-measurements.json.

Ticket 12 complete: all ten criteria verified; 27 targeted test cases passed.
All 1,271 tests, 5,148 assertions, and 135 retained resource hashes are preserved.
Both fresh Ticket 12 agents and same-ticket follow-ups are complete.

## Ticket 13 operational migration

Ticket 12 committed as 3924a84 before this ticket began. Fresh agents
ticket13_launchers and ticket13_operational_scripts own independent launcher
and script work. Root owns documentation, domain instructions, Live examples,
source-scanning/test infrastructure references, and serialized validation.
Historical prototypes and legacy-only launchers remain classified for Ticket 14;
no earlier-ticket agent is reused.

Ticket 13 criterion 5: all three broad Make test targets exclude the seven old
and new HSM/profiler/verifier locations. Secret-free make dry runs verify each
expanded target, and launcher instructions require one explicit expensive file
or its nodes per process and only one pytest process at a time. Evidence:
/tmp/ticket13-launchers-proof.json and /tmp/ticket13-make-dry-runs.json.

Ticket 13 criterion 9: root AGENTS, all four Sandcastle workflow prompts, Make
launchers, and the new operational guide require one explicit HSM/profiler/verifier
file or its nodes per process and one pytest process at a time. Both old/new
paths remain protected by the resource guardrail. Syntax scans name active
source roots instead of traversing retired source.

Ticket 13 criterion 4: independently reconstructed Make and operational-script
proofs preserve every Docker image, S3 bucket/key expression, and genuine
algorithm/checkpoint identifier. Repository and distribution metadata are
unchanged. Remaining OBL strings identify algorithms or established artifacts.
Root reran the final operational and residue audits successfully.

Ticket 13 criterion 1: the final supported-root audit checks 235 Python modules
and 13 shell files with no legacy imports. Retained Willflame launchers now
select installed modules through the repository uv environment. Remaining
legacy executable launchers are precisely the previously classified LLM/AH2AC2
and obsolete corpus-authoring tools scheduled for Ticket 14 retirement. Source
scanners enumerate active roots and omit historical prototypes/retired source.
Evidence: /tmp/ticket13-operational-residue-audit.json.

Ticket 13 criterion 3: all six recorded generated output/snapshot files retain
their original hashes. AWS destinations, Make artifact working directories, and
caller output arguments are unchanged. Relative pipeline model roots and
Willflame data defaults explicitly retain their pre-migration storage locations;
eight pipeline preparation comparisons preserve exact config state and messages.
No remote transfer, storage write, or artifact relocation was performed.
Evidence: /tmp/ticket13_pipeline_location_proof.py and operational/launcher proofs.

Ticket 13 criterion 2: 37 Make targets dry-parse, all 12 retained module targets
and 13 existing package configs resolve, and fetch/proxy-evaluation help works.
The corpus validator passes its two existing cases, including all 40 saved games.
Two Live example/configuration cases pass with existing checkpoint references.
Eight isolated pipeline preparation cases preserve output roots and select the
new package config directory. Two excluded OBL config paths were already absent
in the fixed baseline; no substitute config or trainer repair was introduced.
Evidence: /tmp/ticket13-{corpus,live-example}-tests.log and launcher proof.

Ticket 13 criterion 8: the only changed test file preserves all 23 existing
cases and 146 assertions, with only documentation and authorized active-root
scanner locators changed. All 141 audited retained resources remain byte-identical;
no approval generation/capture occurs. Tooling runtime: 20 passed and three
pre-existing Sandcastle failures, proven against both baselines (stale reset
expectation; absent docs/sandcastle.md and .sandcastle/dindtest.mts). These failures
remain reported, not weakened. Three directly affected tooling cases pass after
final launcher edits. Evidence: /tmp/ticket13-existing-tooling-failures-proof.json,
/tmp/ticket13-dependency-tests.log, /tmp/ticket13-affected-tooling-tests.log,
and final operational resource/test proofs.

Ticket 13 criterion 10: verifier implementation, profiler integration, verifier
tests/approved data, and installed entry-point metadata are byte-identical to
Ticket 12. Its exact two-mode comparisons therefore apply to this final code;
no diagnostic/source location or launcher expression changed in Ticket 13.
The operational guide uses the same installed verify-hgroup entry point and
records the existing 32-difference, exit-1 baseline without changing expectations.

Ticket 13 criterion 7: full operational AST/shell reconstructions match both
baselines after enumerated launch/import/locator changes and documentation.
Pipeline preparation preserves every mutation and default while restoring the
original model storage base. Six source usage-doc updates preserve executable
AST exactly. Training/inference/HSM arithmetic, settings, RNG and checkpoint
formats are unchanged; no optimization or excluded-trainer execution occurred.
Evidence: operational fixed proof, pipeline location proof, and source-docs proof.

Ticket 13 criterion 6: complete changed-size check passes for 458 final-tree
files against the fixed revision. Documentation audit covers 326 Python files
and 3,302 callables with no Args/Returns/Yields, own-scope-comment, or docstring
gaps; maximum file/function code counts remain 785/50. Make line wrapping
preserves commands; the size checker recognizes .mutagenignore as an explicit
known text filename while existing unknown/disguised-code rejection tests pass.
Shell syntax and final scoped whitespace checks pass.

Ticket 13 criterion 11: exact uncontended benchmark completed 54 turns, score 20,
terminal, with arithmetic mean 19.075 ms and persistent state 5,046 B. Rollout
selected temporaries were 650,952 B. Subsequent sole memory pytest passed both
original cases: selected 677,048 B, catalogue 520,040 B, persistent 5,046 B
each. Catalogue was measured separately; both commands exited zero. Evidence:
/tmp/ticket13-final-{benchmark,memory}.log and final-measurements.json.

Ticket 13 complete: all eleven criteria verified. The three documented original
Sandcastle tooling failures remain unchanged; required affected checks passed.
All Ticket 13 agents and same-ticket follow-ups finished before Ticket 14.

## Ticket 14 retirement and isolation

Ticket 13 committed as 03b36b1. Fresh ticket14_retire_obsolete and
ticket14_packaging agents own explicit retirement and packaging scope. Root
owns remaining compatibility/bootstrap cleanup, actual protection verification,
resource/test inventory integration, and serialized runtime checks.

## Ticket 14 evidence

Fresh ticket14_packaging and ticket14_retire_obsolete agents completed their
independent scopes. The retirement manifest records 201 removed tracked files
and 255 obsolete bytecode files. It removes 193 explicitly retired tests and
640 assertions, preserving 1,078 tests and 4,508 assertions. All nine existing
storage artifacts remain untouched. The frozen LLM directory was snapshotted
before read denial; it is retained without modification. The 414 separately
confirmed user deletions remain outside the ticket's staged changes.

The temporary rl.utils forwarder is removed. Eight retained source modules now
import their existing canonical owners; independent AST comparison preserves
all executable bodies. Another 218 supported modules remain byte-identical.
Render/cross-play test aliases and tracking mocks name their actual owners;
all 111 affected assertions remain. Bootstrap changes only remove legacy LLM
source-path injection. Twenty-three focused tests and the existing HSM-free
consumer-import test pass. Capture rules, safeguards, and memory tests remain
byte-identical. Evidence: /tmp/ticket14-independent-cleanup-proof.json,
/tmp/ticket14-retirement-proof.json, /tmp/ticket14-utils-cleanup-proof.json,
/tmp/ticket14-focused-tests.log, /tmp/ticket14-import-boundary-test.log.

Exact editable mappings expose only rl, hanabi_live, and willflame_interface.
Hatch's editable loader needs editables; declaring its existing backend
requirement explicitly makes uv's locked environment install it reliably.
uv lock and uv sync succeed. All existing package versions remain unchanged;
uv also normalizes redundant dependency markers when refreshing its lock.
Fresh wheel and editable environments installed the locked runtime dependencies
and passed discovery checks outside the checkout, without path injection.
Neither exposes obl, llm_hanabi, rejax, or ah2ac2. Evidence:
/tmp/ticket14-{wheel,editable}-discovery.json and install logs.

The actual local Codex standard profile denied all 16 attempted protected
operations, including frozen-source reads and write-open attempts for verifier
implementation, tests, support, and approved JSON. No protected contents were
written. Both distributions then built inside that profile with legacy reads
denied. The wheel contains 105 retained resources and the sdist contains 122;
all baseline bytes match, with 13 explicitly retired resources excluded.
All 339 installed package files match the wheel. Packaging controls discovery;
filesystem denial supplies access protection. The outer refactoring session
remains unrestricted. Evidence: /tmp/ticket14-sandbox-probe.log,
/tmp/ticket14-build.log, /tmp/ticket14-{wheel,sdist}-check.json, and
/tmp/ticket14-installed-resource-proof.json.

Both installed verifier modes return baseline exit 1 with 32 differences
(21 added, 11 changed) and zero replay errors. Outputs are byte-identical to
Ticket 12, which already verified the permitted source-location changes
against the fixed original baseline. Approved JSON retains SHA256
346f1f421dd694b01eac3db7b3955164675837c752f452a0b5b67ad5b122db2c.
Evidence: /tmp/ticket14-verifier-{normal,verbose}.log.

The exact uncontended seed-9 benchmark completed all 54 turns with arithmetic
mean 18.841 ms, score 20, and terminal state. Persistent state is 5,046 bytes.
The existing selected-action and catalogue memory cases both pass separately
from rollout timing: 677,048 and 520,040 temporary bytes respectively.
Evidence: /tmp/ticket14-final-{benchmark,memory}.log and
/tmp/ticket14-final-measurements.json. No concurrent pytest or heavy validation
ran during these measurements.

The user explicitly approved the root generated uv.lock file-line exception.
The checker applies it only to that exact non-executable path; all other limits
remain unchanged. A public CLI regression adds five cases: root lock accepted,
nested lock, another lock, ordinary text, and executable root lock rejected.
The root-lock case failed before implementation; all 29 checker cases now pass.
The complete changed-tree check passes for 460 files against the fixed starting
revision. The code audit covers 327 Python files and 3,303 callables, with maxima
785 and 50 code lines and no Google-docstring or own-scope-comment gaps.
Evidence: /tmp/ticket14-lock-exception-{red,green}.log and the final style audit.
