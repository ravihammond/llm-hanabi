/**
 * @fileoverview One-off rescue entrypoint: finish a pipeline run that died (or
 * bailed) after the review phase, without re-planning or re-implementing.
 *
 * The normal `runPipeline` flow plans → implements → reviews → resume-edits →
 * merges in a single process. If that process crashes after the review phase,
 * or if a later `--issue N` re-run bails at the "no new commits this run" gate,
 * the review session is still captured on the host and the implement commit is
 * still on the branch. This script resumes that captured review session and
 * runs the edit prompt against the issue branch, so the editor applies the
 * review findings with the full review context in scope.
 *
 * It deliberately does NOT merge, push, or close the issue — inspect the edit
 * commit first, then run the finalize commands it prints.
 *
 * Usage:
 *
 *   npx tsx .sandcastle/finish-edit.mts <review-session-id> <issue-number>
 *
 * Example (recovering issue #51 from review session 019ed78e-…):
 *
 *   npx tsx .sandcastle/finish-edit.mts \
 *     019ed78e-aaab-7972-a9ef-9ba1c701a2fe 51
 */

import {run} from '@ai-hero/sandcastle';

import {
  buildAgent,
  buildHooks,
  buildSandbox,
  ensureDockerImageBuilt,
  resolveGitHubToken,
  REVIEW_EDIT_PROMPT_FILE,
  WORKER_AGENT,
} from './main.mts';

const [sessionId, issueArg] = process.argv.slice(2);
if (!sessionId || !issueArg || !/^\d+$/.test(issueArg)) {
  console.error(
    'Usage: npx tsx .sandcastle/finish-edit.mts <review-session-id> <issue-number>',
  );
  process.exit(2);
}

const issue = Number.parseInt(issueArg, 10);
const branch = `sandcastle/issue-${issue}`;

ensureDockerImageBuilt();
const githubToken = resolveGitHubToken();

// Resume the captured review session and hand it the edit prompt. The edit
// prompt has no {{placeholders}}, so promptFile carries no promptArgs and the
// inline-prompt/promptArgs trap never applies. branchStrategy recreates a
// worktree from the issue branch (which already holds the implement commit).
await run({
  name: 'edit',
  sandbox: buildSandbox(githubToken),
  agent: buildAgent(WORKER_AGENT),
  hooks: buildHooks(true),
  promptFile: REVIEW_EDIT_PROMPT_FILE,
  resumeSession: sessionId,
  branchStrategy: {type: 'branch', branch},
  maxIterations: 1,
  completionSignal: 'COMPLETE',
  logging: {type: 'stdout'},
});

console.log('\nEdit phase complete. Inspect, then finalize on the host:');
console.log(`  git log --oneline ${branch} -5`);
console.log(`  git diff $(git merge-base HEAD ${branch})...${branch}`);
console.log(`  git merge --no-ff ${branch}`);
console.log('  git push');
console.log(`  gh issue close ${issue} --reason completed`);
