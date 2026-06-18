import assert from 'node:assert/strict';
import {test} from 'node:test';

import {
  parseCliOptions,
  parsePlan,
  runPipeline,
  extractParentIssue,
  filterByParent,
  PLANNER_AGENT,
  WORKER_AGENT,
} from './main.mts';

/**
 * Builds a fake `run` that dispatches on the run's `name`, recording every call
 * and returning caller-supplied results. Lets us drive runPipeline's full
 * sequence without Docker.
 */
function makeFakeRun(results: Record<string, unknown>) {
  const calls: any[] = [];
  const fn = async (options: any) => {
    calls.push(options);
    return results[options.name] ?? {stdout: '', commits: [], iterations: []};
  };
  return {fn, calls};
}

const PLAN_STDOUT = '<plan>{"number": 7, "title": "Fix auth"}</plan>';

/** One agent-ready issue, injected so planner-path tests never hit real `gh`. */
const READY_ISSUES = [{number: 7, title: 'Fix auth', body: ''}];

test('defaults to a single non-smoke, non-stdout run when no flags are given', () => {
  const options = parseCliOptions([]);
  assert.deepEqual(options, {smoke: false, stdout: false, iterations: 1});
});

test('--smoke enables smoke mode', () => {
  assert.equal(parseCliOptions(['--smoke']).smoke, true);
});

test('--stdout enables stdout logging', () => {
  assert.equal(parseCliOptions(['--stdout']).stdout, true);
});

test('--iterations reads a count in the space-separated form', () => {
  assert.equal(parseCliOptions(['--iterations', '5']).iterations, 5);
});

test('--iterations=N reads a count in the equals form', () => {
  assert.equal(parseCliOptions(['--iterations=3']).iterations, 3);
});

test('--issue reads a forced issue number', () => {
  assert.equal(parseCliOptions(['--issue', '37']).issue, 37);
});

test('--prd reads a PRD/parent issue number', () => {
  assert.equal(parseCliOptions(['--prd', '50']).prd, 50);
});

test('--prd rejects a non-positive value', () => {
  assert.throws(() => parseCliOptions(['--prd', '0']));
});

test('--iterations rejects a non-numeric value', () => {
  assert.throws(() => parseCliOptions(['--iterations', 'abc']));
});

test('--iterations rejects a non-positive value', () => {
  assert.throws(() => parseCliOptions(['--iterations', '0']));
});

test('flags combine into one options object', () => {
  const options = parseCliOptions(['--smoke', '--stdout', '--iterations', '4']);
  assert.deepEqual(options, {smoke: true, stdout: true, iterations: 4});
});

test('extractParentIssue reads the number under the ## Parent section', () => {
  const body = '## Parent\n\n#50\n\n## What to build\n\nDo a thing.';
  assert.equal(extractParentIssue(body), 50);
});

test('extractParentIssue ignores issue refs outside the ## Parent section', () => {
  // A slice that lists sibling blockers must not be read as their child.
  const body =
    '## Parent\n\n#50\n\n## Blocked by\n\n- #51\n- #52\n';
  assert.equal(extractParentIssue(body), 50);
});

test('extractParentIssue returns undefined when there is no ## Parent section', () => {
  const body = '## What to build\n\nA standalone issue.\n\n## Blocked by\n\n- #51';
  assert.equal(extractParentIssue(body), undefined);
});

test('filterByParent keeps only issues whose parent is the PRD', () => {
  const issues = [
    {number: 51, title: 'child of 50', body: '## Parent\n\n#50'},
    {number: 99, title: 'child of 7', body: '## Parent\n\n#7'},
    {number: 60, title: 'no parent', body: '## What to build\n\nstandalone'},
  ];
  assert.deepEqual(
    filterByParent(issues, 50).map((issue) => issue.number),
    [51],
  );
});

test('parsePlan extracts the issue from a <plan> block', () => {
  const stdout = '<plan>{"number": 7, "title": "Fix auth"}</plan>';
  assert.deepEqual(parsePlan(stdout), {number: 7, title: 'Fix auth'});
});

test('parsePlan ignores prose surrounding the <plan> block', () => {
  const stdout =
    'I analyzed the backlog.\n<plan>{"number": 12, "title": "X"}</plan>\nCOMPLETE';
  assert.deepEqual(parsePlan(stdout), {number: 12, title: 'X'});
});

test('parsePlan returns undefined when no <plan> block is present', () => {
  assert.equal(parsePlan('No unblocked issues. COMPLETE'), undefined);
});

test('parsePlan returns undefined for malformed JSON', () => {
  assert.equal(parsePlan('<plan>{not json}</plan>'), undefined);
});

test('parsePlan returns undefined when the number is missing', () => {
  assert.equal(parsePlan('<plan>{"title": "no number"}</plan>'), undefined);
});

test('parsePlan defaults the title to an empty string', () => {
  assert.deepEqual(parsePlan('<plan>{"number": 3}</plan>'), {
    number: 3,
    title: '',
  });
});

test('runPipeline stops and returns false when the planner picks no issue', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: 'No unblocked issues. COMPLETE', commits: [], iterations: []},
  });
  const execCalls: string[][] = [];

  const processed = await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    exec: (command, args) => execCalls.push([command, ...args]),
    readEditPrompt: () => 'EDIT',
  });

  assert.equal(processed, false);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner'],
  );
  assert.deepEqual(execCalls, []);
});

test('runPipeline skips the planner when a forced issue is supplied', async () => {
  const {fn, calls} = makeFakeRun({
    implement: {stdout: '', commits: [], iterations: []},
  });

  const processed = await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    forcedIssue: {number: 37, title: 'Seeded layout'},
    run: fn as never,
    exec: () => {},
    readEditPrompt: () => 'EDIT',
    branchAheadOfBase: () => false,
  });

  assert.equal(processed, true);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['implement'],
  );
  assert.deepEqual(calls[0].promptArgs, {
    ISSUE_NUMBER: '37',
    ISSUE_TITLE: 'Seeded layout',
    BRANCH: 'sandcastle/issue-37',
    BASE_BRANCH: 'hgroup-ravi',
  });
});

test('runPipeline hands the planner only issues whose parent is the PRD', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
    implement: {stdout: '', commits: [], iterations: []}, // bail after implement
  });

  await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    prd: 50,
    fetchIssues: () => [
      {number: 51, title: 'child of 50', body: '## Parent\n\n#50'},
      {number: 52, title: 'also child of 50', body: '## Parent\n\n#50'},
      {number: 99, title: 'child of 7', body: '## Parent\n\n#7'},
    ],
    run: fn as never,
    exec: () => {},
    readEditPrompt: () => 'EDIT',
    branchAheadOfBase: () => false,
  });

  const planner = calls.find((c) => c.name === 'planner');
  assert.match(planner.promptArgs.ELIGIBLE_ISSUES, /#51/);
  assert.match(planner.promptArgs.ELIGIBLE_ISSUES, /#52/);
  assert.doesNotMatch(planner.promptArgs.ELIGIBLE_ISSUES, /#99/);
  assert.match(planner.promptArgs.PRD_CONTEXT, /#50/);
});

test('runPipeline returns false without running the planner when no issue matches the PRD', async () => {
  const {fn, calls} = makeFakeRun({});

  const processed = await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    prd: 50,
    fetchIssues: () => [
      {number: 99, title: 'child of 7', body: '## Parent\n\n#7'},
    ],
    run: fn as never,
    exec: () => {},
    readEditPrompt: () => 'EDIT',
  });

  assert.equal(processed, false);
  assert.deepEqual(calls, []); // planner never ran
});

test('runPipeline bails after implement when no commits were made', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
    implement: {stdout: '', commits: [], iterations: []},
  });
  const execCalls: string[][] = [];

  const processed = await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    exec: (command, args) => execCalls.push([command, ...args]),
    readEditPrompt: () => 'EDIT',
    branchAheadOfBase: () => false, // nothing on the branch to review
  });

  assert.equal(processed, true); // issue was attempted
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'implement'],
  );
  assert.deepEqual(execCalls, []); // no merge/push/close
});

test('runPipeline proceeds to review when implement adds no new commits but the branch is already ahead of base', async () => {
  // A re-run over an already-implemented issue: the implementer correctly makes
  // no new commits this run, but the branch still holds the prior commit. The
  // gate must fall through to review/finalize, not bail.
  const resume = async () => ({stdout: '', commits: [{sha: 'def'}], iterations: []});
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
    implement: {stdout: '', commits: [], iterations: []}, // no new commits this run
    review: {stdout: '', commits: [], iterations: [], resume},
  });
  const execCalls: string[][] = [];

  const processed = await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    exec: (command, args) => execCalls.push([command, ...args]),
    readEditPrompt: () => 'EDIT',
    branchAheadOfBase: () => true,
  });

  assert.equal(processed, true);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'implement', 'review'],
  );
  assert.deepEqual(execCalls, [
    ['git', 'merge', '--no-ff', 'sandcastle/issue-7'],
    ['git', 'push'],
    ['gh', 'issue', 'close', '7', '--reason', 'completed'],
  ]);
});

test('runPipeline runs the full plan→implement→review→edit→finalize flow', async () => {
  const resumeCalls: unknown[][] = [];
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
    implement: {stdout: '', commits: [{sha: 'abc'}], iterations: []},
    review: {
      stdout: '',
      commits: [],
      iterations: [],
      resume: async (...args: unknown[]) => {
        resumeCalls.push(args);
        return {stdout: '', commits: [{sha: 'def'}], iterations: []};
      },
    },
  });
  const execCalls: string[][] = [];

  const processed = await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    exec: (command, args) => execCalls.push([command, ...args]),
    readEditPrompt: () => 'EDIT-PROMPT-TEXT',
  });

  assert.equal(processed, true);

  // Phase order.
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'implement', 'review'],
  );

  // Implement and review pin the same deterministic branch worktree.
  const implement = calls.find((c) => c.name === 'implement');
  const review = calls.find((c) => c.name === 'review');
  assert.deepEqual(implement.branchStrategy, {
    type: 'branch',
    branch: 'sandcastle/issue-7',
  });
  assert.equal(implement.maxIterations, 5); // relay headroom
  assert.deepEqual(review.branchStrategy, {
    type: 'branch',
    branch: 'sandcastle/issue-7',
  });
  assert.equal(review.maxIterations, 1);

  // Issue context threaded to the work phases.
  assert.deepEqual(implement.promptArgs, {
    ISSUE_NUMBER: '7',
    ISSUE_TITLE: 'Fix auth',
    BRANCH: 'sandcastle/issue-7',
    BASE_BRANCH: 'hgroup-ravi',
  });

  // Edit resumes the review session with the edit-prompt text.
  assert.equal(resumeCalls.length, 1);
  assert.equal(resumeCalls[0][0], 'EDIT-PROMPT-TEXT');

  // Host finalization happens last, in order.
  assert.deepEqual(execCalls, [
    ['git', 'merge', '--no-ff', 'sandcastle/issue-7'],
    ['git', 'push'],
    ['gh', 'issue', 'close', '7', '--reason', 'completed'],
  ]);
});

test('runPipeline resumes the review session without sandcastle inline-prompt+promptArgs error', async () => {
  // Mirror sandcastle's real resume(): it re-runs run() with the original
  // review options spread in, forces an inline prompt (promptFile cleared), and
  // rejects an inline prompt that still carries promptArgs. A permissive stub
  // hides this; this fake reproduces the live failure unless the edit phase
  // clears the inherited promptArgs.
  const calls: any[] = [];
  let resumeOptionsSeen: {promptArgs?: unknown} | undefined;

  const run = async (options: any) => {
    calls.push(options);
    const base =
      {
        planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
        implement: {stdout: '', commits: [{sha: 'abc'}], iterations: []},
        review: {stdout: '', commits: [], iterations: []},
      }[options.name as string] ?? {stdout: '', commits: [], iterations: []};

    if (options.name !== 'review') {
      return base;
    }

    const reviewOptions = options;
    return {
      ...base,
      resume: async (prompt: string, resumeOptions: any = {}) => {
        resumeOptionsSeen = resumeOptions;
        const merged = {
          ...reviewOptions,
          ...resumeOptions,
          prompt,
          promptFile: undefined,
        };
        if (
          merged.prompt !== undefined &&
          Object.keys(merged.promptArgs ?? {}).length > 0
        ) {
          throw new Error('promptArgs is only supported with promptFile');
        }
        return {stdout: '', commits: [{sha: 'def'}], iterations: []};
      },
    };
  };

  await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: run as never,
    exec: () => {},
    readEditPrompt: () => 'EDIT-PROMPT-TEXT',
  });

  // The edit phase must explicitly clear the inherited promptArgs so the
  // inline edit prompt is accepted.
  assert.deepEqual(resumeOptionsSeen?.promptArgs, undefined);
});

test('runPipeline runs the planner on gpt-5.4 and the work phases on gpt-5.5', async () => {
  const resume = async () => ({stdout: '', commits: [], iterations: []});
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
    implement: {stdout: '', commits: [{sha: 'abc'}], iterations: []},
    review: {stdout: '', commits: [], iterations: [], resume},
  });

  await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    exec: () => {},
    readEditPrompt: () => 'EDIT',
    // Identity factory makes the chosen agent spec observable.
    makeAgent: (spec) => spec as never,
  });

  const agentFor = (name: string) => calls.find((c) => c.name === name).agent;
  assert.deepEqual(agentFor('planner'), PLANNER_AGENT);
  assert.deepEqual(PLANNER_AGENT, {model: 'gpt-5.4', effort: 'medium'});
  assert.deepEqual(agentFor('implement'), WORKER_AGENT);
  assert.deepEqual(agentFor('review'), WORKER_AGENT);
  assert.deepEqual(WORKER_AGENT, {model: 'gpt-5.5', effort: 'medium'});
});
