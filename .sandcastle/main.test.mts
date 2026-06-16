import assert from 'node:assert/strict';
import {test} from 'node:test';

import {
  parseCliOptions,
  parsePlan,
  runPipeline,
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

test('runPipeline bails after implement when no commits were made', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
    implement: {stdout: '', commits: [], iterations: []},
  });
  const execCalls: string[][] = [];

  const processed = await runPipeline({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    run: fn as never,
    exec: (command, args) => execCalls.push([command, ...args]),
    readEditPrompt: () => 'EDIT',
  });

  assert.equal(processed, true); // issue was attempted
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'implement'],
  );
  assert.deepEqual(execCalls, []); // no merge/push/close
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

test('runPipeline throws when the review agent does not support resume', async () => {
  const {fn} = makeFakeRun({
    planner: {stdout: PLAN_STDOUT, commits: [], iterations: []},
    implement: {stdout: '', commits: [{sha: 'abc'}], iterations: []},
    review: {stdout: '', commits: [], iterations: []}, // no resume
  });

  await assert.rejects(
    () =>
      runPipeline({
        githubToken: 't',
        baseBranch: 'hgroup-ravi',
        run: fn as never,
        exec: () => {},
        readEditPrompt: () => 'EDIT',
      }),
    /resume/,
  );
});
