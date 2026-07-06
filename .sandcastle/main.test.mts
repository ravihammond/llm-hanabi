import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {
  chmodSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {after, before, test, type TestContext} from 'node:test';

import {
  extractParentIssue,
  filterByParent,
  parsePlan,
  PLANNER_AGENT,
  runCycle,
  runCycles,
  runPlan,
  WORKER_AGENT,
} from './main.mts';

const MAIN_PROJECT_NAME = 'sandcastle-llm-hanabi-main';

interface FakeDockerCall {
  readonly args: readonly string[];
  readonly cwd: string;
  readonly composeFiles?: readonly {
    readonly path: string;
    readonly text: string;
  }[];
}

/**
 * Builds a fake `run` that dispatches on the run's `name`, recording every call
 * and returning caller-supplied results. Lets us drive the cycle's full sequence
 * without Docker.
 */
function makeFakeRun(results: Record<string, unknown>) {
  const calls: any[] = [];
  const fn = async (options: any) => {
    calls.push(options);
    return results[options.name] ?? {stdout: '', commits: [], iterations: []};
  };
  return {fn, calls};
}

function makeFakeCreateSandbox(results: Record<string, unknown>) {
  const createCalls: any[] = [];
  const runCalls: any[] = [];
  let closeCount = 0;

  const fn = async (options: any) => {
    createCalls.push(options);
    return {
      branch: options.branch,
      worktreePath: '/tmp/fake-sandbox-worktree',
      run: async (runOptions: any) => {
        runCalls.push(runOptions);
        return (
          results[runOptions.name] ?? {stdout: '', commits: [], iterations: []}
        );
      },
      close: async () => {
        closeCount += 1;
        return {};
      },
    };
  };

  return {
    fn,
    createCalls,
    runCalls,
    get closeCount() {
      return closeCount;
    },
  };
}

/** Builds the planner's `<plan>` stdout for the given issues (Matt's schema). */
function plan(...issues: {number: number; title: string; branch?: string}[]) {
  return `<plan>${JSON.stringify({issues})}</plan>`;
}

/** A one-issue plan used by most cycle tests. */
const PLAN_ONE = plan({
  number: 7,
  title: 'Fix auth',
  branch: 'sandcastle/issue-7',
});

/** One agent-ready issue, injected so planner-path tests never hit real `gh`. */
const READY_ISSUES = [{number: 7, title: 'Fix auth', body: ''}];

/** A completed implement result (has commits, so it gets reviewed and merged). */
const IMPLEMENT_DONE = {stdout: '', commits: [{sha: 'abc'}], iterations: []};

let fakeHomePath: string | undefined;
let originalHome: string | undefined;

before(() => {
  originalHome = process.env.HOME;
  fakeHomePath = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-home-'));
  mkdirSync(path.join(fakeHomePath, '.codex'), {recursive: true});
  mkdirSync(path.join(fakeHomePath, '.agents'), {recursive: true});
  writeFileSync(path.join(fakeHomePath, '.codex', 'auth.json'), '{}\n', 'utf8');
  process.env.HOME = fakeHomePath;
});

after(() => {
  if (originalHome === undefined) {
    delete process.env.HOME;
  } else {
    process.env.HOME = originalHome;
  }
  if (fakeHomePath !== undefined) {
    rmSync(fakeHomePath, {recursive: true, force: true});
  }
});

function createFakeDocker(t: TestContext) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-docker-'));
  const dockerPath = path.join(testRoot, 'docker');
  const logPath = path.join(testRoot, 'docker.jsonl');
  const originalPath = process.env.PATH;
  const originalLog = process.env.FAKE_MAIN_DOCKER_LOG;
  writeFileSync(logPath, '', 'utf8');

  writeFileSync(
    dockerPath,
    `#!/usr/bin/env node
const {appendFileSync, readFileSync} = require('node:fs');

const args = process.argv.slice(2);
const composeFiles = [];
for (let i = 0; i < args.length; i += 1) {
  if (args[i] === '-f') {
    composeFiles.push({
      path: args[i + 1],
      text: readFileSync(args[i + 1], 'utf8'),
    });
  }
}
appendFileSync(
  process.env.FAKE_MAIN_DOCKER_LOG,
  JSON.stringify({args, cwd: process.cwd(), composeFiles}) + '\\n',
);

process.exit(0);
`,
    'utf8',
  );
  chmodSync(dockerPath, 0o755);

  process.env.PATH = `${testRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.FAKE_MAIN_DOCKER_LOG = logPath;

  t.after(() => {
    if (originalPath === undefined) {
      delete process.env.PATH;
    } else {
      process.env.PATH = originalPath;
    }
    if (originalLog === undefined) {
      delete process.env.FAKE_MAIN_DOCKER_LOG;
    } else {
      process.env.FAKE_MAIN_DOCKER_LOG = originalLog;
    }
    rmSync(testRoot, {recursive: true, force: true});
  });

  return {
    readCalls: (): FakeDockerCall[] =>
      readFileSync(logPath, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line) as FakeDockerCall),
  };
}

function composeProjectName(args: readonly string[]) {
  const flagIndex = args.indexOf('-p');
  assert.notEqual(flagIndex, -1, 'Expected docker compose to receive -p.');
  return args[flagIndex + 1];
}

function createMainMockLoader(): string {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-mock-'));
  const loaderPath = path.join(testRoot, 'loader.mjs');
  const sandcastlePath = path.join(testRoot, 'sandcastle.mjs');
  const sandcastleSource = `
    import {appendFileSync} from 'node:fs';

    const record = (event) => {
      appendFileSync(process.env.MAIN_MOCK_LOG, JSON.stringify(event) + '\\n');
    };

    export function codex(model, options) {
      return {type: 'codex', model, options};
    }

    export async function run(options) {
      record({type: 'run', options});
      if (options.name === 'planner') {
        return {stdout: '<plan>{"issues":[]}</plan>', commits: [], iterations: []};
      }
      return {stdout: '', commits: [], iterations: []};
    }

    export async function createSandbox(options) {
      return {
        branch: options.branch,
        worktreePath: '/tmp/fake-main-cli-sandbox',
        run: async (runOptions) => {
          record({type: 'run', options: runOptions});
          return {stdout: '', commits: [], iterations: []};
        },
        close: async () => ({}),
      };
    }
  `;
  const loaderSource = `
    import {registerHooks} from 'node:module';

    const modules = new Map([
      ['@ai-hero/sandcastle', new URL('./sandcastle.mjs', import.meta.url).href],
    ]);

    registerHooks({
      resolve(specifier, context, nextResolve) {
        const url = modules.get(specifier);
        if (url !== undefined) {
          return {url, shortCircuit: true};
        }
        return nextResolve(specifier, context);
      },
    });
  `;

  writeFileSync(sandcastlePath, sandcastleSource, 'utf8');
  writeFileSync(loaderPath, loaderSource, 'utf8');
  return loaderPath;
}

function createFakeMainHost(t: TestContext) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-host-'));
  const ghPath = path.join(testRoot, 'gh');
  const gitPath = path.join(testRoot, 'git');
  const hostLogPath = path.join(testRoot, 'host.jsonl');
  writeFileSync(hostLogPath, '', 'utf8');

  writeFileSync(
    ghPath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');
const args = process.argv.slice(2);
appendFileSync(process.env.MAIN_HOST_LOG, JSON.stringify({command: 'gh', args}) + '\\n');

if (args[0] === 'auth' && args[1] === 'token') {
  process.stdout.write('gh-token\\n');
  process.exit(0);
}
if (args[0] === 'issue' && args[1] === 'list') {
  process.stdout.write(JSON.stringify([
    {number: 51, title: 'child of 50', body: '## Parent\\n\\n#50'},
    {number: 99, title: 'child of 7', body: '## Parent\\n\\n#7'}
  ]));
  process.exit(0);
}
if (args[0] === 'issue' && args[1] === 'view') {
  process.stdout.write('Forced issue title\\n');
  process.exit(0);
}
process.exit(1);
`,
    'utf8',
  );
  writeFileSync(
    gitPath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');
const args = process.argv.slice(2);
appendFileSync(process.env.MAIN_HOST_LOG, JSON.stringify({command: 'git', args}) + '\\n');

if (args[0] === 'rev-parse' && args[1] === '--abbrev-ref' && args[2] === 'HEAD') {
  process.stdout.write('hgroup-ravi\\n');
  process.exit(0);
}
process.exit(1);
`,
    'utf8',
  );
  chmodSync(ghPath, 0o755);
  chmodSync(gitPath, 0o755);

  t.after(() => rmSync(testRoot, {recursive: true, force: true}));

  return {
    pathEntry: testRoot,
    hostLogPath,
    readCalls: () =>
      readFileSync(hostLogPath, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line)),
  };
}

function createMainCliHome(t: TestContext) {
  const homePath = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-cli-home-'));
  mkdirSync(path.join(homePath, '.codex'), {recursive: true});
  mkdirSync(path.join(homePath, '.agents'), {recursive: true});
  writeFileSync(path.join(homePath, '.codex', 'auth.json'), '{}\n', 'utf8');
  t.after(() => rmSync(homePath, {recursive: true, force: true}));
  return homePath;
}

function runMainCli(t: TestContext, args: readonly string[]) {
  const loaderPath = createMainMockLoader();
  const host = createFakeMainHost(t);
  const homePath = createMainCliHome(t);
  const logPath = path.join(path.dirname(loaderPath), 'events.jsonl');
  t.after(() => rmSync(path.dirname(loaderPath), {recursive: true, force: true}));

  const result = spawnSync(
    process.execPath,
    [
      '--import',
      'tsx',
      '--import',
      loaderPath,
      '.sandcastle/main.mts',
      ...args,
    ],
    {
      cwd: process.cwd(),
      encoding: 'utf8',
      env: {
        ...process.env,
        HOME: homePath,
        PATH: `${host.pathEntry}${path.delimiter}${process.env.PATH ?? ''}`,
        MAIN_MOCK_LOG: logPath,
        MAIN_HOST_LOG: host.hostLogPath,
      },
    },
  );
  const events = result.status === 0
    ? readFileSync(logPath, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line))
    : [];
  return {events, hostCalls: host.readCalls(), result};
}

test('main CLI parser follows the dindtest parseOptions shape and placement', () => {
  const source = readFileSync('.sandcastle/main.mts', 'utf8');
  const runCyclesIndex = source.indexOf('export async function runCycles');
  const parseOptionsIndex = source.indexOf('function parseOptions()');
  const mainIndex = source.indexOf('async function main()');

  assert.ok(runCyclesIndex !== -1);
  assert.ok(parseOptionsIndex > runCyclesIndex);
  assert.ok(mainIndex > parseOptionsIndex);
  assert.match(source, /function parseOptions\(\) \{\n\s+const command = new Command\(\)/);
  assert.match(source, /\.parse\(process\.argv\.slice\(2\), \{ from: 'user' \}\);/);
  assert.match(source, /return command\.opts\(\);/);
  assert.match(source, /const issues = await runPlan\(/);
  assert.match(source, /const implemented = await runImplement\(/);
  assert.match(source, /const reviewed = await runReview\(/);
  assert.match(source, /await runMerge\(/);
  assert.doesNotMatch(source, /parseCliOptions/);
});

test('production CLI rejects smoke mode', (t) => {
  const {result} = runMainCli(t, ['--smoke']);

  assert.equal(result.status, 1);
  assert.equal(result.stdout, '');
  assert.match(result.stderr, /unknown option '--smoke'/);
});

test('production CLI rejects non-positive numeric options', (t) => {
  const prd = runMainCli(t, ['--prd', '0']).result;
  const iterations = runMainCli(t, ['--iterations', '0']).result;

  assert.equal(prd.status, 1);
  assert.match(
    prd.stderr,
    /option '--prd <number>' argument '0' is invalid/,
  );
  assert.equal(iterations.status, 1);
  assert.match(
    iterations.stderr,
    /option '--iterations <count>' argument '0' is invalid/,
  );
});

test('production CLI threads stdout logging and PRD filtering into the planner', (t) => {
  const {events, result} = runMainCli(t, [
    '--stdout',
    '--iterations',
    '1',
    '--prd',
    '50',
  ]);

  assert.equal(result.status, 0, result.stderr);
  const planner = events.find((event) => event.options.name === 'planner');
  assert.ok(planner);
  assert.deepEqual(planner.options.logging, {type: 'stdout'});
  assert.match(planner.options.promptArgs.PRD_CONTEXT, /#50/);
  assert.match(planner.options.promptArgs.ELIGIBLE_ISSUES, /#51/);
  assert.doesNotMatch(planner.options.promptArgs.ELIGIBLE_ISSUES, /#99/);
});

test('production CLI forces a requested issue and bypasses the planner', (t) => {
  const {events, hostCalls, result} = runMainCli(t, ['--issue', '37']);

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events.map((event) => event.options.name),
    ['implement'],
  );
  assert.deepEqual(events[0].options.promptArgs, {
    ISSUE_NUMBER: '37',
    ISSUE_TITLE: 'Forced issue title',
    BRANCH: 'sandcastle/issue-37',
    BASE_BRANCH: 'hgroup-ravi',
  });
  assert.ok(
    hostCalls.some(
      (call) =>
        call.command === 'gh' &&
        call.args[0] === 'issue' &&
        call.args[1] === 'view' &&
        call.args[2] === '37',
    ),
  );
});

test('extractParentIssue reads the number under the ## Parent section', () => {
  const body = '## Parent\n\n#50\n\n## What to build\n\nDo a thing.';
  assert.equal(extractParentIssue(body), 50);
});

test('extractParentIssue ignores issue refs outside the ## Parent section', () => {
  // A slice that lists sibling blockers must not be read as their child.
  const body = '## Parent\n\n#50\n\n## Blocked by\n\n- #51\n- #52\n';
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

test('parsePlan extracts an array of issues from a <plan> block', () => {
  const stdout = plan(
    {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
    {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
  );
  assert.deepEqual(parsePlan(stdout), [
    {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
    {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
  ]);
});

test('parsePlan ignores prose surrounding the <plan> block', () => {
  const stdout = `I analyzed the backlog.\n${plan({
    number: 12,
    title: 'X',
    branch: 'sandcastle/issue-12',
  })}\nCOMPLETE`;
  assert.deepEqual(parsePlan(stdout), [
    {number: 12, title: 'X', branch: 'sandcastle/issue-12'},
  ]);
});

test('parsePlan defaults the branch to sandcastle/issue-N when absent', () => {
  assert.deepEqual(parsePlan(plan({number: 9, title: 'Y'})), [
    {number: 9, title: 'Y', branch: 'sandcastle/issue-9'},
  ]);
});

test('parsePlan defaults a missing title to an empty string', () => {
  const stdout = '<plan>{"issues":[{"number":3}]}</plan>';
  assert.deepEqual(parsePlan(stdout), [
    {number: 3, title: '', branch: 'sandcastle/issue-3'},
  ]);
});

test('parsePlan skips entries without a numeric number', () => {
  const stdout =
    '<plan>{"issues":[{"title":"no number"},{"number":5,"title":"ok"}]}</plan>';
  assert.deepEqual(parsePlan(stdout), [
    {number: 5, title: 'ok', branch: 'sandcastle/issue-5'},
  ]);
});

test('parsePlan returns an empty array for an empty issues list', () => {
  assert.deepEqual(parsePlan('<plan>{"issues":[]}</plan>'), []);
});

test('parsePlan returns an empty array when there is no <plan> block', () => {
  assert.deepEqual(parsePlan('No unblocked issues. COMPLETE'), []);
});

test('parsePlan returns an empty array for malformed JSON', () => {
  assert.deepEqual(parsePlan('<plan>{not json}</plan>'), []);
});

test('parsePlan returns an empty array when the issues key is missing', () => {
  assert.deepEqual(parsePlan('<plan>{"number":7}</plan>'), []);
});

test('runCycle returns 0 and runs only the planner when the planner picks no issue', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: 'No unblocked issues. COMPLETE', commits: [], iterations: []},
  });
  let baseBranchCalls = 0;

  const planned = await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => {
      baseBranchCalls += 1;
      return 'hgroup-ravi';
    },
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
  });

  assert.equal(planned, 0);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner'],
  );
  assert.equal(baseBranchCalls, 0);
});

test('runCycle treats a forced issue number as a planning shortcut', async () => {
  const {fn, calls} = makeFakeRun({
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: []},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [], iterations: []},
  });

  const planned = await runCycle({
    forcedIssue: 37,
    fetchIssueTitle: (issue) => `Issue ${issue} title`,
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
  });

  assert.equal(planned, 1);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['merge'],
  );
  assert.deepEqual(
    fakeSandbox.runCalls.map((c) => c.name),
    ['implement', 'review'],
  );
  assert.deepEqual(fakeSandbox.runCalls[0].promptArgs, {
    ISSUE_NUMBER: '37',
    ISSUE_TITLE: 'Issue 37 title',
    BRANCH: 'sandcastle/issue-37',
    BASE_BRANCH: 'hgroup-ravi',
  });
});

test('runPlan returns a forced issue without creating planner host state', async () => {
  let tokenCalls = 0;
  let fetchIssueCalls = 0;
  let plannerCalls = 0;

  const issues = await runPlan({
    forcedIssue: 37,
    fetchIssueTitle: () => 'Seeded layout',
    resolveGitHubToken: () => {
      tokenCalls += 1;
      return 't';
    },
    fetchIssues: () => {
      fetchIssueCalls += 1;
      return READY_ISSUES;
    },
    run: (async () => {
      plannerCalls += 1;
      return {stdout: '', commits: [], iterations: []};
    }) as never,
  });

  assert.deepEqual(issues, [
    {number: 37, title: 'Seeded layout', branch: 'sandcastle/issue-37'},
  ]);
  assert.equal(tokenCalls, 0);
  assert.equal(fetchIssueCalls, 0);
  assert.equal(plannerCalls, 0);
});

test('runCycle gives Sandcastle the Compose-backed Docker-capable sandbox', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const worktreePath = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-worktree-'));
  t.after(() => rmSync(worktreePath, {recursive: true, force: true}));

  let observedSandbox: any;
  const createSandbox = async (options: any) => {
    observedSandbox = options.sandbox;
    assert.equal(options.sandbox.name, 'docker-compose');
    assert.deepEqual(options.sandbox.env, {GH_TOKEN: 'gh-token'});

    const sandbox = await options.sandbox.create({
      worktreePath,
      hostRepoPath: process.cwd(),
      mounts: [
        {
          hostPath: worktreePath,
          sandboxPath: '/home/agent/workspace',
        },
      ],
      env: options.sandbox.env,
    });
    await sandbox.close();
    return {
      branch: options.branch,
      worktreePath,
      run: async () => ({stdout: '', commits: [], iterations: []}),
      close: async () => ({}),
    };
  };

  await runCycle({
    forcedIssue: 37,
    fetchIssueTitle: () => 'Seeded layout',
    resolveGitHubToken: () => 'gh-token',
    resolveBaseBranch: () => 'hgroup-ravi',
    createSandbox: createSandbox as never,
  });

  assert.equal(observedSandbox.name, 'docker-compose');

  const composeRunCall = fakeDocker
    .readCalls()
    .find((call) => call.args[0] === 'compose' && call.args.includes('run'));
  assert.ok(composeRunCall, 'Expected docker compose run to start the agent.');
  assert.equal(composeProjectName(composeRunCall.args), MAIN_PROJECT_NAME);
  assert.ok(composeRunCall.args.includes('-e'));
  assert.ok(composeRunCall.args.includes('GH_TOKEN=gh-token'));
  assert.ok(composeRunCall.args.includes('HOME=/home/agent'));
  assert.ok(
    composeRunCall.args.includes(
      `${path.join(fakeHomePath!, '.codex', 'auth.json')}:/home/agent/.codex/auth.json:ro`,
    ),
  );
  assert.ok(
    composeRunCall.args.includes(
      `${path.join(fakeHomePath!, '.agents')}:/home/agent/.agents:ro`,
    ),
  );
  assert.doesNotMatch(composeRunCall.args.join('\n'), /\.codex-host/);
  assert.doesNotMatch(composeRunCall.args.join('\n'), /\.codex-shared/);

  const overrideText = composeRunCall.composeFiles?.[1]?.text ?? '';
  assert.match(overrideText, /  "docker":\n/);
  assert.match(overrideText, /target: "\/home\/agent\/workspace"/);
});

test('runCycle hands the planner only issues whose parent is the PRD', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: '<plan>{"issues":[]}</plan>', commits: [], iterations: []},
  });

  await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    prd: 50,
    fetchIssues: () => [
      {number: 51, title: 'child of 50', body: '## Parent\n\n#50'},
      {number: 52, title: 'also child of 50', body: '## Parent\n\n#50'},
      {number: 99, title: 'child of 7', body: '## Parent\n\n#7'},
    ],
    run: fn as never,
  });

  const planner = calls.find((c) => c.name === 'planner');
  assert.match(planner.promptArgs.ELIGIBLE_ISSUES, /#51/);
  assert.match(planner.promptArgs.ELIGIBLE_ISSUES, /#52/);
  assert.doesNotMatch(planner.promptArgs.ELIGIBLE_ISSUES, /#99/);
  assert.match(planner.promptArgs.PRD_CONTEXT, /#50/);
});

test('runCycle returns 0 without running the planner when no issue matches the PRD', async () => {
  const {fn, calls} = makeFakeRun({});

  const planned = await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    prd: 50,
    fetchIssues: () => [{number: 99, title: 'child of 7', body: '## Parent\n\n#7'}],
    run: fn as never,
  });

  assert.equal(planned, 0);
  assert.deepEqual(calls, []); // planner never ran
});

test('runCycle does not review or merge an issue whose implement produced no commits', async () => {
  // Matt's gate: review runs only when implement committed; an issue with no
  // commits is not reviewed and is not part of the merge set.
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: {stdout: '', commits: [], iterations: []},
  });

  const planned = await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
  });

  assert.equal(planned, 1); // an issue was planned and attempted
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner'], // no merge
  );
  assert.deepEqual(
    fakeSandbox.runCalls.map((c) => c.name),
    ['implement'], // no review
  );
});

test('runCycle runs the full plan→implement→review→merge flow for a completed issue', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: [], completionSignal: 'COMPLETE'},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [{sha: 'def'}], iterations: []},
  });

  const planned = await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
  });

  assert.equal(planned, 1);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'merge'],
  );
  assert.deepEqual(
    fakeSandbox.runCalls.map((c) => c.name),
    ['implement', 'review'],
  );

  const implement = fakeSandbox.runCalls.find((c) => c.name === 'implement');
  const review = fakeSandbox.runCalls.find((c) => c.name === 'review');
  const merge = calls.find((c) => c.name === 'merge');

  // Implement and review share one deterministic branch sandbox.
  assert.equal(fakeSandbox.createCalls.length, 1);
  assert.equal(fakeSandbox.createCalls[0].branch, 'sandcastle/issue-7');
  assert.equal(fakeSandbox.createCalls[0].baseBranch, 'hgroup-ravi');

  // Issue context threaded to implement (all four args).
  assert.deepEqual(implement.promptArgs, {
    ISSUE_NUMBER: '7',
    ISSUE_TITLE: 'Fix auth',
    BRANCH: 'sandcastle/issue-7',
    BASE_BRANCH: 'hgroup-ravi',
  });

  // The merged review prompt references number/branch/base but not the title.
  assert.deepEqual(review.promptArgs, {
    ISSUE_NUMBER: '7',
    BRANCH: 'sandcastle/issue-7',
    BASE_BRANCH: 'hgroup-ravi',
  });

  // The single merge agent runs in a merge-to-head worktree and receives the
  // completed branch and issue as Matt-style lists.
  assert.deepEqual(merge.branchStrategy, {type: 'merge-to-head'});
  assert.deepEqual(merge.promptArgs, {
    BRANCHES: '- sandcastle/issue-7',
    ISSUES: '- #7: Fix auth',
  });
});

test('runCycle reuses one issue sandbox for implement and review', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: []},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [{sha: 'def'}], iterations: []},
  });

  const planned = await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    streamLogs: true,
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
  });

  assert.equal(planned, 1);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'merge'],
  );
  assert.equal(fakeSandbox.createCalls.length, 1);
  assert.equal(fakeSandbox.createCalls[0].branch, 'sandcastle/issue-7');
  assert.equal(fakeSandbox.createCalls[0].baseBranch, 'hgroup-ravi');
  assert.deepEqual(
    fakeSandbox.createCalls[0].hooks.sandbox.onSandboxReady.map(
      (hook: {command: string}) => hook.command,
    ),
    ['npm ci', 'uv sync --locked'],
  );
  assert.equal(fakeSandbox.closeCount, 1);
  assert.deepEqual(
    fakeSandbox.runCalls.map((c) => c.name),
    ['implement', 'review'],
  );
  for (const call of fakeSandbox.runCalls) {
    assert.equal(call.logging.type, 'stdout');
    assert.equal(call.completionSignal, 'COMPLETE');
  }
});

test('runCycle keeps dependency hooks without the old Codex-home copy hook', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: []},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [], iterations: []},
  });

  await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
  });

  const hookCommands = (name: string) =>
    calls
      .find((call) => call.name === name)
      .hooks.sandbox.onSandboxReady.map((hook: {command: string}) => hook.command);

  assert.deepEqual(hookCommands('planner'), []);
  assert.deepEqual(
    fakeSandbox.createCalls[0].hooks.sandbox.onSandboxReady.map(
      (hook: {command: string}) => hook.command,
    ),
    ['npm ci', 'uv sync --locked'],
  );
  assert.deepEqual(hookCommands('merge'), ['npm ci', 'uv sync --locked']);
  assert.doesNotMatch(
    [
      ...calls.map((call) => JSON.stringify(call.hooks)),
      ...fakeSandbox.createCalls.map((call) => JSON.stringify(call.hooks)),
    ].join('\n'),
    /\.codex-host|codex-shared|rm -rf \/home\/agent\/\.codex/,
  );
});

test('runCycle threads PipelineConfig through every phase', async () => {
  const config = {
    projectName: 'sandcastle-custom-main',
    promptFiles: {
      plan: './custom-plan.md',
      implement: './custom-implement.md',
      review: './custom-review.md',
      merge: './custom-merge.md',
    },
    completionSignal: 'DONE',
    installCommands: [{command: 'custom install', timeoutMs: 123}],
    agents: {
      planner: {model: 'planner-model', effort: 'low'},
      worker: {model: 'worker-model', effort: 'high'},
    },
    maxParallel: 1,
    maxCycles: 4,
    phaseIterations: {
      plan: 2,
      implement: 3,
      review: 4,
      merge: 5,
    },
  } as const;
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: []},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [], iterations: []},
  });

  await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
    makeAgent: (spec) => spec as never,
    config,
  });

  const planner = calls.find((c) => c.name === 'planner');
  const merge = calls.find((c) => c.name === 'merge');
  const implement = fakeSandbox.runCalls.find((c) => c.name === 'implement');
  const review = fakeSandbox.runCalls.find((c) => c.name === 'review');

  assert.equal(planner.promptFile, './custom-plan.md');
  assert.equal(planner.maxIterations, 2);
  assert.equal(planner.completionSignal, 'DONE');
  assert.deepEqual(planner.agent, {model: 'planner-model', effort: 'low'});

  assert.equal(implement.promptFile, './custom-implement.md');
  assert.equal(implement.maxIterations, 3);
  assert.equal(implement.completionSignal, 'DONE');
  assert.deepEqual(implement.agent, {model: 'worker-model', effort: 'high'});

  assert.equal(review.promptFile, './custom-review.md');
  assert.equal(review.maxIterations, 4);
  assert.equal(review.completionSignal, 'DONE');
  assert.deepEqual(review.agent, {model: 'worker-model', effort: 'high'});

  assert.equal(merge.promptFile, './custom-merge.md');
  assert.equal(merge.maxIterations, 5);
  assert.equal(merge.completionSignal, 'DONE');
  assert.deepEqual(merge.agent, {model: 'worker-model', effort: 'high'});
  assert.deepEqual(fakeSandbox.createCalls[0].hooks.sandbox.onSandboxReady, [
    {command: 'custom install', timeoutMs: 123},
  ]);
});

test('runCycle processes multiple planned issues and merges them all in one pass', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {
      stdout: plan(
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
        {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
      ),
      commits: [],
      iterations: [],
    },
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: [], completionSignal: 'COMPLETE'},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [], iterations: []},
  });

  const planned = await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
  });

  assert.equal(planned, 2);

  // Batch phases implement all selected issues, then review all completed
  // implementations, then merge once.
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'merge'],
  );
  assert.deepEqual(
    fakeSandbox.runCalls.map((c) => c.name),
    ['implement', 'implement', 'review', 'review'],
  );

  const merge = calls.find((c) => c.name === 'merge');
  assert.deepEqual(merge.promptArgs, {
    BRANCHES: '- sandcastle/issue-7\n- sandcastle/issue-8',
    ISSUES: '- #7: Fix auth\n- #8: Add cache',
  });
});

test('runCycle runs the planner on gpt-5.4 and the work phases on gpt-5.5', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: [], completionSignal: 'COMPLETE'},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [], iterations: []},
  });

  await runCycle({
    resolveGitHubToken: () => 't',
    resolveBaseBranch: () => 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    createSandbox: fakeSandbox.fn as never,
    // Identity factory makes the chosen agent spec observable.
    makeAgent: (spec) => spec as never,
  });

  const agentFor = (name: string) => calls.find((c) => c.name === name).agent;
  const issueAgentFor = (name: string) =>
    fakeSandbox.runCalls.find((c) => c.name === name).agent;
  assert.deepEqual(agentFor('planner'), PLANNER_AGENT);
  assert.deepEqual(PLANNER_AGENT, {model: 'gpt-5.4', effort: 'medium'});
  assert.deepEqual(issueAgentFor('implement'), WORKER_AGENT);
  assert.deepEqual(issueAgentFor('review'), WORKER_AGENT);
  assert.deepEqual(agentFor('merge'), WORKER_AGENT);
  assert.deepEqual(WORKER_AGENT, {model: 'gpt-5.5', effort: 'medium'});
});

test('runCycles stops as soon as a cycle plans no issues', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: '<plan>{"issues":[]}</plan>', commits: [], iterations: []},
  });

  await runCycles(
    {
      resolveGitHubToken: () => 't',
      resolveBaseBranch: () => 'hgroup-ravi',
      fetchIssues: () => READY_ISSUES,
      run: fn as never,
    },
    5,
  );

  // The empty first cycle ends the loop; the planner runs exactly once.
  assert.deepEqual(
    calls.filter((c) => c.name === 'planner').length,
    1,
  );
});

test('runCycles loops up to maxCycles while issues remain unfinished', async () => {
  // The planner keeps returning an issue that never completes (no implement
  // commits), so each cycle plans work but merges nothing. The loop must stop at
  // the maxCycles cap rather than spinning forever.
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
  });
  const fakeSandbox = makeFakeCreateSandbox({
    implement: {stdout: '', commits: [], iterations: []},
  });

  await runCycles(
    {
      resolveGitHubToken: () => 't',
      resolveBaseBranch: () => 'hgroup-ravi',
      fetchIssues: () => READY_ISSUES,
      run: fn as never,
      createSandbox: fakeSandbox.fn as never,
    },
    3,
  );

  assert.equal(calls.filter((c) => c.name === 'planner').length, 3);
  assert.equal(calls.filter((c) => c.name === 'merge').length, 0);
  assert.equal(
    fakeSandbox.runCalls.filter((c) => c.name === 'implement').length,
    3,
  );
});
