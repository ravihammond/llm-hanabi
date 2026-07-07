import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { test, type TestContext } from 'node:test';

import {
  filterByParent,
  parentIssue,
  type ReadyIssue,
} from './issues.mts';
import { planSchema } from './plan-output.mts';

function sandcastleFile(filename: string): string {
  return path.join(process.cwd(), '.sandcastle', filename);
}

interface FakeDockerCall {
  readonly args: readonly string[];
  readonly cwd: string;
  readonly composeFiles?: readonly {
    readonly path: string;
    readonly text: string;
  }[];
}

interface FakeSandcastleCall {
  readonly args: readonly string[];
  readonly cwd: string;
}

function createMainMockLoader(): string {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-mock-'));
  const loaderPath = path.join(testRoot, 'loader.mjs');
  const sandcastlePath = path.join(testRoot, 'sandcastle.mjs');

  writeFileSync(
    sandcastlePath,
    `
import {appendFileSync, mkdtempSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';

const record = (event) => {
  appendFileSync(process.env.MAIN_MOCK_LOG, JSON.stringify(event) + '\\n');
  if (process.env.MAIN_SEQUENCE_LOG) {
    appendFileSync(process.env.MAIN_SEQUENCE_LOG, JSON.stringify(event) + '\\n');
  }
};

const loggingOptions = (options) => ({
  name: options.name,
  agent: options.agent,
  branchStrategy: options.branchStrategy,
  completionSignal: options.completionSignal,
  hooks: options.hooks,
  logging: options.logging,
  maxIterations: options.maxIterations,
  output: options.output,
  promptArgs: options.promptArgs,
  promptFile: options.promptFile,
  sandbox: options.sandbox === undefined
    ? undefined
    : {name: options.sandbox.name, env: options.sandbox.env},
});

export function codex(model, options) {
  return {type: 'codex', model, options};
}

export const Output = {
  object(options) {
    return {
      type: 'structured-output-object',
      tag: options.tag,
      hasSchema: options.schema !== undefined,
    };
  },
};

export async function run(options) {
  record({type: 'run', options: loggingOptions(options)});
  if (options.name === 'planner') {
    return {
      stdout: '',
      output: {issues: JSON.parse(process.env.MAIN_MOCK_PLAN_ISSUES ?? '[]')},
      commits: [],
      iterations: [],
    };
  }
  return {stdout: '', commits: [], iterations: []};
}

export async function createSandbox(options) {
  record({
    type: 'createSandbox',
    options: {
      branch: options.branch,
      baseBranch: options.baseBranch,
      hooks: options.hooks,
      sandbox: {name: options.sandbox.name, env: options.sandbox.env},
    },
  });

  if (process.env.MAIN_MOCK_TOUCH_SANDBOX_PROVIDER === '1') {
    const worktreePath = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-worktree-'));
    const handle = await options.sandbox.create({
      worktreePath,
      hostRepoPath: process.cwd(),
      mounts: [{hostPath: worktreePath, sandboxPath: '/home/agent/workspace'}],
      env: options.sandbox.env,
    });
    await handle.close();
    rmSync(worktreePath, {recursive: true, force: true});
  }

  return {
    branch: options.branch,
    worktreePath: '/tmp/fake-main-cli-sandbox',
    run: async (runOptions) => {
      record({type: 'sandboxRun', options: loggingOptions(runOptions)});
      if (runOptions.name === 'implement') {
        if (process.env.MAIN_MOCK_IMPLEMENT_DELAY_MS) {
          await new Promise((resolve) =>
            setTimeout(resolve, Number(process.env.MAIN_MOCK_IMPLEMENT_DELAY_MS)),
          );
        }
        const issue = runOptions.promptArgs.ISSUE_NUMBER;
        const commits = process.env.MAIN_MOCK_IMPLEMENT_COMMITS === '1'
          ? [{sha: 'impl-' + issue}]
          : [];
        return {stdout: '', commits, iterations: []};
      }
      if (runOptions.name === 'review') {
        const issue = runOptions.promptArgs.ISSUE_NUMBER;
        const commits = process.env.MAIN_MOCK_REVIEW_COMMITS === '1'
          ? [{sha: 'review-' + issue}]
          : [];
        return {stdout: '', commits, iterations: []};
      }
      return {stdout: '', commits: [], iterations: []};
    },
    close: async () => record({type: 'sandboxClose', branch: options.branch}),
  };
}
`,
    'utf8',
  );

  writeFileSync(
    loaderPath,
    `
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
`,
    'utf8',
  );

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
if (args[0] === 'submodule') {
  process.exit(0);
}
process.exit(1);
`,
    'utf8',
  );

  chmodSync(ghPath, 0o755);
  chmodSync(gitPath, 0o755);
  t.after(() => rmSync(testRoot, { recursive: true, force: true }));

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

function createFakeDocker(t: TestContext) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-docker-'));
  const dockerPath = path.join(testRoot, 'docker');
  const logPath = path.join(testRoot, 'docker.jsonl');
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
  JSON.stringify({
    type: 'dockerCli',
    args,
    cwd: process.cwd(),
    composeFiles: composeFiles.map((file) => ({
      path: file.path,
      text: readFileSync(file.path, 'utf8'),
    })),
  }) + '\\n',
);
if (process.env.MAIN_SEQUENCE_LOG) {
  appendFileSync(
    process.env.MAIN_SEQUENCE_LOG,
    JSON.stringify({type: 'dockerCli', args, cwd: process.cwd()}) + '\\n',
  );
}
if (
  args[0] === 'run' &&
  args.includes('--entrypoint') &&
  args.includes('sandcastle:llm-hanabi')
) {
  process.exit(process.env.FAKE_MAIN_IMAGE_READY === '0' ? 1 : 0);
}
process.exit(0);
`,
    'utf8',
  );
  chmodSync(dockerPath, 0o755);
  t.after(() => rmSync(testRoot, { recursive: true, force: true }));

  return {
    pathEntry: testRoot,
    logPath,
    readCalls: (): FakeDockerCall[] =>
      readFileSync(logPath, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line) as FakeDockerCall),
  };
}

function createFakeSandcastle(t: TestContext) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-cli-'));
  const sandcastlePath = path.join(testRoot, 'sandcastle');
  const logPath = path.join(testRoot, 'sandcastle.jsonl');
  writeFileSync(logPath, '', 'utf8');

  writeFileSync(
    sandcastlePath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');

const args = process.argv.slice(2);
appendFileSync(
  process.env.FAKE_MAIN_SANDCASTLE_LOG,
  JSON.stringify({args, cwd: process.cwd()}) + '\\n',
);
if (process.env.MAIN_SEQUENCE_LOG) {
  appendFileSync(
    process.env.MAIN_SEQUENCE_LOG,
    JSON.stringify({type: 'sandcastleCli', args, cwd: process.cwd()}) + '\\n',
  );
}
process.exit(0);
`,
    'utf8',
  );
  chmodSync(sandcastlePath, 0o755);
  t.after(() => rmSync(testRoot, { recursive: true, force: true }));

  return {
    pathEntry: testRoot,
    logPath,
    readCalls: (): FakeSandcastleCall[] =>
      readFileSync(logPath, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line) as FakeSandcastleCall),
  };
}

function composeProjectName(args: readonly string[]) {
  const flagIndex = args.indexOf('-p');
  assert.notEqual(flagIndex, -1, 'Expected docker compose to receive -p.');
  return args[flagIndex + 1];
}

function composeFiles(args: readonly string[]) {
  const files: string[] = [];
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === '-f') {
      files.push(args[i + 1]);
    }
  }
  return files;
}

function createMainCliHome(t: TestContext) {
  const homePath = mkdtempSync(path.join(tmpdir(), 'sandcastle-main-cli-home-'));
  mkdirSync(path.join(homePath, '.codex'), { recursive: true });
  mkdirSync(path.join(homePath, '.agents'), { recursive: true });
  writeFileSync(path.join(homePath, '.codex', 'auth.json'), '{}\n', 'utf8');
  t.after(() => rmSync(homePath, { recursive: true, force: true }));
  return homePath;
}

function readJsonl(pathname: string) {
  if (!existsSync(pathname)) {
    return [];
  }

  return readFileSync(pathname, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

function runMainCli(
  t: TestContext,
  args: readonly string[],
  options?: {
    readonly env?: Record<string, string>;
    readonly pathEntries?: readonly string[];
  },
) {
  const loaderPath = createMainMockLoader();
  const defaultDocker = createFakeDocker(t);
  const host = createFakeMainHost(t);
  const homePath = createMainCliHome(t);
  const logPath = path.join(path.dirname(loaderPath), 'events.jsonl');
  t.after(() => rmSync(path.dirname(loaderPath), { recursive: true, force: true }));

  const pathEntries = [
    ...(options?.pathEntries ?? []),
    defaultDocker.pathEntry,
    host.pathEntry,
    process.env.PATH ?? '',
  ];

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
        FAKE_MAIN_DOCKER_LOG: defaultDocker.logPath,
        FAKE_MAIN_IMAGE_READY: '1',
        ...options?.env,
        HOME: homePath,
        PATH: pathEntries.join(path.delimiter),
        MAIN_MOCK_LOG: logPath,
        MAIN_HOST_LOG: host.hostLogPath,
      },
    },
  );

  return {
    events: readJsonl(logPath),
    hostCalls: host.readCalls(),
    result,
  };
}

test('production CLI rejects unsupported smoke mode', (t) => {
  const { result } = runMainCli(t, ['--smoke']);

  assert.equal(result.status, 1);
  assert.equal(result.stdout, '');
  assert.match(result.stderr, /unknown option '--smoke'/);
});

test('production CLI rejects non-positive numeric options', (t) => {
  const prd = runMainCli(t, ['--prd', '0']).result;
  const iterations = runMainCli(t, ['--iterations', '0']).result;
  const parallelWorkers = runMainCli(t, ['--parallel-workers', '0']).result;

  assert.equal(prd.status, 1);
  assert.match(prd.stderr, /option '--prd <number>' argument '0' is invalid/);
  assert.equal(iterations.status, 1);
  assert.match(
    iterations.stderr,
    /option '--iterations <count>' argument '0' is invalid/,
  );
  assert.equal(parallelWorkers.status, 1);
  assert.match(
    parallelWorkers.stderr,
    /option '--parallel-workers <count>' argument '0' is invalid/,
  );
});

test('production CLI gives the planner filtered issues and structured output', (t) => {
  const { events, result } = runMainCli(t, [
    '--stdout',
    '--iterations',
    '1',
    '--prd',
    '50',
  ]);

  assert.equal(result.status, 0, result.stderr);
  const planner = events.find((event) => event.options.name === 'planner');
  assert.ok(planner);
  assert.deepEqual(planner.options.logging, { type: 'stdout' });
  assert.equal(planner.options.output.type, 'structured-output-object');
  assert.equal(planner.options.output.tag, 'plan');
  assert.equal(planner.options.output.hasSchema, true);
  assert.equal(planner.options.promptFile, sandcastleFile('plan-prompt.md'));
  assert.match(planner.options.promptArgs.PRD_CONTEXT, /#50/);
  assert.match(planner.options.promptArgs.ELIGIBLE_ISSUES, /#51/);
  assert.doesNotMatch(planner.options.promptArgs.ELIGIBLE_ISSUES, /#99/);
  assert.equal(
    planner.options.sandbox.env.COMPOSE_PROJECT_NAME,
    'sandcastle-llm-hanabi-main',
  );
  assert.equal(
    planner.options.sandbox.env.DOCKER_HOST,
    'unix:///run/sandcastle/docker.sock',
  );
  assert.equal(
    planner.options.sandbox.env.SANDCASTLE_AGENT_CONTAINER_NAME,
    'sandcastle-llm-hanabi-main-agent',
  );
});

test('production CLI runs one planner cycle by default', (t) => {
  const { events, result } = runMainCli(t, [], {
    env: {
      MAIN_MOCK_PLAN_ISSUES: '[]',
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'run')
      .map((event) => event.options.name),
    ['planner'],
  );
});

test('production CLI rebuilds the Sandcastle image before planner work when the image is stale', (t) => {
  const fakeDocker = createFakeDocker(t);
  const fakeSandcastle = createFakeSandcastle(t);
  const sequenceRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-main-sequence-'),
  );
  const sequencePath = path.join(sequenceRoot, 'sequence.jsonl');
  writeFileSync(sequencePath, '', 'utf8');
  t.after(() => rmSync(sequenceRoot, { recursive: true, force: true }));

  const { result } = runMainCli(t, ['--iterations', '1'], {
    pathEntries: [fakeDocker.pathEntry, fakeSandcastle.pathEntry],
    env: {
      FAKE_MAIN_DOCKER_LOG: fakeDocker.logPath,
      FAKE_MAIN_IMAGE_READY: '0',
      FAKE_MAIN_SANDCASTLE_LOG: fakeSandcastle.logPath,
      MAIN_MOCK_PLAN_ISSUES: '[]',
      MAIN_SEQUENCE_LOG: sequencePath,
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(fakeSandcastle.readCalls(), [
    {
      args: [
        'docker',
        'build-image',
        '--image-name',
        'sandcastle:llm-hanabi',
        '--dockerfile',
        '.sandcastle/Dockerfile',
      ],
      cwd: process.cwd(),
    },
  ]);
  const dockerImageCheck = fakeDocker
    .readCalls()
    .find(
      (call) =>
        call.args[0] === 'run' && call.args.includes('sandcastle:llm-hanabi'),
    );
  assert.ok(dockerImageCheck, 'Expected the main runner to check the Sandcastle image.');
  assert.ok(
    dockerImageCheck.args.some((arg) =>
      arg.endsWith('/.sandcastle/sandcastle-agent-start:/tmp/sandcastle-agent-start:ro'),
    ),
  );
  assert.ok(
    dockerImageCheck.args.some((arg) =>
      arg.endsWith('/.sandcastle/docker-socket-shim.mjs:/tmp/docker-socket-shim.mjs:ro'),
    ),
  );
  assert.deepEqual(
    readJsonl(sequencePath).map((event) => event.type),
    ['dockerCli', 'sandcastleCli', 'run'],
  );
});

test('production CLI forces a requested issue and bypasses the planner', (t) => {
  const { events, hostCalls, result } = runMainCli(t, ['--issue', '37']);

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement'],
  );
  assert.equal(
    events.some(
      (event) => event.type === 'run' && event.options.name === 'planner',
    ),
    false,
  );
  assert.deepEqual(
    events.find((event) => event.type === 'sandboxRun').options.promptArgs,
    {
      ISSUE_NUMBER: '37',
      ISSUE_TITLE: 'Forced issue title',
      BRANCH: 'sandcastle/issue-37',
      BASE_BRANCH: 'hgroup-ravi',
    },
  );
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

test('production CLI skips review and merge when implementation makes no commits', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement'],
  );
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    false,
  );
  assert.equal(result.stdout, '');
});

test('production CLI works planned issues serially and merges completed branches', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
        { number: 8, title: 'Add cache', branch: 'sandcastle/issue-8' },
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun' || event.options?.name === 'merge')
      .map((event) =>
        event.type === 'sandboxRun'
          ? `${event.options.name}:${event.options.promptArgs.ISSUE_NUMBER}`
          : event.options.name,
      ),
    ['implement:7', 'review:7', 'implement:8', 'review:8', 'merge'],
  );

  const merge = events.find(
    (event) => event.type === 'run' && event.options.name === 'merge',
  );
  const implement = events.find(
    (event) => event.type === 'sandboxRun' && event.options.name === 'implement',
  );
  const review = events.find(
    (event) => event.type === 'sandboxRun' && event.options.name === 'review',
  );
  assert.equal(implement.options.promptFile, sandcastleFile('implement-prompt.md'));
  assert.equal(review.options.promptFile, sandcastleFile('review-prompt.md'));
  assert.equal(merge.options.promptFile, sandcastleFile('merge-prompt.md'));
  assert.deepEqual(merge.options.branchStrategy, { type: 'merge-to-head' });
  assert.deepEqual(merge.options.promptArgs, {
    BRANCHES: '- sandcastle/issue-7\n- sandcastle/issue-8',
    ISSUES: '- #7: Fix auth\n- #8: Add cache',
  });
});

test('production CLI works planned issues in bounded parallel worker slots and merges in planner order', (t) => {
  const { events, result } = runMainCli(
    t,
    ['--iterations', '1', '--parallel-workers', '2'],
    {
      env: {
        MAIN_MOCK_IMPLEMENT_COMMITS: '1',
        MAIN_MOCK_REVIEW_COMMITS: '1',
        MAIN_MOCK_IMPLEMENT_DELAY_MS: '50',
        MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
          { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
          { number: 8, title: 'Add cache', branch: 'sandcastle/issue-8' },
          { number: 9, title: 'Tighten logs', branch: 'sandcastle/issue-9' },
        ]),
      },
    },
  );

  assert.equal(result.status, 0, result.stderr);
  const pipelineEvents = events
    .filter((event) => event.type === 'sandboxRun')
    .map((event) => `${event.options.name}:${event.options.promptArgs.ISSUE_NUMBER}`);
  assert.deepEqual(pipelineEvents.slice(0, 2), ['implement:7', 'implement:8']);
  assert.equal(
    pipelineEvents.indexOf('implement:9') > pipelineEvents.indexOf('review:7') ||
      pipelineEvents.indexOf('implement:9') > pipelineEvents.indexOf('review:8'),
    true,
  );

  const merge = events.find(
    (event) => event.type === 'run' && event.options.name === 'merge',
  );
  assert.ok(merge);
  assert.deepEqual(merge.options.promptArgs, {
    BRANCHES:
      '- sandcastle/issue-7\n- sandcastle/issue-8\n- sandcastle/issue-9',
    ISSUES: '- #7: Fix auth\n- #8: Add cache\n- #9: Tighten logs',
  });
});

test('production CLI uses a worker Docker project for a forced issue', (t) => {
  const fakeDocker = createFakeDocker(t);
  const { result } = runMainCli(t, ['--issue', '37'], {
    pathEntries: [fakeDocker.pathEntry],
    env: {
      FAKE_MAIN_DOCKER_LOG: fakeDocker.logPath,
      MAIN_MOCK_TOUCH_SANDBOX_PROVIDER: '1',
    },
  });

  assert.equal(result.status, 0, result.stderr);
  const composeRunCall = fakeDocker
    .readCalls()
    .find((call) => call.args[0] === 'compose' && call.args.includes('run'));
  assert.ok(composeRunCall, 'Expected docker compose run to start the agent.');
  assert.equal(composeProjectName(composeRunCall.args), 'sandcastle-llm-hanabi-worker-1');
  assert.ok(composeRunCall.args.includes('GH_TOKEN=gh-token'));
  assert.ok(composeRunCall.args.includes('DOCKER_HOST=unix:///run/sandcastle/docker.sock'));
  assert.ok(composeRunCall.args.includes('HOME=/home/agent'));
  const files = composeFiles(composeRunCall.args);
  assert.equal(files.length, 2);
  assert.match(files[1], /runtime\.override\.yaml$/);
  assert.match(composeRunCall.composeFiles?.[1]?.text ?? '', /group_add:\n      - "991"/);
  assert.doesNotMatch(composeRunCall.args.join(' '), /--group-add/);
});

test('production CLI gives parallel issue workers stable Docker identity', (t) => {
  const fakeDocker = createFakeDocker(t);
  const { result } = runMainCli(
    t,
    ['--iterations', '1', '--parallel-workers', '2'],
    {
      pathEntries: [fakeDocker.pathEntry],
      env: {
        FAKE_MAIN_DOCKER_LOG: fakeDocker.logPath,
        MAIN_MOCK_TOUCH_SANDBOX_PROVIDER: '1',
        MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
          { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
          { number: 8, title: 'Add cache', branch: 'sandcastle/issue-8' },
        ]),
      },
    },
  );

  assert.equal(result.status, 0, result.stderr);
  const composeRunCalls = fakeDocker
    .readCalls()
    .filter((call) => call.args[0] === 'compose' && call.args.includes('run'));
  assert.equal(composeRunCalls.length, 2);
  const workerRuns = composeRunCalls;
  assert.deepEqual(
    workerRuns.map((call) => composeProjectName(call.args)).sort(),
    ['sandcastle-llm-hanabi-worker-1', 'sandcastle-llm-hanabi-worker-2'],
  );
  assert.deepEqual(
    workerRuns
      .map((call) => call.args[call.args.indexOf('--name') + 1])
      .sort(),
    [
      'sandcastle-llm-hanabi-worker-1-agent',
      'sandcastle-llm-hanabi-worker-2-agent',
    ],
  );
  for (const call of workerRuns) {
    const worktreeMount = call.args.find((arg) =>
      /sandcastle-main-worktree-.*:.*sandcastle-main-worktree-/.test(arg),
    );
    assert.ok(worktreeMount, 'Expected worktree to be mounted at the host path.');
    const [hostPath, sandboxPath] = worktreeMount.split(':');
    assert.equal(sandboxPath, hostPath);
    assert.ok(call.args.includes('DOCKER_HOST=unix:///run/sandcastle/docker.sock'));
    assert.ok(
      call.args.some((arg) =>
        arg.startsWith('COMPOSE_PROJECT_NAME=sandcastle-llm-hanabi-worker-'),
      ),
    );
  }
});

test('parentIssue reads the number under the Parent section', () => {
  const body = '## Parent\n\n#50\n\n## What to build\n\nDo a thing.';
  assert.equal(parentIssue(body), 50);
});

test('parentIssue ignores issue refs outside the Parent section', () => {
  const body = '## Parent\n\n#50\n\n## Blocked by\n\n- #51\n- #52\n';
  assert.equal(parentIssue(body), 50);
});

test('parentIssue returns undefined when there is no Parent section', () => {
  const body = '## What to build\n\nA standalone issue.\n\n## Blocked by\n\n- #51';
  assert.equal(parentIssue(body), undefined);
});

test('filterByParent keeps only issues whose parent is the PRD', () => {
  const issues: ReadyIssue[] = [
    { number: 51, title: 'child of 50', body: '## Parent\n\n#50' },
    { number: 99, title: 'child of 7', body: '## Parent\n\n#7' },
    { number: 60, title: 'no parent', body: '## What to build\n\nstandalone' },
  ];

  assert.deepEqual(
    filterByParent(issues, 50).map((issue) => issue.number),
    [51],
  );
});

test('planSchema accepts structured planner output', async () => {
  const result = await planSchema['~standard'].validate({
    issues: [
      { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
    ],
  });

  assert.deepEqual(result, {
    value: {
      issues: [
        { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
      ],
    },
  });
});

test('planSchema rejects planner output without branch names', async () => {
  const result = await planSchema['~standard'].validate({
    issues: [{ number: 7, title: 'Fix auth' }],
  });

  assert.ok('issues' in result);
});
