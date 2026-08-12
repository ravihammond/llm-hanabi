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
import {appendFileSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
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
  idleTimeoutSeconds: options.idleTimeoutSeconds,
  logging: options.logging,
  maxIterations: options.maxIterations,
  output: options.output,
  promptArgs: options.promptArgs,
  promptFile: options.promptFile,
  preserveOnFailure: options.preserveOnFailure,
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
  if (process.env.MAIN_MOCK_FAIL_STAGE === options.name) {
    const error = new Error(options.name + ' failed');
    error.preservedWorktreePath = '/tmp/retained-' + options.name;
    throw error;
  }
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

  let reviewRunIndex = 0;
  let repairRunIndex = 0;
  let worktreeDirty = false;

  return {
    branch: options.branch,
    worktreePath: '/tmp/fake-main-cli-sandbox',
    run: async (runOptions) => {
      record({type: 'sandboxRun', options: loggingOptions(runOptions)});
      if (process.env.MAIN_MOCK_FAIL_STAGE === runOptions.name) {
        throw new Error(runOptions.name + ' failed');
      }
      if (runOptions.logging?.type === 'stdout') {
        process.stdout.write(runOptions.name + ' reusable sandbox output\\n');
      }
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
        worktreeDirty = process.env.MAIN_MOCK_IMPLEMENT_DIRTY === '1';
        return {
          stdout: '<promise>COMPLETE</promise>',
          completionSignal: process.env.MAIN_MOCK_IMPLEMENT_COMPLETE === '0'
            ? undefined
            : 'COMPLETE',
          commits,
          iterations: [],
        };
      }
      if (runOptions.name === 'review') {
        const configured = JSON.parse(
          process.env.MAIN_MOCK_REVIEW_RESULTS ?? '[]',
        )[reviewRunIndex++] ?? {};
        worktreeDirty = configured.dirty === true;
        return {
          stdout: configured.stdout ?? '<promise>COMPLETE</promise>',
          completionSignal: Object.hasOwn(configured, 'completionSignal')
            ? configured.completionSignal ?? undefined
            : 'COMPLETE',
          commits: configured.commits ?? [],
          iterations: [],
        };
      }
      if (runOptions.name === 'repair') {
        const issue = runOptions.promptArgs.ISSUE_NUMBER;
        const configured = JSON.parse(
          process.env.MAIN_MOCK_REPAIR_RESULTS ?? '[]',
        )[repairRunIndex++] ?? {};
        worktreeDirty = configured.dirty === true;
        return {
          stdout: configured.stdout ?? '<promise>COMPLETE</promise>',
          completionSignal: Object.hasOwn(configured, 'completionSignal')
            ? configured.completionSignal ?? undefined
            : 'COMPLETE',
          commits: configured.commits ?? [{sha: 'repair-' + issue}],
          iterations: [],
        };
      }
      return {stdout: '', commits: [], iterations: []};
    },
    exec: async (command) => {
      record({type: 'sandboxExec', command, branch: options.branch});
      return {
        stdout: worktreeDirty ? ' M src/example.ts\\n' : '',
        stderr: '',
        exitCode: 0,
      };
    },
    preserve: async () => record({type: 'sandboxPreserve', branch: options.branch}),
    close: async () => {
      record({type: 'sandboxClose', branch: options.branch});
      return process.env.MAIN_MOCK_CLOSE_PRESERVED === '1'
        ? {preservedWorktreePath: '/tmp/preserved-issue-worktree'}
        : {};
    },
  };
}

export async function createWorktree(options) {
  const worktreePath = '/tmp/fake-main-merge-worktree';
  record({
    type: 'createWorktree',
    options: {
      branchStrategy: options.branchStrategy,
      hooks: options.hooks,
    },
    worktreePath,
  });
  return {
    branch: 'sandcastle/merge-worktree',
    worktreePath,
    createSandbox: async (sandboxOptions) => {
      record({
        type: 'createMergeSandbox',
        options: {
          hooks: sandboxOptions.hooks,
          sandbox: {
            name: sandboxOptions.sandbox.name,
            env: sandboxOptions.sandbox.env,
          },
        },
        worktreePath,
      });
      return {
        branch: 'sandcastle/merge-worktree',
        worktreePath,
        run: async (runOptions) => {
          record({
            type: 'run',
            options: {
              ...loggingOptions(runOptions),
              branchStrategy: options.branchStrategy,
            },
          });
          if (process.env.MAIN_MOCK_FAIL_STAGE === runOptions.name) {
            throw new Error(runOptions.name + ' failed');
          }
          writeFileSync(process.env.MAIN_MERGED_STATE, 'merged\\n');
          return {stdout: '', commits: [], iterations: []};
        },
        preserve: async () =>
          record({type: 'mergeSandboxPreserve', worktreePath}),
        close: async () =>
          record({type: 'mergeSandboxClose', worktreePath}),
      };
    },
    close: async () => {
      record({type: 'mergeWorktreeClose', worktreePath});
      return {};
    },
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
if (process.env.MAIN_SEQUENCE_LOG && process.env.MAIN_LOG_GH_SEQUENCE === '1') {
  appendFileSync(
    process.env.MAIN_SEQUENCE_LOG,
    JSON.stringify({type: 'hostCli', command: 'gh', args}) + '\\n',
  );
}

if (args[0] === 'auth' && args[1] === 'token') {
  process.stdout.write('gh-token\\n');
  process.exit(0);
}
if (args[0] === 'issue' && args[1] === 'list') {
  process.stdout.write(JSON.stringify([
    {
      number: 50,
      title: 'PRD',
      body: '## What to build\\n\\nEverything',
      parent: null,
      blockedBy: {nodes: [], totalCount: 0},
      labels: [{name: 'ready-for-agent'}]
    },
    {
      number: 51,
      title: 'child of 50',
      body: '## Parent\\n\\n#50',
      parent: {number: 50},
      blockedBy: {nodes: [], totalCount: 0},
      labels: [{name: 'ready-for-agent'}],
      assignees: [{login: 'ravi'}]
    },
    {
      number: 52,
      title: 'Wayfinder child',
      body: '## Parent\\n\\n#50',
      parent: {number: 50},
      blockedBy: {nodes: [], totalCount: 0},
      labels: [{name: 'ready-for-agent'}, {name: 'wayfinder:task'}]
    },
    {
      number: 53,
      title: 'blocked child',
      body: '## Parent\\n\\n#50',
      parent: {number: 50},
      blockedBy: {nodes: [{number: 40, state: 'OPEN'}], totalCount: 1},
      labels: [{name: 'ready-for-agent'}]
    },
    {
      number: 54,
      title: 'child with closed blocker',
      body: '## Parent\\n\\n#50',
      parent: {number: 50},
      blockedBy: {nodes: [{number: 41, state: 'CLOSED'}], totalCount: 1},
      labels: [{name: 'ready-for-agent'}]
    },
    {
      number: 7,
      title: 'Fix auth',
      body: '## Parent\\n\\n#1',
      parent: {number: 1},
      blockedBy: {nodes: [], totalCount: 0},
      labels: [{name: 'ready-for-agent'}]
    },
    {
      number: 8,
      title: 'Add cache',
      body: '## Parent\\n\\n#1',
      parent: {number: 1},
      blockedBy: {nodes: [], totalCount: 0},
      labels: [{name: 'ready-for-agent'}]
    },
    {
      number: 9,
      title: 'Tighten logs',
      body: '## Parent\\n\\n#1',
      parent: {number: 1},
      blockedBy: {nodes: [], totalCount: 0},
      labels: [{name: 'ready-for-agent'}]
    },
    {
      number: 99,
      title: 'child of 7',
      body: '## Parent\\n\\n#7',
      parent: {number: 7},
      blockedBy: {nodes: [], totalCount: 0},
      labels: [{name: 'ready-for-agent'}]
    }
  ]));
  process.exit(0);
}
if (args[0] === 'issue' && args[1] === 'view') {
  if (args.includes('body')) {
    process.stdout.write('No parent issue.\\n');
    process.exit(0);
  }
  process.stdout.write('Forced issue title\\n');
  process.exit(0);
}
if (args[0] === 'issue' && args[1] === 'close') {
  process.exit(0);
}
process.exit(1);
`,
    'utf8',
  );

  writeFileSync(
    gitPath,
    `#!/usr/bin/env node
const {appendFileSync, existsSync, mkdirSync} = require('node:fs');
const processArgs = process.argv.slice(2);
let commandIndex = 0;
while (processArgs[commandIndex] === '-c') {
  commandIndex += 2;
}
const args = processArgs.slice(commandIndex);
const cwd = process.cwd();
const parentBase = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
const parentResult = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
const childBase = '1111111111111111111111111111111111111111';
const childResult = '2222222222222222222222222222222222222222';
const merged = existsSync(process.env.MAIN_MERGED_STATE);
appendFileSync(
  process.env.MAIN_HOST_LOG,
  JSON.stringify({
    command: 'git',
    args,
    gitTimeoutMs: process.env.SANDCASTLE_GIT_TIMEOUT_MS,
  }) + '\\n',
);
if (process.env.MAIN_SEQUENCE_LOG) {
  appendFileSync(
    process.env.MAIN_SEQUENCE_LOG,
    JSON.stringify({type: 'hostCli', command: 'git', args}) + '\\n',
  );
}

if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === 'ls-tree'
) {
  if (process.cwd().includes('vendor/example')) {
    process.exit(0);
  }
  const refIndex = args.indexOf('-z') + 1;
  const ref = refIndex > 0 ? args[refIndex] : args[1];
  if (
    process.env.MAIN_MOCK_SUBMODULE_DELETE === '1' &&
    (ref === 'sandcastle/issue-7' ||
      (process.env.MAIN_MOCK_RETAIN_DELETED !== '1' &&
        (ref === parentResult || (ref === 'HEAD' && merged))) ||
      (ref === parentResult && !merged))
  ) {
    process.exit(0);
  }
  const sha =
    ref === 'sandcastle/issue-7' ||
    ref === parentResult ||
    (ref === 'HEAD' && merged)
      ? childResult
      : childBase;
  process.stdout.write('160000 commit ' + sha + '\\tvendor/example\\0');
  process.exit(0);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === 'config' && args.includes('--get-regexp')
) {
  if (process.cwd().includes('vendor/example')) {
    process.exit(0);
  }
  process.stdout.write(
    'submodule.generic.path\\nvendor/example\\0' +
    'submodule.generic.url\\nhttps://example.test/generic.git\\0',
  );
  process.exit(0);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === 'config' && args.includes('--blob') && args.includes('--get')
) {
  process.stdout.write('https://example.test/generic.git\\n');
  process.exit(0);
}
if (args[0] === 'ls-tree') {
  process.exit(0);
}
if (args[0] === 'status' && args[1] === '--porcelain') {
  process.stdout.write(process.env.MAIN_MOCK_GIT_STATUS ?? '');
  process.exit(0);
}
if (args[0] === 'rev-parse' && args[1] === '--git-common-dir') {
  process.stdout.write('.git\\n');
  process.exit(0);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === 'cat-file' && args[1] === '-e'
) {
  const blob = args[2] ?? '';
  if (
    process.env.MAIN_MOCK_SUBMODULE_DELETE === '1' &&
    (blob.startsWith('sandcastle/issue-7:') ||
      (process.env.MAIN_MOCK_RETAIN_DELETED !== '1' &&
        (blob.startsWith(parentResult + ':') ||
          (blob.startsWith('HEAD:') && merged))) ||
      (blob.startsWith(parentResult + ':') && !merged))
  ) {
    process.exit(1);
  }
  process.exit(0);
}
if (args[0] === 'cat-file' && args[1] === '-e') {
  process.exit(1);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === '--git-dir' && args.includes('rev-parse')
) {
  process.stdout.write('2222222222222222222222222222222222222222\\n');
  process.exit(0);
}
if (args[0] === '--git-dir' && args.includes('update-ref')) {
  process.exit(0);
}
if (process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' && args[0] === 'clone') {
  mkdirSync(args.at(-1), {recursive: true});
  process.exit(0);
}
if (args[0] === 'clone') {
  mkdirSync(args.at(-1), {recursive: true});
  process.exit(0);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_FAIL === args[0] ||
  (process.env.MAIN_MOCK_SUBMODULE_FAIL === 'fetch-sha' &&
    args[0] === 'fetch' && args.at(-1) === '2222222222222222222222222222222222222222')
) {
  console.error('simulated nested integration failure');
  process.exit(1);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === 'rev-parse' && args[1] === 'HEAD'
) {
  if (
    cwd.includes('sandcastle-submodule-merge') ||
    cwd.includes('sandcastle-submodule-reachability') ||
    cwd.includes('vendor/example')
  ) {
    process.stdout.write(childResult + '\\n');
  } else {
    process.stdout.write((merged ? parentResult : parentBase) + '\\n');
  }
  process.exit(0);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === 'rev-parse' && args[1] === 'refs/sandcastle/verified'
) {
  process.stdout.write('2222222222222222222222222222222222222222\\n');
  process.exit(0);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  args[0] === 'ls-remote'
) {
  process.stdout.write(
    '2222222222222222222222222222222222222222\\t' + args.at(-1) + '\\n',
  );
  process.exit(0);
}
if (args[0] === 'rev-parse' && args[1] === '--abbrev-ref' && args[2] === 'HEAD') {
  process.stdout.write('hgroup-ravi\\n');
  process.exit(0);
}
if (args[0] === 'rev-parse' && args[1] === 'HEAD') {
  process.stdout.write((merged ? parentResult : parentBase) + '\\n');
  process.exit(0);
}
if (args[0] === 'rev-parse' && args[1] === 'sandcastle/issue-7') {
  process.stdout.write(parentResult + '\\n');
  process.exit(0);
}
if (
  args[0] === 'config' &&
  args[1] === '--get' &&
  args[2] === 'branch.hgroup-ravi.remote'
) {
  process.stdout.write('origin\\n');
  process.exit(0);
}
if (
  args[0] === 'config' &&
  args[1] === '--get' &&
  args[2] === 'branch.hgroup-ravi.merge'
) {
  process.stdout.write('refs/heads/hgroup-ravi\\n');
  process.exit(0);
}
if (args[0] === 'remote' && args[1] === 'get-url') {
  process.stdout.write('https://example.test/parent.git\\n');
  process.exit(0);
}
if (args[0] === 'rev-list' && args[1] === '--count') {
  process.stdout.write(process.env.MAIN_MOCK_BRANCH_AHEAD === '1' ? '1\\n' : '0\\n');
  process.exit(0);
}
if (args[0] === 'diff') {
  if (process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1') {
    process.stdout.write(
      ':160000 160000 1111111111111111111111111111111111111111 ' +
      '2222222222222222222222222222222222222222 M\\0vendor/example\\0',
    );
  }
  process.exit(0);
}
if (args[0] === 'merge-base' && args[1] === '--is-ancestor') {
  process.exit(0);
}
if (args[0] === 'branch' && args[1] === '--delete') {
  process.exit(0);
}
const submoduleIndex = args.indexOf('submodule');
if (submoduleIndex >= 0) {
  const submoduleCommand = args[submoduleIndex + 1];
  if (
    process.env.MAIN_MOCK_PARENT_FAIL === 'submodule-update' &&
    submoduleCommand === 'update'
  ) {
    console.error('simulated parent recursive verification failure');
    process.exit(1);
  }
  if (
    process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
    submoduleCommand === 'update'
  ) {
    mkdirSync(require('node:path').join(cwd, 'vendor/example'), {
      recursive: true,
    });
  }
  process.exit(0);
}
if (
  process.env.MAIN_MOCK_PARENT_FAIL === 'push' &&
  args[0] === 'push' &&
  args.includes('HEAD:refs/heads/hgroup-ravi')
) {
  console.error('simulated parent push failure');
  process.exit(1);
}
if (
  process.env.MAIN_MOCK_SUBMODULE_HANDOFF === '1' &&
  ['config', 'fetch', 'checkout', 'merge', 'push', 'init', 'update-ref'].includes(args[0])
) {
  process.exit(0);
}
if (['config', 'fetch', 'checkout', 'merge', 'push', 'init', 'update-ref'].includes(args[0])) {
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
if (
  args[0] === 'exec' &&
  args.some((arg) => arg.includes('SANDCASTLE_CANONICAL_DIRECTORY'))
) {
  process.stdout.write(args.at(-1) + '\\0');
  process.exit(0);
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

function createMockSubmoduleHandoff(t: TestContext) {
  const root = path.join(process.cwd(), '.sandcastle', 'submodule-handoffs');
  const manifestPath = path.join(
    root,
    'manifests',
    'main-test-' + process.pid + '-' + Date.now() + '.json',
  );
  const durableRepo = path.join(root, 'repositories', 'vendor%2Fexample.git');
  mkdirSync(path.dirname(manifestPath), {recursive: true});
  mkdirSync(durableRepo, {recursive: true});
  writeFileSync(
    manifestPath,
    JSON.stringify({
      version: 1,
      branch: 'sandcastle/issue-7',
      entries: [{
        path: 'vendor/example',
        configuredUrl: 'https://example.test/generic.git',
        rawUrl: 'https://example.test/generic.git',
        baseSha: '1111111111111111111111111111111111111111',
        resultSha: '2222222222222222222222222222222222222222',
        durableRepo,
        durableRef: 'refs/sandcastle/handoffs/test',
      }],
    }) + '\n',
    'utf8',
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  return {manifestPath, durableRepo, root};
}

function createMockDeletionHandoff(t: TestContext) {
  const root = path.join(process.cwd(), '.sandcastle', 'submodule-handoffs');
  const manifestPath = path.join(
    root,
    'manifests',
    `main-delete-${process.pid}-${Date.now()}.json`,
  );
  mkdirSync(path.dirname(manifestPath), {recursive: true});
  writeFileSync(
    manifestPath,
    JSON.stringify({
      version: 2,
      handoffId: `delete-${process.pid}-${Date.now()}`,
      branch: 'sandcastle/issue-7',
      root: {
        baseSha: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        resultSha: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
      },
      entries: [
        {
          path: 'vendor/example',
          pathChain: ['vendor/example'],
          relativePath: 'vendor/example',
          depth: 1,
          configuredUrl: 'https://example.test/generic.git',
          rawUrl: 'https://example.test/generic.git',
          baseSha: '1111111111111111111111111111111111111111',
          deleted: true,
        },
      ],
    }) + '\n',
    'utf8',
  );
  t.after(() => rmSync(root, {recursive: true, force: true}));
  return {manifestPath};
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
  const mergedStatePath = path.join(path.dirname(loaderPath), 'merged-state');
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
        MAIN_MERGED_STATE: mergedStatePath,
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

test('production CLI refuses to start with uncommitted changes', (t) => {
  const {events, hostCalls, result} = runMainCli(t, [], {
    env: {
      MAIN_MOCK_GIT_STATUS: ' M src/example.ts\n?? notes.txt\n',
    },
  });

  assert.equal(result.status, 1);
  assert.match(result.stderr, /Repository must be clean before running Sandcastle/);
  assert.deepEqual(events, []);
  assert.deepEqual(
    hostCalls.map((call) => [call.command, ...call.args]),
    [['git', 'status', '--porcelain']],
  );
});

test('production CLI rejects non-positive numeric options', (t) => {
  const prd = runMainCli(t, ['--prd', '0']).result;
  const iterations = runMainCli(t, ['--iterations', '0']).result;
  const maxRepairCycles = runMainCli(t, ['--max-repair-cycles', '0']).result;
  const parallelWorkers = runMainCli(t, ['--parallel-workers', '0']).result;
  const gitTimeout = runMainCli(t, ['--git-timeout', '0']).result;

  assert.equal(prd.status, 1);
  assert.match(prd.stderr, /option '--prd <number>' argument '0' is invalid/);
  assert.equal(iterations.status, 1);
  assert.match(
    iterations.stderr,
    /option '--iterations <count>' argument '0' is invalid/,
  );
  assert.equal(maxRepairCycles.status, 1);
  assert.match(
    maxRepairCycles.stderr,
    /option '--max-repair-cycles <count>' argument '0' is invalid/,
  );
  assert.equal(parallelWorkers.status, 1);
  assert.match(
    parallelWorkers.stderr,
    /option '--parallel-workers <count>' argument '0' is invalid/,
  );
  assert.equal(gitTimeout.status, 1);
  assert.match(
    gitTimeout.stderr,
    /option '--git-timeout <seconds>' argument '0' is invalid/,
  );
});

test('production CLI threads its configurable Git deadline through every host Git process', (t) => {
  const {hostCalls, result} = runMainCli(
    t,
    ['--iterations', '1', '--git-timeout', '17'],
    {
      env: {
        MAIN_MOCK_IMPLEMENT_COMMITS: '1',
        MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
          {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
        ]),
      },
    },
  );

  assert.equal(result.status, 0, result.stderr);
  const gitCalls = hostCalls.filter((call) => call.command === 'git');
  assert.ok(gitCalls.length > 0);
  assert.ok(
    gitCalls.every(
      (call: {readonly gitTimeoutMs?: string}) =>
        call.gitTimeoutMs === '17000',
    ),
  );
});

test('production CLI serializes the parent merge and publication transaction across processes', (t) => {
  const transactionLock = path.join(
    process.cwd(),
    '.git',
    'sandcastle-parent-transaction.sandcastle-lock',
  );
  mkdirSync(transactionLock);
  writeFileSync(
    path.join(transactionLock, 'owner.json'),
    JSON.stringify({
      pid: process.pid,
      createdAt: new Date().toISOString(),
      nonce: 'independent-live-sandcastle-process',
    }) + '\n',
    'utf8',
  );
  t.after(() => rmSync(transactionLock, {recursive: true, force: true}));

  const {events, hostCalls, result} = runMainCli(
    t,
    ['--iterations', '1', '--git-timeout', '1'],
    {
      env: {
        MAIN_MOCK_IMPLEMENT_COMMITS: '1',
        MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
          {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
        ]),
      },
    },
  );

  assert.equal(result.status, 1);
  assert.match(
    result.stderr,
    /timed out.*Sandcastle parent publication transaction/i,
  );
  assert.equal(
    events.some((event) => event.type === 'createMergeSandbox'),
    false,
  );
  assert.equal(
    hostCalls.some(
      (call) =>
        call.command === 'gh' &&
        call.args[0] === 'issue' &&
        call.args[1] === 'close',
    ),
    false,
  );
});

test('production CLI forwards a custom idle timeout to every agent phase', (t) => {
  const {events, result} = runMainCli(
    t,
    ['--iterations', '1', '--idle-timeout', '2400'],
    {
      env: {
        MAIN_MOCK_IMPLEMENT_COMMITS: '1',
        MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
          {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
        ]),
      },
    },
  );

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter(
        (event) =>
          (event.type === 'run' || event.type === 'sandboxRun') &&
          ['planner', 'implement', 'review', 'merge'].includes(
            event.options.name,
          ),
      )
      .map((event) => [
        event.options.name,
        event.options.idleTimeoutSeconds,
      ]),
    [
      ['planner', 2400],
      ['implement', 2400],
      ['review', 2400],
      ['merge', 2400],
    ],
  );
});

test('production CLI defaults every agent phase to a 1800-second idle timeout', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter(
        (event) =>
          (event.type === 'run' || event.type === 'sandboxRun') &&
          ['planner', 'implement', 'review', 'merge'].includes(
            event.options.name,
          ),
      )
      .map((event) => [
        event.options.name,
        event.options.idleTimeoutSeconds,
      ]),
    [
      ['planner', 1800],
      ['implement', 1800],
      ['review', 1800],
      ['merge', 1800],
    ],
  );
});

test('production CLI gives the planner filtered issues and structured output', (t) => {
  const { events, hostCalls, result } = runMainCli(t, [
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
  assert.equal(planner.options.preserveOnFailure, true);
  assert.equal(planner.options.promptFile, sandcastleFile('plan-prompt.md'));
  assert.equal(planner.options.promptArgs.PARALLEL_WORKERS, '1');
  assert.match(planner.options.promptArgs.PRD_CONTEXT, /#50/);
  assert.match(planner.options.promptArgs.ELIGIBLE_ISSUES, /#51/);
  assert.match(planner.options.promptArgs.ELIGIBLE_ISSUES, /#54/);
  assert.doesNotMatch(planner.options.promptArgs.ELIGIBLE_ISSUES, /#50/);
  assert.doesNotMatch(planner.options.promptArgs.ELIGIBLE_ISSUES, /#52/);
  assert.doesNotMatch(planner.options.promptArgs.ELIGIBLE_ISSUES, /#53/);
  assert.doesNotMatch(planner.options.promptArgs.ELIGIBLE_ISSUES, /#99/);
  const issueList = hostCalls.find(
    (call) => call.command === 'gh' && call.args[0] === 'issue' && call.args[1] === 'list',
  );
  assert.ok(issueList);
  assert.ok(issueList.args.includes('number,title,body,parent,blockedBy,labels'));
  assert.equal(issueList.args.includes('--assignee'), false);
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

test('production CLI implements the sole eligible issue without a planner', (t) => {
  const {events, result} = runMainCli(t, ['--prd', '7'], {
    env: {MAIN_MOCK_IMPLEMENT_COMMITS: '1'},
  });

  assert.equal(result.status, 0, result.stderr);
  assert.equal(
    events.some(
      (event) => event.type === 'run' && event.options.name === 'planner',
    ),
    false,
  );
  assert.deepEqual(
    events.find(
      (event) => event.type === 'sandboxRun' && event.options.name === 'implement',
    )?.options.promptArgs,
    {
      ISSUE_NUMBER: '99',
      ISSUE_TITLE: 'child of 7',
      BRANCH: 'sandcastle/issue-99',
      BASE_BRANCH: 'hgroup-ravi',
    },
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

test('production CLI defaults planned work to one issue', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7},
        {number: 8},
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter(
        (event) =>
          event.type === 'sandboxRun' && event.options.name === 'implement',
      )
      .map((event) => event.options.promptArgs.ISSUE_NUMBER),
    ['7'],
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
  assert.ok(
    dockerImageCheck.args.some((arg) =>
      arg.includes('codex --version >/dev/null'),
    ),
    'Expected image readiness to verify that Codex starts.',
  );
  assert.deepEqual(
    readJsonl(sequencePath).map((event) => event.type),
    ['hostCli', 'dockerCli', 'sandcastleCli', 'run'],
  );
});

test('production CLI forces a requested issue and bypasses the planner', (t) => {
  const {events, hostCalls, result} = runMainCli(t, ['--issue', '37'], {
    env: {MAIN_MOCK_IMPLEMENT_COMMITS: '1'},
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement', 'review'],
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

test('production CLI reconstructs planned issue metadata from GitHub', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        { number: 51, title: 'Invented title', branch: 'invented/branch' },
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  const createSandbox = events.find((event) => event.type === 'createSandbox');
  const implement = events.find(
    (event) => event.type === 'sandboxRun' && event.options.name === 'implement',
  );
  assert.equal(createSandbox.options.branch, 'sandcastle/issue-51');
  assert.deepEqual(implement.options.promptArgs, {
    ISSUE_NUMBER: '51',
    ISSUE_TITLE: 'child of 50',
    BRANCH: 'sandcastle/issue-51',
    BASE_BRANCH: 'hgroup-ravi',
  });
});

test('production CLI rejects planner numbers outside the candidate map', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([{ number: 404 }]),
    },
  });

  assert.equal(result.status, 1);
  assert.match(result.stderr, /Planner selected ineligible issue #404/);
  assert.equal(
    events.some(
      (event) => event.type === 'createSandbox' || event.type === 'sandboxRun',
    ),
    false,
  );
});

test('production CLI preserves an implementation with no committed work', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
      ]),
    },
  });

  assert.equal(result.status, 1);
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
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.equal(
    events.some((event) => event.type === 'sandboxClose'),
    false,
  );
  assert.match(result.stderr, /Implement made no commit/);
});

test('production CLI preserves an implementation that omits its completion signal', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMPLETE: '0',
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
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
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.match(result.stderr, /Implement did not emit COMPLETE/);
});

test('production CLI preserves a dirty completed implementation before review', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_IMPLEMENT_DIRTY: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement'],
  );
  assert.ok(
    events.some(
      (event) =>
        event.type === 'sandboxExec' && event.command === 'git status --porcelain',
    ),
  );
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.match(result.stderr, /Implement left a dirty worktree/);
});

test('production CLI preserves a review with neither completion nor findings', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        {stdout: '', completionSignal: null},
      ]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement', 'review'],
  );
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    false,
  );
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.match(result.stderr, /Review returned an invalid protocol outcome/);
});

test('production CLI preserves an ambiguous review with multiple findings outcomes', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        {
          stdout: [
            '<findings>1. First finding.</findings>',
            '<findings>1. Second finding.</findings>',
          ].join('\n'),
          completionSignal: null,
        },
      ]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement', 'review'],
  );
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.match(result.stderr, /Review returned an invalid protocol outcome/);
});

test('production CLI preserves a review that creates a commit', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        {
          stdout: '<promise>COMPLETE</promise>',
          completionSignal: 'COMPLETE',
          commits: [{sha: 'review-7'}],
        },
      ]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    false,
  );
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.match(result.stderr, /Review modified history/);
});

test('production CLI preserves a dirty review instead of merging it', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        {
          stdout: '<promise>COMPLETE</promise>',
          completionSignal: 'COMPLETE',
          dirty: true,
        },
      ]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    false,
  );
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.match(result.stderr, /Review left a dirty worktree/);
});

test('production CLI rejects a passing review when sandbox close preserves dirty work', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_CLOSE_PRESERVED: '1',
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.ok(events.some((event) => event.type === 'sandboxClose'));
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    false,
  );
  assert.match(result.stderr, /Issue sandbox remained dirty at/);
});

test('production CLI repairs review findings and requires a fresh passing review', (t) => {
  const findings = '1. Add the missing authorization check.';
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        {
          stdout: `<findings>\n${findings}\n</findings>`,
          completionSignal: null,
        },
        {
          stdout: '<promise>COMPLETE</promise>',
          completionSignal: 'COMPLETE',
        },
      ]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement', 'review', 'repair', 'review'],
  );
  const repair = events.find(
    (event) => event.type === 'sandboxRun' && event.options.name === 'repair',
  );
  assert.equal(repair.options.promptFile, sandcastleFile('repair-prompt.md'));
  assert.deepEqual(repair.options.promptArgs, {
    ISSUE_NUMBER: '7',
    ISSUE_TITLE: 'Fix auth',
    BRANCH: 'sandcastle/issue-7',
    BASE_BRANCH: 'hgroup-ravi',
    FINDINGS: findings,
  });
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    true,
  );
});

test('production CLI rechecks a clean repair without a completion signal or commit', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        {
          stdout: '<findings>1. Repair the authorization check.</findings>',
          completionSignal: null,
        },
        {
          stdout: '<promise>COMPLETE</promise>',
          completionSignal: 'COMPLETE',
        },
      ]),
      MAIN_MOCK_REPAIR_RESULTS: JSON.stringify([
        {stdout: 'Repair pass finished.', completionSignal: null, commits: []},
      ]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement', 'review', 'repair', 'review'],
  );
});

test('production CLI preserves a dirty completed repair before re-review', (t) => {
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        {
          stdout: '<findings>1. Repair the authorization check.</findings>',
          completionSignal: null,
        },
      ]),
      MAIN_MOCK_REPAIR_RESULTS: JSON.stringify([{dirty: true}]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement', 'review', 'repair'],
  );
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.match(result.stderr, /Repair left a dirty worktree/);
});

test('production CLI accepts a custom maximum repair-cycle count', (t) => {
  const reviewFinding = {
    stdout: '<findings>1. The acceptance requirement is still unmet.</findings>',
    completionSignal: null,
  };
  const {events, hostCalls, result} = runMainCli(t, [
    '--iterations',
    '1',
    '--max-repair-cycles',
    '3',
  ], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify([
        reviewFinding,
        reviewFinding,
        reviewFinding,
        reviewFinding,
      ]),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.name),
    ['implement', 'review', 'repair', 'review', 'repair', 'review', 'repair', 'review'],
  );
  assert.ok(events.some((event) => event.type === 'sandboxPreserve'));
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    false,
  );
  assert.equal(
    hostCalls.some(
      (call) =>
        call.command === 'gh' &&
        call.args[0] === 'issue' &&
        call.args[1] === 'close',
    ),
    false,
  );
  assert.match(result.stderr, /Review did not converge after 3 repair cycles/);
});

test('production CLI defaults to ten repair cycles', (t) => {
  const reviewFinding = {
    stdout: '<findings>1. The acceptance requirement is still unmet.</findings>',
    completionSignal: null,
  };
  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_REVIEW_RESULTS: JSON.stringify(
        Array.from({length: 11}, () => reviewFinding),
      ),
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.equal(
    events.filter(
      (event) =>
        event.type === 'sandboxRun' && event.options.name === 'repair',
    ).length,
    10,
  );
  assert.match(result.stderr, /Review did not converge after 10 repair cycles/);
});

test('production CLI resumes review and merge when the issue branch already has commits', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_BRANCH_AHEAD: '1',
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
    ['implement', 'review'],
  );
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    true,
  );
});

test('production CLI streams implement and review output with --stdout', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1', '--stdout'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
      ]),
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /implement reusable sandbox output/);
  assert.match(result.stdout, /review reusable sandbox output/);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxRun')
      .map((event) => event.options.logging),
    [{ type: 'stdout' }, { type: 'stdout' }],
  );
});

test('production CLI works the first planned issue and merges its completed branch', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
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
    ['implement:7', 'review:7', 'merge'],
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
  assert.equal(merge.options.preserveOnFailure, undefined);
  assert.ok(events.some((event) => event.type === 'createMergeSandbox'));
  assert.ok(events.some((event) => event.type === 'mergeSandboxClose'));
  assert.ok(events.some((event) => event.type === 'mergeWorktreeClose'));
  assert.deepEqual(merge.options.promptArgs, {
    BRANCHES: '- sandcastle/issue-7',
    ISSUES: '- #7: Fix auth',
    SUBMODULES: '(none)',
  });
});

test('production CLI publishes changed submodules before parent merge and closes issues after fresh verification', (t) => {
  const {manifestPath} = createMockSubmoduleHandoff(t);
  const sequenceRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-main-submodule-order-'),
  );
  const sequencePath = path.join(sequenceRoot, 'sequence.jsonl');
  writeFileSync(sequencePath, '', 'utf8');
  t.after(() => rmSync(sequenceRoot, {recursive: true, force: true}));

  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_BRANCH_AHEAD: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Generic nested change', branch: 'sandcastle/issue-7'},
      ]),
      MAIN_MOCK_SUBMODULE_HANDOFF: '1',
      MAIN_LOG_GH_SEQUENCE: '1',
      MAIN_SEQUENCE_LOG: sequencePath,
    },
  });

  assert.equal(result.status, 0, result.stderr);
  const sequence = readJsonl(sequencePath);
  const pushIndex = sequence.findIndex(
    (event) => event.type === 'hostCli' && event.command === 'git' && event.args[0] === 'push',
  );
  const mergeIndex = sequence.findIndex(
    (event) => event.type === 'run' && event.options.name === 'merge',
  );
  const freshUpdateIndex = sequence.findIndex(
    (event) => {
      if (event.type !== 'hostCli' || event.command !== 'git') return false;
      const submoduleIndex = event.args.indexOf('submodule');
      return (
        submoduleIndex >= 0 &&
        event.args[submoduleIndex + 1] === 'update'
      );
    },
  );
  const parentPushIndex = sequence.findIndex(
    (event) =>
      event.type === 'hostCli' &&
      event.command === 'git' &&
      event.args[0] === 'push' &&
      event.args.includes('HEAD:refs/heads/hgroup-ravi'),
  );
  const remoteCloneIndex = sequence.findIndex(
    (event) =>
      event.type === 'hostCli' &&
      event.command === 'git' &&
      event.args[0] === 'clone' &&
      event.args.includes('--single-branch'),
  );
  const sandboxCloseIndex = sequence.findIndex(
    (event) => event.type === 'mergeSandboxClose',
  );
  const closeIndex = sequence.findIndex(
    (event) =>
      event.type === 'hostCli' &&
      event.command === 'gh' &&
      event.args[0] === 'issue' &&
      event.args[1] === 'close',
  );
  assert.ok(pushIndex >= 0 && pushIndex < mergeIndex);
  assert.ok(mergeIndex < parentPushIndex);
  assert.ok(parentPushIndex < remoteCloneIndex);
  assert.ok(remoteCloneIndex < freshUpdateIndex);
  assert.ok(freshUpdateIndex < sandboxCloseIndex);
  assert.ok(sandboxCloseIndex < closeIndex);
  assert.equal(existsSync(manifestPath), false);

  const merge = events.find(
    (event) => event.type === 'run' && event.options.name === 'merge',
  );
  assert.match(merge.options.promptArgs.SUBMODULES, /vendor\/example/);
  assert.match(
    merge.options.promptArgs.SUBMODULES,
    /2222222222222222222222222222222222222222/,
  );
});

test('deletion-only integration still performs fresh remote recursive verification before cleanup and issue close', (t) => {
  const {manifestPath} = createMockDeletionHandoff(t);
  const sequenceRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-main-delete-order-'),
  );
  const sequencePath = path.join(sequenceRoot, 'sequence.jsonl');
  writeFileSync(sequencePath, '', 'utf8');
  t.after(() => rmSync(sequenceRoot, {recursive: true, force: true}));

  const {events, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_BRANCH_AHEAD: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Delete nested repo', branch: 'sandcastle/issue-7'},
      ]),
      MAIN_MOCK_SUBMODULE_DELETE: '1',
      MAIN_MOCK_SUBMODULE_HANDOFF: '1',
      MAIN_LOG_GH_SEQUENCE: '1',
      MAIN_SEQUENCE_LOG: sequencePath,
    },
  });

  assert.equal(result.status, 0, result.stderr);
  const sequence = readJsonl(sequencePath);
  const updateIndex = sequence.findIndex(
    (event) => {
      if (event.type !== 'hostCli' || event.command !== 'git') return false;
      const submoduleIndex = event.args.indexOf('submodule');
      return (
        submoduleIndex >= 0 &&
        event.args[submoduleIndex + 1] === 'update'
      );
    },
  );
  const closeIndex = sequence.findIndex(
    (event) =>
      event.type === 'hostCli' &&
      event.command === 'gh' &&
      event.args[0] === 'issue' &&
      event.args[1] === 'close',
  );
  assert.ok(updateIndex >= 0 && updateIndex < closeIndex);
  assert.match(
    events.find(
      (event) => event.type === 'run' && event.options.name === 'merge',
    ).options.promptArgs.SUBMODULES,
    /vendor\/example: DELETE/,
  );
  assert.equal(existsSync(manifestPath), false);
});

test('a merge that retains a deletion tombstone gitlink is preserved and never closes the issue', (t) => {
  const {manifestPath} = createMockDeletionHandoff(t);
  const {events, hostCalls, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_BRANCH_AHEAD: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Delete nested repo', branch: 'sandcastle/issue-7'},
      ]),
      MAIN_MOCK_RETAIN_DELETED: '1',
      MAIN_MOCK_SUBMODULE_DELETE: '1',
      MAIN_MOCK_SUBMODULE_HANDOFF: '1',
    },
  });

  assert.equal(result.status, 1);
  assert.ok(
    events.some((event) => event.type === 'mergeSandboxPreserve'),
    result.stderr,
  );
  assert.equal(
    hostCalls.some(
      (call) =>
        call.command === 'gh' &&
        call.args[0] === 'issue' &&
        call.args[1] === 'close',
    ),
    false,
  );
  assert.equal(existsSync(manifestPath), true);
  assert.match(
    result.stderr,
    /not authorized by the integration plan|missing planned submodule inventory change|retained deleted submodule/,
  );
});

test('production CLI leaves issues open and skips parent merge when submodule publication fails', (t) => {
  createMockSubmoduleHandoff(t);
  const {events, hostCalls, result} = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_BRANCH_AHEAD: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        {number: 7, title: 'Generic nested change', branch: 'sandcastle/issue-7'},
      ]),
      MAIN_MOCK_SUBMODULE_FAIL: 'push',
      MAIN_MOCK_SUBMODULE_HANDOFF: '1',
    },
  });

  assert.equal(result.status, 1);
  assert.equal(
    events.some((event) => event.type === 'run' && event.options.name === 'merge'),
    false,
  );
  assert.equal(
    hostCalls.some(
      (call) =>
        call.command === 'gh' &&
        call.args[0] === 'issue' &&
        call.args[1] === 'close',
    ),
    false,
  );
  assert.equal(
    hostCalls.some(
      (call) => call.command === 'git' && call.args[0] === 'branch',
    ),
    false,
  );
});

test('post-merge parent publication failures retain the merge sandbox, worktree, issues, and handoffs', async (t) => {
  for (const failure of ['push', 'submodule-update'] as const) {
    await t.test(failure, (childTest) => {
      const {manifestPath} = createMockSubmoduleHandoff(childTest);
      const {events, hostCalls, result} = runMainCli(
        childTest,
        ['--iterations', '1'],
        {
          env: {
            MAIN_MOCK_BRANCH_AHEAD: '1',
            MAIN_MOCK_PARENT_FAIL: failure,
            MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
              {
                number: 7,
                title: 'Generic nested change',
                branch: 'sandcastle/issue-7',
              },
            ]),
            MAIN_MOCK_SUBMODULE_HANDOFF: '1',
          },
        },
      );

      assert.equal(result.status, 1);
      assert.ok(
        events.some((event) => event.type === 'mergeSandboxPreserve'),
      );
      assert.equal(
        events.some((event) => event.type === 'mergeSandboxClose'),
        false,
      );
      assert.equal(
        events.some((event) => event.type === 'mergeWorktreeClose'),
        false,
      );
      assert.equal(
        hostCalls.some(
          (call) =>
            call.command === 'gh' &&
            call.args[0] === 'issue' &&
            call.args[1] === 'close',
        ),
        false,
      );
      assert.equal(
        hostCalls.some(
          (call) => call.command === 'git' && call.args[0] === 'branch',
        ),
        false,
      );
      assert.equal(existsSync(manifestPath), true);
      assert.match(result.stderr, /Parent lifecycle state: pre-merge/);
      assert.match(result.stderr, /current b{40}/);
      assert.match(result.stderr, /Worktree: \/tmp\/fake-main-merge-worktree/);
    });
  }
});

test('production CLI retains and reports a failed issue sandbox without reusing its worker', (t) => {
  const { events, result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_FAIL_STAGE: 'implement',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
        { number: 8, title: 'Add cache', branch: 'sandcastle/issue-8' },
      ]),
    },
  });

  assert.equal(result.status, 1);
  assert.deepEqual(
    events
      .filter((event) => event.type === 'createSandbox')
      .map((event) => event.options.branch),
    ['sandcastle/issue-7'],
  );
  assert.equal(
    events.some((event) => event.type === 'sandboxClose'),
    false,
  );
  assert.deepEqual(
    events
      .filter((event) => event.type === 'sandboxPreserve')
      .map((event) => event.branch),
    ['sandcastle/issue-7'],
  );
  assert.match(result.stderr, /Sandcastle failure retained for issue #7/);
  assert.match(result.stderr, /sandcastle-llm-hanabi-worker-1-agent/);
  assert.match(result.stderr, /\/tmp\/fake-main-cli-sandbox/);
  assert.match(result.stderr, /docker exec -it/);
  assert.match(result.stderr, /git worktree remove --force/);
});

test('production CLI verifies and deletes an issue branch after merging it', (t) => {
  const sequenceRoot = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-main-branch-cleanup-'),
  );
  const sequencePath = path.join(sequenceRoot, 'sequence.jsonl');
  writeFileSync(sequencePath, '', 'utf8');
  t.after(() => rmSync(sequenceRoot, { recursive: true, force: true }));

  const { result } = runMainCli(t, ['--iterations', '1'], {
    env: {
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
      MAIN_MOCK_PLAN_ISSUES: JSON.stringify([
        { number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7' },
      ]),
      MAIN_SEQUENCE_LOG: sequencePath,
    },
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    readJsonl(sequencePath)
      .filter(
        (event) =>
          (event.type === 'run' && event.options.name === 'merge') ||
          (event.type === 'hostCli' &&
            ['merge-base', 'branch'].includes(event.args[0])),
      )
      .map((event) =>
        event.type === 'run' ? ['merge'] : [event.command, ...event.args],
      ),
    [
      ['merge'],
      [
        'git',
        'merge-base',
        '--is-ancestor',
        'sandcastle/issue-7',
        'HEAD',
      ],
      ['git', 'branch', '--delete', 'sandcastle/issue-7'],
    ],
  );
});

test('production CLI limits planned issues to parallel worker count and merges in planner order', (t) => {
  const { events, result } = runMainCli(
    t,
    ['--iterations', '1', '--parallel-workers', '2'],
    {
      env: {
        MAIN_MOCK_IMPLEMENT_COMMITS: '1',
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
  const planner = events.find(
    (event) => event.type === 'run' && event.options.name === 'planner',
  );
  assert.equal(planner?.options.promptArgs.PARALLEL_WORKERS, '2');
  const pipelineEvents = events
    .filter((event) => event.type === 'sandboxRun')
    .map((event) => `${event.options.name}:${event.options.promptArgs.ISSUE_NUMBER}`);
  assert.deepEqual(
    pipelineEvents.filter((event) => event.startsWith('implement:')),
    ['implement:7', 'implement:8'],
  );

  const merge = events.find(
    (event) => event.type === 'run' && event.options.name === 'merge',
  );
  assert.ok(merge);
  assert.deepEqual(merge.options.promptArgs, {
    BRANCHES: '- sandcastle/issue-7\n- sandcastle/issue-8',
    ISSUES: '- #7: Fix auth\n- #8: Add cache',
    SUBMODULES: '(none)',
  });
});

test('production CLI uses a worker Docker project for a forced issue', (t) => {
  const fakeDocker = createFakeDocker(t);
  const { result } = runMainCli(t, ['--issue', '37'], {
    pathEntries: [fakeDocker.pathEntry],
    env: {
      FAKE_MAIN_DOCKER_LOG: fakeDocker.logPath,
      MAIN_MOCK_IMPLEMENT_COMMITS: '1',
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
        MAIN_MOCK_IMPLEMENT_COMMITS: '1',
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
    {
      number: 51,
      title: 'child of 50',
      body: 'wrong legacy parent: #7',
      parent: { number: 50 },
      blockedBy: { nodes: [], totalCount: 0 },
      labels: [],
    },
    {
      number: 99,
      title: 'child of 7',
      body: 'wrong legacy parent: #50',
      parent: { number: 7 },
      blockedBy: { nodes: [], totalCount: 0 },
      labels: [],
    },
  ];

  assert.deepEqual(
    filterByParent(issues, 50).map((issue) => issue.number),
    [51],
  );
});

test('planSchema accepts planner-selected issue numbers without metadata', async () => {
  const result = await planSchema['~standard'].validate({
    issues: [{ number: 7 }],
  });

  assert.deepEqual(result, {
    value: {
      issues: [{ number: 7 }],
    },
  });
});

test('planner prompt requests issue numbers without generated metadata', () => {
  const prompt = readFileSync(sandcastleFile('plan-prompt.md'), 'utf8');

  assert.match(prompt, /at most \{\{PARALLEL_WORKERS\}\} issue/);
  assert.match(prompt, /Select no more than that many candidates/);
  assert.match(prompt, /{"issues": \[\s*{"number": 42},\s*{"number": 43}/);
  assert.doesNotMatch(prompt, /"title":/);
  assert.doesNotMatch(prompt, /"branch":/);
});

test('issue-stage prompts separate read-only review from TDD repair and permit only short JAX validation', () => {
  const implementPrompt = readFileSync(
    sandcastleFile('implement-prompt.md'),
    'utf8',
  );
  const reviewPrompt = readFileSync(sandcastleFile('review-prompt.md'), 'utf8');
  const repairPrompt = readFileSync(sandcastleFile('repair-prompt.md'), 'utf8');

  assert.match(
    implementPrompt,
    /every unchecked checkbox[\s\S]*required implementation, evidence, or validation work[\s\S]*Do not edit the checkboxes/,
  );
  assert.match(
    reviewPrompt,
    /must change its checkbox[\s\S]*even when other findings remain/,
  );
  assert.match(reviewPrompt, /Re-fetch the issue[\s\S]*every proven criterion is checked/);
  assert.match(reviewPrompt, /<promise>COMPLETE<\/promise>/);
  assert.match(reviewPrompt, /<findings>/);
  assert.doesNotMatch(reviewPrompt, /# Fix Process/);
  assert.match(repairPrompt, /{{FINDINGS}}/);
  assert.match(repairPrompt, /\$tdd/);
  assert.match(repairPrompt, /Repair cannot authorize Merge/);
  assert.match(
    repairPrompt,
    /inspect every unchecked checkbox[\s\S]*outstanding acceptance work[\s\S]*Do not edit the issue checkboxes/,
  );
  assert.doesNotMatch(repairPrompt, /\breview\b/i);

  for (const prompt of [implementPrompt, reviewPrompt, repairPrompt]) {
    assert.match(prompt, /explicitly required individual\s+JAX test nodes/);
    assert.match(prompt, /import jax; print\('JAX:', jax.__version__\)/);
    assert.match(prompt, /never run long-running or expensive JAX tests[\s\S]*known to be short/i);
    assert.doesNotMatch(prompt, /Do not run JAX-marked tests/);
  }
});
