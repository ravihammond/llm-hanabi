import assert from 'node:assert/strict';
import {
  chmodSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test, type TestContext} from 'node:test';

import {dockerCompose} from './docker-compose.ts';

interface FakeDockerCall {
  readonly args: readonly string[];
  readonly cwd: string;
}

interface FakeGitCall {
  readonly args: readonly string[];
  readonly cwd: string;
  readonly terminalPrompt: string | undefined;
}

function createFakeDocker(
  t: TestContext,
  options: {
    readonly failRunAfterDuplicateDown?: boolean;
    readonly requireDownBeforeRun?: boolean;
    readonly allowConsecutiveRuns?: boolean;
    readonly failSafeDirectory?: string;
    readonly requireSafeDirectoryForCommand?: {
      readonly directory: string;
      readonly commandFragment: string;
    };
    readonly canonicalDirectoryRewrites?: Readonly<Record<string, string>>;
    readonly safeDirectorySleepMs?: number;
  } = {},
) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'compose-provider-docker-'));
  const dockerPath = path.join(testRoot, 'docker');
  const logPath = path.join(testRoot, 'docker.jsonl');
  const statePath = path.join(testRoot, 'docker-state.json');
  const originalPath = process.env.PATH;
  const originalLog = process.env.FAKE_DOCKER_LOG;
  const originalState = process.env.FAKE_DOCKER_STATE;
  const originalFailRunAfterDuplicateDown =
    process.env.FAKE_DOCKER_FAIL_RUN_AFTER_DUPLICATE_DOWN;
  const originalAllowConsecutiveRuns =
    process.env.FAKE_DOCKER_ALLOW_CONSECUTIVE_RUNS;
  const originalFailSafeDirectory =
    process.env.FAKE_DOCKER_FAIL_SAFE_DIRECTORY;
  const originalSafeDirectoryGuard =
    process.env.FAKE_DOCKER_SAFE_DIRECTORY_GUARD;
  const originalCanonicalDirectoryRewrites =
    process.env.FAKE_DOCKER_CANONICAL_DIRECTORY_REWRITES;
  const originalSafeDirectorySleepMs =
    process.env.FAKE_DOCKER_SAFE_DIRECTORY_SLEEP_MS;
  writeFileSync(logPath, '', 'utf8');
  writeFileSync(
    statePath,
    JSON.stringify({
      downCountSinceRun: 0,
      needsPreRunDown: options.requireDownBeforeRun === true,
      safeDirectories: [],
    }) + '\n',
    'utf8',
  );

  writeFileSync(
    dockerPath,
    `#!/usr/bin/env node
const {
  appendFileSync,
  readFileSync,
  renameSync,
  writeFileSync,
} = require('node:fs');

const args = process.argv.slice(2);
const readState = () => JSON.parse(readFileSync(process.env.FAKE_DOCKER_STATE, 'utf8'));
const writeState = (state) => {
  const temporaryPath =
    process.env.FAKE_DOCKER_STATE + '.' + process.pid + '.tmp';
  writeFileSync(temporaryPath, JSON.stringify(state) + '\\n');
  renameSync(temporaryPath, process.env.FAKE_DOCKER_STATE);
};
if (
  args[0] === 'compose' &&
  args.includes('run') &&
  process.env.FAKE_DOCKER_REQUIRED_FILE
) {
  const {existsSync} = require('node:fs');
  if (!existsSync(process.env.FAKE_DOCKER_REQUIRED_FILE)) {
    console.error('required worktree file is missing');
    process.exit(1);
  }
}
appendFileSync(
  process.env.FAKE_DOCKER_LOG,
  JSON.stringify({args, cwd: process.cwd()}) + '\\n',
);

if (
  args[0] === 'compose' &&
  args.includes('run') &&
  process.env.FAKE_DOCKER_FAIL_RUN_AFTER_DUPLICATE_DOWN === '1'
) {
  const state = readState();
  if (state.downCountSinceRun > 2) {
    console.error('Error response from daemon: removal of container 364179c9d583388484d0aea16fb11699ee8030f87ef8ba989b152621216219ad is already in progress');
    process.exit(1);
  }
  writeState({...state, downCountSinceRun: 0});
}

if (args[0] === 'compose' && args.includes('run')) {
  const state = readState();
  if (
    state.needsPreRunDown &&
    process.env.FAKE_DOCKER_ALLOW_CONSECUTIVE_RUNS !== '1'
  ) {
    console.error('Error response from daemon: removal of container 364179c9d583388484d0aea16fb11699ee8030f87ef8ba989b152621216219ad is already in progress');
    process.exit(1);
  }
  writeState({...state, downCountSinceRun: 0, needsPreRunDown: true});
}

if (args[0] === 'compose' && args.includes('down')) {
  const state = readState();
  writeState({
    ...state,
    downCountSinceRun: state.downCountSinceRun + 1,
    needsPreRunDown: false,
  });
}

if (args[0] === 'exec') {
  if (
    args[2] === 'sh' &&
    args[3] === '-c' &&
    args[4].includes('SANDCASTLE_CANONICAL_DIRECTORY')
  ) {
    const root = args[6];
    const candidate = args[7];
    const rewrites = JSON.parse(
      process.env.FAKE_DOCKER_CANONICAL_DIRECTORY_REWRITES ?? '{}',
    );
    const canonicalRoot = rewrites[root] ?? root;
    const canonicalCandidate = rewrites[candidate] ?? candidate;
    if (
      canonicalCandidate !== canonicalRoot &&
      !canonicalCandidate.startsWith(canonicalRoot + '/')
    ) {
      console.error(
        'Initialized submodule canonical container path escapes the mounted worktree: ' +
          canonicalCandidate,
      );
      process.exit(64);
    }
    process.stdout.write(canonicalCandidate + '\\0');
    process.exit(0);
  }
  if (
    args[2] === 'git' &&
    args[3] === 'config' &&
    args[4] === '--global' &&
    args[5] === '--add' &&
    args[6] === 'safe.directory' &&
    args[7] === process.env.FAKE_DOCKER_FAIL_SAFE_DIRECTORY
  ) {
    console.error('fatal: detected dubious ownership in repository at ' + args[7]);
    process.exit(128);
  }
  if (
    args[2] === 'git' &&
    args[3] === 'config' &&
    args[4] === '--global' &&
    args[5] === '--add' &&
    args[6] === 'safe.directory'
  ) {
    const sleepMs = Number(
      process.env.FAKE_DOCKER_SAFE_DIRECTORY_SLEEP_MS ?? '0',
    );
    if (sleepMs > 0) {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, sleepMs);
    }
    const state = readState();
    writeState({
      ...state,
      safeDirectories: [...new Set([...state.safeDirectories, args[7]])],
    });
  }
  const guard = JSON.parse(
    process.env.FAKE_DOCKER_SAFE_DIRECTORY_GUARD ?? 'null',
  );
  if (
    guard &&
    args[2] === 'sh' &&
    args[3] === '-c' &&
    args[4].includes(guard.commandFragment) &&
    !readState().safeDirectories.includes(guard.directory)
  ) {
    console.error(
      'fatal: detected dubious ownership in repository at ' + guard.directory,
    );
    process.exit(128);
  }
  process.stdout.write('ok\\n');
}

process.exit(0);
`,
    'utf8',
  );
  chmodSync(dockerPath, 0o755);

  process.env.PATH = `${testRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.FAKE_DOCKER_LOG = logPath;
  process.env.FAKE_DOCKER_STATE = statePath;
  if (options.failRunAfterDuplicateDown === true) {
    process.env.FAKE_DOCKER_FAIL_RUN_AFTER_DUPLICATE_DOWN = '1';
  }
  if (options.allowConsecutiveRuns === true) {
    process.env.FAKE_DOCKER_ALLOW_CONSECUTIVE_RUNS = '1';
  }
  if (options.failSafeDirectory !== undefined) {
    process.env.FAKE_DOCKER_FAIL_SAFE_DIRECTORY = options.failSafeDirectory;
  }
  if (options.requireSafeDirectoryForCommand !== undefined) {
    process.env.FAKE_DOCKER_SAFE_DIRECTORY_GUARD = JSON.stringify(
      options.requireSafeDirectoryForCommand,
    );
  }
  process.env.FAKE_DOCKER_CANONICAL_DIRECTORY_REWRITES = JSON.stringify(
    options.canonicalDirectoryRewrites ?? {},
  );
  if (options.safeDirectorySleepMs !== undefined) {
    process.env.FAKE_DOCKER_SAFE_DIRECTORY_SLEEP_MS = String(
      options.safeDirectorySleepMs,
    );
  }

  t.after(() => {
    if (originalPath === undefined) {
      delete process.env.PATH;
    } else {
      process.env.PATH = originalPath;
    }
    if (originalLog === undefined) {
      delete process.env.FAKE_DOCKER_LOG;
    } else {
      process.env.FAKE_DOCKER_LOG = originalLog;
    }
    if (originalState === undefined) {
      delete process.env.FAKE_DOCKER_STATE;
    } else {
      process.env.FAKE_DOCKER_STATE = originalState;
    }
    if (originalFailRunAfterDuplicateDown === undefined) {
      delete process.env.FAKE_DOCKER_FAIL_RUN_AFTER_DUPLICATE_DOWN;
    } else {
      process.env.FAKE_DOCKER_FAIL_RUN_AFTER_DUPLICATE_DOWN =
        originalFailRunAfterDuplicateDown;
    }
    if (originalAllowConsecutiveRuns === undefined) {
      delete process.env.FAKE_DOCKER_ALLOW_CONSECUTIVE_RUNS;
    } else {
      process.env.FAKE_DOCKER_ALLOW_CONSECUTIVE_RUNS =
        originalAllowConsecutiveRuns;
    }
    if (originalFailSafeDirectory === undefined) {
      delete process.env.FAKE_DOCKER_FAIL_SAFE_DIRECTORY;
    } else {
      process.env.FAKE_DOCKER_FAIL_SAFE_DIRECTORY =
        originalFailSafeDirectory;
    }
    if (originalSafeDirectoryGuard === undefined) {
      delete process.env.FAKE_DOCKER_SAFE_DIRECTORY_GUARD;
    } else {
      process.env.FAKE_DOCKER_SAFE_DIRECTORY_GUARD =
        originalSafeDirectoryGuard;
    }
    if (originalCanonicalDirectoryRewrites === undefined) {
      delete process.env.FAKE_DOCKER_CANONICAL_DIRECTORY_REWRITES;
    } else {
      process.env.FAKE_DOCKER_CANONICAL_DIRECTORY_REWRITES =
        originalCanonicalDirectoryRewrites;
    }
    if (originalSafeDirectorySleepMs === undefined) {
      delete process.env.FAKE_DOCKER_SAFE_DIRECTORY_SLEEP_MS;
    } else {
      process.env.FAKE_DOCKER_SAFE_DIRECTORY_SLEEP_MS =
        originalSafeDirectorySleepMs;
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

function createFakeGit(
  t: TestContext,
  options: {
    readonly failConcurrentSync?: boolean;
    readonly initializedSubmodulePaths?: readonly string[];
  } = {},
) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'compose-provider-git-'));
  const gitPath = path.join(testRoot, 'git');
  const logPath = path.join(testRoot, 'git.jsonl');
  const syncLockPath = path.join(testRoot, 'sync.lock');
  const originalPath = process.env.PATH;
  const originalLog = process.env.FAKE_GIT_LOG;
  const originalSyncLock = process.env.FAKE_GIT_SYNC_LOCK;
  const originalSyncSleepMs = process.env.FAKE_GIT_SYNC_SLEEP_MS;
  const originalSubmodulePaths = process.env.FAKE_GIT_SUBMODULE_PATHS;
  writeFileSync(logPath, '', 'utf8');

  writeFileSync(
    gitPath,
    `#!/usr/bin/env node
const {appendFileSync, existsSync, rmSync, writeFileSync} = require('node:fs');
const path = require('node:path');

const args = process.argv.slice(2);
appendFileSync(
  process.env.FAKE_GIT_LOG,
  JSON.stringify({
    args,
    cwd: process.cwd(),
    terminalPrompt: process.env.GIT_TERMINAL_PROMPT,
  }) + '\\n',
);

if (
  args[0] === 'submodule' &&
  args[1] === 'sync' &&
  process.env.FAKE_GIT_SYNC_LOCK
) {
  if (existsSync(process.env.FAKE_GIT_SYNC_LOCK)) {
    console.error('error: could not lock config file /repo/.git/config: File exists');
    console.error("fatal: failed to register url for submodule path 'third_party/hanabi-live'");
    process.exit(1);
  }
  writeFileSync(process.env.FAKE_GIT_SYNC_LOCK, 'locked\\n');
  setTimeout(() => {
    rmSync(process.env.FAKE_GIT_SYNC_LOCK, {force: true});
    process.exit(0);
  }, Number(process.env.FAKE_GIT_SYNC_SLEEP_MS ?? '100'));
  return;
}

if (
  args[0] === 'submodule' &&
  args[1] === 'update' &&
  args.includes('--init')
) {
  if (process.env.FAKE_GIT_SLEEP_MS) {
    setTimeout(() => process.exit(0), Number(process.env.FAKE_GIT_SLEEP_MS));
    return;
  }
  writeFileSync(path.join(process.cwd(), '.submodules-ready'), 'ready\\n');
}

if (args[0] === 'submodule' && args[1] === 'status') {
  process.stdout.write(process.env.FAKE_GIT_STATUS_STDOUT ?? '');
}

if (args[0] === 'submodule' && args[1] === 'foreach') {
  for (const submodulePath of JSON.parse(process.env.FAKE_GIT_SUBMODULE_PATHS ?? '[]')) {
    process.stdout.write(submodulePath + '\\0');
  }
}

process.exit(0);
`,
    'utf8',
  );
  chmodSync(gitPath, 0o755);

  process.env.PATH = `${testRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.FAKE_GIT_LOG = logPath;
  if (options.failConcurrentSync === true) {
    process.env.FAKE_GIT_SYNC_LOCK = syncLockPath;
    process.env.FAKE_GIT_SYNC_SLEEP_MS = '100';
  }
  process.env.FAKE_GIT_SUBMODULE_PATHS = JSON.stringify(
    options.initializedSubmodulePaths ?? [],
  );

  t.after(() => {
    if (originalPath === undefined) {
      delete process.env.PATH;
    } else {
      process.env.PATH = originalPath;
    }
    if (originalLog === undefined) {
      delete process.env.FAKE_GIT_LOG;
    } else {
      process.env.FAKE_GIT_LOG = originalLog;
    }
    if (originalSyncLock === undefined) {
      delete process.env.FAKE_GIT_SYNC_LOCK;
    } else {
      process.env.FAKE_GIT_SYNC_LOCK = originalSyncLock;
    }
    if (originalSyncSleepMs === undefined) {
      delete process.env.FAKE_GIT_SYNC_SLEEP_MS;
    } else {
      process.env.FAKE_GIT_SYNC_SLEEP_MS = originalSyncSleepMs;
    }
    if (originalSubmodulePaths === undefined) {
      delete process.env.FAKE_GIT_SUBMODULE_PATHS;
    } else {
      process.env.FAKE_GIT_SUBMODULE_PATHS = originalSubmodulePaths;
    }
    rmSync(testRoot, {recursive: true, force: true});
  });

  return {
    readCalls: (): FakeGitCall[] =>
      readFileSync(logPath, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line) as FakeGitCall),
  };
}

function createHostMounts(t: TestContext) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'compose-provider-mounts-'));
  const authPath = path.join(testRoot, 'auth.json');
  const agentsPath = path.join(testRoot, '.agents');
  const worktreePath = path.join(testRoot, 'worktree');

  mkdirSync(agentsPath, {recursive: true});
  mkdirSync(worktreePath, {recursive: true});
  writeFileSync(authPath, '{}\n', 'utf8');

  t.after(() => {
    rmSync(testRoot, {recursive: true, force: true});
  });

  return {agentsPath, authPath, worktreePath};
}

function composeRunCall(calls: readonly FakeDockerCall[]) {
  const call = calls.find(
    (entry) => entry.args[0] === 'compose' && entry.args.includes('run'),
  );
  assert.ok(call, 'Expected docker compose run to be called.');
  return call;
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

function composeProjectName(args: readonly string[]) {
  const flagIndex = args.indexOf('-p');
  assert.notEqual(flagIndex, -1, 'Expected docker compose to receive -p.');
  return args[flagIndex + 1];
}

function providerComposeDirectory() {
  return path.resolve('.sandcastle');
}

test('dockerCompose returns a bind-mount sandbox provider', () => {
  const provider = dockerCompose({env: {MODE: 'test'}});

  assert.equal(provider.tag, 'bind-mount');
  assert.equal(provider.name, 'docker-compose');
  assert.deepEqual(provider.env, {MODE: 'test'});
  assert.equal(provider.sandboxHomedir, '/home/agent');
  assert.equal(typeof provider.create, 'function');
  assert.equal('branchStrategy' in provider, false);
});

test('dockerCompose rejects missing compose files and mount host paths before launch', () => {
  assert.throws(
    () => dockerCompose({composeFile: '/missing/docker-compose.yaml'}),
    /Compose file does not exist/,
  );
  assert.throws(
    () =>
      dockerCompose({
        mounts: [
          {
            hostPath: '/missing/auth.json',
            sandboxPath: '/home/agent/.codex/auth.json',
          },
        ],
      }),
    /Mount hostPath does not exist/,
  );
});

test('dockerCompose defaults omitted composeFile to provider-local compose.yaml', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose();

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    const composeRun = composeRunCall(fakeDocker.readCalls());
    assert.deepEqual(composeRun.args.slice(0, 5), [
      'compose',
      '-f',
      'compose.yaml',
      '--project-directory',
      providerComposeDirectory(),
    ]);
    assert.equal(composeRun.cwd, providerComposeDirectory());
  } finally {
    await handle.close();
  }
});

test('dockerCompose starts Compose with worktree, auth, and skills mounts', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {agentsPath, authPath, worktreePath} = createHostMounts(t);
  const provider = dockerCompose({
    composeFile: 'package.json',
    mounts: [
      {
        hostPath: authPath,
        sandboxPath: '/home/agent/.codex/auth.json',
        readonly: true,
      },
      {
        hostPath: agentsPath,
        sandboxPath: '/home/agent/.agents',
        readonly: true,
      },
    ],
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {CREATE_ENV: '1'},
  });

  try {
    assert.equal(handle.worktreePath, '/home/agent/workspace');
    const args = composeRunCall(fakeDocker.readCalls()).args;
    assert.deepEqual(args.slice(0, 5), [
      'compose',
      '-f',
      path.resolve('package.json'),
      '--project-directory',
      process.cwd(),
    ]);
    assert.match(composeProjectName(args), /^sandcastle-[0-9a-f-]{36}$/);
    assert.equal(args[args.indexOf(composeProjectName(args)) + 1], 'run');
    assert.ok(args.includes('CREATE_ENV=1'));
    assert.ok(args.includes('HOME=/home/agent'));
    assert.ok(args.includes(`${worktreePath}:/home/agent/workspace`));
    assert.ok(
      args.includes(`${authPath}:/home/agent/.codex/auth.json:ro`),
    );
    assert.ok(args.includes(`${agentsPath}:/home/agent/.agents:ro`));
    assert.equal(args[args.indexOf('--workdir') + 1], '/home/agent/workspace');
    assert.equal(args.at(-1), 'agent');
  } finally {
    await handle.close();
  }
});

test('dockerCompose can launch a stable worker agent with the worktree mounted at its host path', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const projectName = 'sandcastle-llm-hanabi-worker-1';
  const containerName = `${projectName}-agent`;
  const provider = dockerCompose({
    composeFile: 'package.json',
    projectName,
    containerName,
    mountWorktreeAtHostPath: true,
    env: {
      COMPOSE_PROJECT_NAME: projectName,
      DOCKER_HOST: 'unix:///run/sandcastle/docker.sock',
      SANDCASTLE_AGENT_CONTAINER_NAME: containerName,
    },
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: provider.env,
  });

  try {
    assert.equal(handle.worktreePath, worktreePath);
    const args = composeRunCall(fakeDocker.readCalls()).args;
    assert.equal(composeProjectName(args), projectName);
    assert.equal(args[args.indexOf('--name') + 1], containerName);
    assert.ok(args.includes(`COMPOSE_PROJECT_NAME=${projectName}`));
    assert.ok(args.includes('DOCKER_HOST=unix:///run/sandcastle/docker.sock'));
    assert.ok(args.includes(`SANDCASTLE_AGENT_CONTAINER_NAME=${containerName}`));
    assert.ok(args.includes(`${worktreePath}:${worktreePath}`));
    assert.equal(args[args.indexOf('--workdir') + 1], worktreePath);
  } finally {
    await handle.close();
  }
});

test('dockerCompose trusts the mounted worktree and every initialized recursive submodule before returning', async (t) => {
  const initializedSubmodulePaths = [
    'third_party/hanabi-live',
    'vendor/nested repo;$(touch should-not-run)',
  ];
  const {worktreePath} = createHostMounts(t);
  const nestedSandboxPath = path.join(
    worktreePath,
    'third_party/hanabi-live',
  );
  const fakeDocker = createFakeDocker(t, {
    requireSafeDirectoryForCommand: {
      directory: nestedSandboxPath,
      commandFragment: 'git bundle create',
    },
  });
  createFakeGit(t, {initializedSubmodulePaths});
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
    mountWorktreeAtHostPath: true,
    submodules: 'recursive',
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    const exportResult = await handle.exec(
      `git -C ${JSON.stringify(nestedSandboxPath)} cat-file -e abc123^{commit} && git -C ${JSON.stringify(nestedSandboxPath)} bundle create /tmp/nested.bundle abc123`,
    );
    const calls = fakeDocker.readCalls();
    const runIndex = calls.findIndex(
      (call) => call.args[0] === 'compose' && call.args.includes('run'),
    );
    const safeDirectoryCalls = calls.filter(
      (call) =>
        call.args[0] === 'exec' &&
        call.args[2] === 'git' &&
        call.args[3] === 'config' &&
        call.args[6] === 'safe.directory',
    );

    assert.notEqual(runIndex, -1);
    assert.equal(exportResult.exitCode, 0);
    assert.doesNotMatch(exportResult.stderr, /dubious ownership/);
    assert.deepEqual(
      safeDirectoryCalls.map((call) => call.args.slice(2)),
      [
        [
          'git',
          'config',
          '--global',
          '--add',
          'safe.directory',
          worktreePath,
        ],
        [
          'git',
          'config',
          '--global',
          '--add',
          'safe.directory',
          path.join(worktreePath, 'third_party/hanabi-live'),
        ],
        [
          'git',
          'config',
          '--global',
          '--add',
          'safe.directory',
          path.join(
            worktreePath,
            'vendor/nested repo;$(touch should-not-run)',
          ),
        ],
      ],
    );
    assert.ok(
      safeDirectoryCalls.every((call) => calls.indexOf(call) > runIndex),
      'Safe directories must be registered after the container starts.',
    );
  } finally {
    await handle.close();
  }
});

test('dockerCompose maps host submodules onto the default POSIX container worktree', async (t) => {
  const {worktreePath} = createHostMounts(t);
  const fakeDocker = createFakeDocker(t);
  createFakeGit(t, {
    initializedSubmodulePaths: ['vendor/nested repo'],
  });
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    const registrations = fakeDocker
      .readCalls()
      .filter(
        (call) =>
          call.args[0] === 'exec' &&
          call.args[2] === 'git' &&
          call.args[3] === 'config' &&
          call.args[6] === 'safe.directory',
      )
      .map((call) => call.args[7]);
    assert.deepEqual(registrations, [
      '/home/agent/workspace',
      '/home/agent/workspace/vendor/nested repo',
    ]);
    assert.equal(
      registrations.some((directory) => directory.startsWith(worktreePath)),
      false,
    );
  } finally {
    await handle.close();
  }
});

test('dockerCompose rediscovers and re-registers every repository immediately before sync-out', async (t) => {
  const {worktreePath} = createHostMounts(t);
  const lateSubmodulePath = path.join(
    worktreePath,
    'vendor/late nested;$(touch should-not-run)',
  );
  const fakeDocker = createFakeDocker(t);
  createFakeGit(t);
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
    mountWorktreeAtHostPath: true,
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    process.env.FAKE_GIT_SUBMODULE_PATHS = JSON.stringify([
      'vendor/late nested;$(touch should-not-run)',
    ]);
    assert.equal(typeof handle.prepareForSyncOut, 'function');
    await handle.prepareForSyncOut();

    const registrations = fakeDocker
      .readCalls()
      .filter(
        (call) =>
          call.args[0] === 'exec' &&
          call.args[2] === 'git' &&
          call.args[3] === 'config' &&
          call.args[6] === 'safe.directory',
      )
      .map((call) => call.args[7]);
    assert.deepEqual(registrations, [
      worktreePath,
      worktreePath,
      lateSubmodulePath,
    ]);
  } finally {
    await handle.close();
  }
});

test('dockerCompose stops startup clearly when a nested safe-directory registration fails', async (t) => {
  const {worktreePath} = createHostMounts(t);
  const nestedSandboxPath = path.join(
    worktreePath,
    'third_party/hanabi-live',
  );
  const fakeDocker = createFakeDocker(t, {
    failSafeDirectory: nestedSandboxPath,
  });
  createFakeGit(t, {
    initializedSubmodulePaths: ['third_party/hanabi-live'],
  });
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
    mountWorktreeAtHostPath: true,
    submodules: 'recursive',
  });

  await assert.rejects(
    () =>
      provider.create({
        worktreePath,
        hostRepoPath: process.cwd(),
        mounts: [
          {
            hostPath: worktreePath,
            sandboxPath: '/home/agent/workspace',
          },
        ],
        env: {},
      }),
    new RegExp(
      `docker compose sandbox startup failed.*Git safe\\.directory registration failed for '${nestedSandboxPath}'.*dubious ownership`,
    ),
  );

  const calls = fakeDocker.readCalls();
  const failedRegistrationIndex = calls.findIndex(
    (call) =>
      call.args[0] === 'exec' &&
      call.args.at(-1) === nestedSandboxPath,
  );
  const cleanupIndex = calls.findIndex(
    (call) => call.args[0] === 'compose' && call.args.includes('down'),
  );
  assert.notEqual(failedRegistrationIndex, -1);
  assert.ok(
    cleanupIndex > failedRegistrationIndex,
    'Compose cleanup must follow the failed registration.',
  );
});

test('dockerCompose rejects a submodule whose canonical container path escapes the worktree', async (t) => {
  const {worktreePath} = createHostMounts(t);
  const lexicalSubmodulePath = path.join(worktreePath, 'vendor/linked');
  createFakeDocker(t, {
    canonicalDirectoryRewrites: {
      [lexicalSubmodulePath]: '/outside/untrusted-repository',
    },
  });
  createFakeGit(t, {
    initializedSubmodulePaths: ['vendor/linked'],
  });
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
    mountWorktreeAtHostPath: true,
  });

  await assert.rejects(async () => {
    const handle = await provider.create({
      worktreePath,
      hostRepoPath: process.cwd(),
      mounts: [
        {
          hostPath: worktreePath,
          sandboxPath: '/home/agent/workspace',
        },
      ],
      env: {},
    });
    await handle.close();
  }, /canonical container path escapes the mounted worktree/);
});

test('dockerCompose mounts the worktree into requested dependency services through an override file', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({
    composeFile: 'package.json',
    worktreeMountServices: ['agent', 'docker'],
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    const args = composeRunCall(fakeDocker.readCalls()).args;
    const files = composeFiles(args);
    assert.equal(files[0], path.resolve('package.json'));
    assert.equal(files.length, 2);

    const overrideText = readFileSync(files[1], 'utf8');
    assert.match(overrideText, /^services:\n/m);
    assert.match(overrideText, /  "docker":\n/);
    assert.doesNotMatch(overrideText, /  "agent":\n/);
    assert.match(
      overrideText,
      new RegExp(`source: ${JSON.stringify(worktreePath).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`),
    );
    assert.match(overrideText, /target: "\/home\/agent\/workspace"/);
  } finally {
    await handle.close();
  }
});

test('dockerCompose adds supplementary groups through a Compose override file', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({
    composeFile: 'package.json',
    groups: [991],
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    const args = composeRunCall(fakeDocker.readCalls()).args;
    const files = composeFiles(args);
    assert.equal(files[0], path.resolve('package.json'));
    assert.equal(files.length, 2);

    const overrideText = readFileSync(files[1], 'utf8');
    assert.match(overrideText, /^services:\n/m);
    assert.match(overrideText, /  "agent":\n/);
    assert.match(overrideText, /    group_add:\n      - "991"/);
    assert.doesNotMatch(args.join(' '), /--group-add/);
  } finally {
    await handle.close();
  }
});

test('dockerCompose prepares recursive submodules before starting Compose when explicitly opted in', async (t) => {
  createFakeDocker(t);
  const fakeGit = createFakeGit(t);
  const {worktreePath} = createHostMounts(t);
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  process.env.FAKE_DOCKER_REQUIRED_FILE = path.join(
    worktreePath,
    '.submodules-ready',
  );
  t.after(() => {
    delete process.env.FAKE_DOCKER_REQUIRED_FILE;
  });
  const provider = dockerCompose({
    composeFile: 'package.json',
    submodules: 'recursive',
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    assert.deepEqual(fakeGit.readCalls(), [
      {
        args: ['submodule', 'sync', '--recursive'],
        cwd: realpathSync(worktreePath),
        terminalPrompt: '0',
      },
      {
        args: [
          'submodule',
          'update',
          '--init',
          '--recursive',
          '--jobs',
          '4',
        ],
        cwd: realpathSync(worktreePath),
        terminalPrompt: '0',
      },
      {
        args: ['submodule', 'status', '--recursive'],
        cwd: realpathSync(worktreePath),
        terminalPrompt: '0',
      },
      {
        args: [
          'submodule',
          'foreach',
          '--recursive',
          '--quiet',
          'printf "%s\\0" "$displaypath"',
        ],
        cwd: realpathSync(worktreePath),
        terminalPrompt: '0',
      },
    ]);
  } finally {
    await handle.close();
  }
});

test('dockerCompose serializes submodule preparation across concurrent creates', async (t) => {
  createFakeDocker(t, {allowConsecutiveRuns: true});
  const fakeGit = createFakeGit(t, {failConcurrentSync: true});
  const firstMounts = createHostMounts(t);
  const secondMounts = createHostMounts(t);
  writeFileSync(
    path.join(firstMounts.worktreePath, '.gitmodules'),
    '[submodule "third_party/hanabi-live"]\n',
  );
  writeFileSync(
    path.join(secondMounts.worktreePath, '.gitmodules'),
    '[submodule "third_party/hanabi-live"]\n',
  );
  const provider = dockerCompose({
    composeFile: 'package.json',
    submodules: 'recursive',
  });

  const createHandle = (worktreePath: string) =>
    provider.create({
      worktreePath,
      hostRepoPath: process.cwd(),
      mounts: [
        {
          hostPath: worktreePath,
          sandboxPath: '/home/agent/workspace',
        },
      ],
      env: {},
    });
  const handles = await Promise.all([
    createHandle(firstMounts.worktreePath),
    createHandle(secondMounts.worktreePath),
  ]);

  try {
    const syncCalls = fakeGit
      .readCalls()
      .filter(
        (call) => call.args[0] === 'submodule' && call.args[1] === 'sync',
      );
    assert.equal(syncCalls.length, 2);
  } finally {
    await Promise.all(handles.map((handle) => handle.close()));
  }
});

test('dockerCompose supports structured submodule preparation options', async (t) => {
  createFakeDocker(t);
  const fakeGit = createFakeGit(t);
  const {worktreePath} = createHostMounts(t);
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  process.env.FAKE_DOCKER_REQUIRED_FILE = path.join(
    worktreePath,
    '.submodules-ready',
  );
  t.after(() => {
    delete process.env.FAKE_DOCKER_REQUIRED_FILE;
  });
  const provider = dockerCompose({
    composeFile: 'package.json',
    submodules: {
      mode: 'auto',
      recursive: true,
      sync: true,
      jobs: 4,
      timeoutMs: 300_000,
      verify: true,
      onHead: 'allow',
    },
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: worktreePath,
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    assert.deepEqual(
      fakeGit.readCalls().map((call) => ({
        args: call.args,
        cwd: call.cwd,
        terminalPrompt: call.terminalPrompt,
      })),
      [
        {
          args: ['submodule', 'sync', '--recursive'],
          cwd: realpathSync(worktreePath),
          terminalPrompt: '0',
        },
        {
          args: [
            'submodule',
            'update',
            '--init',
            '--recursive',
            '--jobs',
            '4',
          ],
          cwd: realpathSync(worktreePath),
          terminalPrompt: '0',
        },
        {
          args: ['submodule', 'status', '--recursive'],
          cwd: realpathSync(worktreePath),
          terminalPrompt: '0',
        },
        {
          args: [
            'submodule',
            'foreach',
            '--recursive',
            '--quiet',
            'printf "%s\\0" "$displaypath"',
          ],
          cwd: realpathSync(worktreePath),
          terminalPrompt: '0',
        },
      ],
    );
  } finally {
    await handle.close();
  }
});

test('dockerCompose only discovers initialized submodules without updating them by default', async (t) => {
  createFakeDocker(t);
  const fakeGit = createFakeGit(t);
  const {worktreePath} = createHostMounts(t);
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({composeFile: 'package.json'});

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    assert.deepEqual(fakeGit.readCalls(), [
      {
        args: [
          'submodule',
          'foreach',
          '--recursive',
          '--quiet',
          'printf "%s\\0" "$displaypath"',
        ],
        cwd: realpathSync(worktreePath),
        terminalPrompt: '0',
      },
    ]);
  } finally {
    await handle.close();
  }
});

test('dockerCompose requires explicit permission before preparing submodules in head mode', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const fakeGit = createFakeGit(t);
  const {worktreePath} = createHostMounts(t);
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
    submodules: {
      mode: 'auto',
      recursive: true,
    },
  });

  await assert.rejects(
    provider.create({
      worktreePath,
      hostRepoPath: worktreePath,
      mounts: [
        {
          hostPath: worktreePath,
          sandboxPath: '/home/agent/workspace',
        },
      ],
      env: {},
    }),
    /head mode/,
  );
  assert.deepEqual(fakeGit.readCalls(), []);
  assert.deepEqual(fakeDocker.readCalls(), []);
});

test('dockerCompose verification stops Compose when submodules remain uninitialized', async (t) => {
  const fakeDocker = createFakeDocker(t);
  createFakeGit(t);
  const originalStatusStdout = process.env.FAKE_GIT_STATUS_STDOUT;
  process.env.FAKE_GIT_STATUS_STDOUT =
    '-0123456789abcdef third_party/missing\n';
  t.after(() => {
    if (originalStatusStdout === undefined) {
      delete process.env.FAKE_GIT_STATUS_STDOUT;
    } else {
      process.env.FAKE_GIT_STATUS_STDOUT = originalStatusStdout;
    }
  });
  const {worktreePath} = createHostMounts(t);
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
    submodules: {
      mode: 'auto',
      verify: true,
    },
  });

  await assert.rejects(
    provider.create({
      worktreePath,
      hostRepoPath: process.cwd(),
      mounts: [
        {
          hostPath: worktreePath,
          sandboxPath: '/home/agent/workspace',
        },
      ],
      env: {},
    }),
    /uninitialized submodules/,
  );
  assert.deepEqual(fakeDocker.readCalls(), []);
});

test('dockerCompose applies the configured submodule timeout before Compose starts', async (t) => {
  const fakeDocker = createFakeDocker(t);
  createFakeGit(t);
  const originalSleepMs = process.env.FAKE_GIT_SLEEP_MS;
  process.env.FAKE_GIT_SLEEP_MS = '200';
  t.after(() => {
    if (originalSleepMs === undefined) {
      delete process.env.FAKE_GIT_SLEEP_MS;
    } else {
      process.env.FAKE_GIT_SLEEP_MS = originalSleepMs;
    }
  });
  const {worktreePath} = createHostMounts(t);
  writeFileSync(path.join(worktreePath, '.gitmodules'), '[submodule "lib"]\n');
  const provider = dockerCompose({
    composeFile: 'package.json',
    submodules: {
      mode: 'auto',
      timeoutMs: 20,
    },
  });

  await assert.rejects(
    provider.create({
      worktreePath,
      hostRepoPath: process.cwd(),
      mounts: [
        {
          hostPath: worktreePath,
          sandboxPath: '/home/agent/workspace',
        },
      ],
      env: {},
    }),
    /git submodule update --init failed/,
  );
  assert.deepEqual(fakeDocker.readCalls(), []);
});

test('dockerCompose applies the configured submodule timeout to final safe-directory registration', async (t) => {
  createFakeDocker(t, {safeDirectorySleepMs: 500});
  createFakeGit(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({
    composeFile: 'package.json',
    submodules: {
      mode: 'auto',
      timeoutMs: 100,
    },
  });

  await assert.rejects(
    provider.create({
      worktreePath,
      hostRepoPath: process.cwd(),
      mounts: [
        {
          hostPath: worktreePath,
          sandboxPath: '/home/agent/workspace',
        },
      ],
      env: {},
    }),
    /Git safe\.directory registration failed/,
  );
});

test('dockerCompose gives each sandbox create a distinct default Compose project name', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({composeFile: 'package.json'});

  const createOptions = {
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  };

  const firstHandle = await provider.create(createOptions);
  await firstHandle.close();
  const secondHandle = await provider.create(createOptions);
  await secondHandle.close();

  const projectNames = fakeDocker
    .readCalls()
    .filter((call) => call.args[0] === 'compose' && call.args.includes('run'))
    .map((call) => composeProjectName(call.args));

  assert.equal(projectNames.length, 2);
  assert.match(projectNames[0], /^sandcastle-[0-9a-f-]{36}$/);
  assert.match(projectNames[1], /^sandcastle-[0-9a-f-]{36}$/);
  assert.notEqual(projectNames[0], projectNames[1]);
});

test('dockerCompose closes the per-run Compose project without removing volumes', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({composeFile: 'package.json'});

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  const runArgs = composeRunCall(fakeDocker.readCalls()).args;
  const projectName = composeProjectName(runArgs);

  await handle.close();

  const downCall = fakeDocker
    .readCalls()
    .find((call) => call.args[0] === 'compose' && call.args.includes('down'));
  assert.ok(downCall, 'Expected docker compose down during sandbox close.');
  assert.deepEqual(composeFiles(downCall.args), [path.resolve('package.json')]);
  assert.equal(composeProjectName(downCall.args), projectName);
  assert.ok(downCall.args.includes('--remove-orphans'));
  assert.equal(downCall.args.includes('--volumes'), false);
});

test('dockerCompose preserve detaches process-exit cleanup but leaves explicit cleanup available', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({composeFile: 'package.json'});

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  assert.ok(handle.preserve);
  await handle.preserve();
  process.emit('exit', 0);
  assert.equal(
    fakeDocker
      .readCalls()
      .some((call) => call.args[0] === 'compose' && call.args.includes('down')),
    false,
  );

  await handle.close();
  assert.equal(
    fakeDocker
      .readCalls()
      .some((call) => call.args[0] === 'compose' && call.args.includes('down')),
    true,
  );
});

test('dockerCompose cleanup is idempotent before the next stable-project run starts', async (t) => {
  const fakeDocker = createFakeDocker(t, {
    failRunAfterDuplicateDown: true,
  });
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({
    composeFile: 'package.json',
    projectName: 'sandcastle-llm-hanabi-dindtest',
  });
  const createOptions = {
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  };

  const firstHandle = await provider.create(createOptions);
  await firstHandle.close();
  await firstHandle.close();

  await assert.doesNotReject(async () => {
    const secondHandle = await provider.create(createOptions);
    await secondHandle.close();
  });

  const downCalls = fakeDocker
    .readCalls()
    .filter((call) => call.args[0] === 'compose' && call.args.includes('down'));
  assert.equal(downCalls.length, 4);
});

test('dockerCompose pre-cleans explicit stable Compose projects before starting', async (t) => {
  const fakeDocker = createFakeDocker(t, {
    requireDownBeforeRun: true,
  });
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose({
    composeFile: 'package.json',
    projectName: 'sandcastle-llm-hanabi-dindtest',
  });

  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    const composeCalls = fakeDocker
      .readCalls()
      .filter((call) => call.args[0] === 'compose');
    assert.ok(
      composeCalls[0]?.args.includes('down'),
      'Expected stable project cleanup before compose run.',
    );
    assert.ok(
      composeCalls[1]?.args.includes('run'),
      'Expected compose run after stable project cleanup.',
    );
  } finally {
    await handle.close();
  }
});

test('dockerCompose exec and copy operations target the named container', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const {worktreePath} = createHostMounts(t);
  const provider = dockerCompose();
  const handle = await provider.create({
    worktreePath,
    hostRepoPath: process.cwd(),
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  try {
    const result = await handle.exec('pwd');
    await handle.copyFileIn('/host/input.txt', '/sandbox/input.txt');
    await handle.copyFileOut('/sandbox/output.txt', '/host/output.txt');

    assert.equal(result.stdout, 'ok\n');

    const calls = fakeDocker.readCalls();
    const runArgs = composeRunCall(calls).args;
    const containerName = runArgs[runArgs.indexOf('--name') + 1];
    assert.match(containerName, /^sandcastle-/);
    assert.ok(
      calls.some(
        (call) =>
          call.args[0] === 'exec' &&
          call.args[1] === containerName &&
          call.args.at(-1) === 'pwd',
      ),
    );
    assert.ok(
      calls.some(
        (call) =>
          call.args[0] === 'cp' &&
          call.args[1] === '/host/input.txt' &&
          call.args[2] === `${containerName}:/sandbox/input.txt`,
      ),
    );
    assert.ok(
      calls.some(
        (call) =>
          call.args[0] === 'cp' &&
          call.args[1] === `${containerName}:/sandbox/output.txt` &&
          call.args[2] === '/host/output.txt',
      ),
    );
  } finally {
    await handle.close();
  }
});
