import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {EventEmitter} from 'node:events';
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
import {test} from 'node:test';
import {PassThrough} from 'node:stream';

const DINDTEST_COMPOSE_FILE = '.sandcastle/compose.yaml';
const DINDTEST_PROJECT_NAME = 'sandcastle-llm-hanabi-dindtest';

interface FakeDockerCall {
  readonly args: readonly string[];
  readonly cwd: string;
  readonly composeFiles?: readonly {
    readonly path: string;
    readonly text: string;
  }[];
}

interface FakeGitCall {
  readonly args: readonly string[];
  readonly cwd: string;
  readonly terminalPrompt: string | undefined;
}

function countOccurrences(text: string, needle: string): number {
  return text.split(needle).length - 1;
}

function expectedHanabiCommand(configPath: string): string {
  return `uv run hanabi-live --config ${configPath}`;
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

function createFakeDocker(t: Parameters<typeof test>[1]) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'dindtest-fake-docker-'));
  const dockerPath = path.join(testRoot, 'docker');
  const logPath = path.join(testRoot, 'docker.jsonl');
  const originalPath = process.env.PATH;
  const originalLog = process.env.FAKE_DINDTEST_DOCKER_LOG;
  writeFileSync(logPath, '', 'utf8');

  writeFileSync(
    dockerPath,
    `#!/usr/bin/env node
const {appendFileSync, readFileSync} = require('node:fs');

const args = process.argv.slice(2);
const composeFiles = [];
const composeCommandIndex = args[0] === 'compose'
  ? args.findIndex((arg, index) =>
      index > 0 && ['down', 'logs', 'ps', 'rm', 'run', 'stop', 'up'].includes(arg),
    )
  : -1;
const composeOptionsEnd = composeCommandIndex === -1 ? args.length : composeCommandIndex;
for (let i = 0; i < composeOptionsEnd; i += 1) {
  if (args[i] === '-f') {
    composeFiles.push({
      path: args[i + 1],
      text: readFileSync(args[i + 1], 'utf8'),
    });
  }
}
appendFileSync(
  process.env.FAKE_DINDTEST_DOCKER_LOG,
  JSON.stringify({args, cwd: process.cwd(), composeFiles}) + '\\n',
);

if (
  args[0] === 'compose' &&
  args.includes('ps') &&
  args.includes('--quiet')
) {
  process.stdout.write('agent-container\\n');
  process.exit(0);
}

if (args[0] === 'exec') {
  process.stdout.write('join http://localhost:5000\\n');
  process.exit(0);
}

process.exit(0);
`,
    'utf8',
  );
  chmodSync(dockerPath, 0o755);

  process.env.PATH = `${testRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.FAKE_DINDTEST_DOCKER_LOG = logPath;

  t.after(() => {
    if (originalPath === undefined) {
      delete process.env.PATH;
    } else {
      process.env.PATH = originalPath;
    }
    if (originalLog === undefined) {
      delete process.env.FAKE_DINDTEST_DOCKER_LOG;
    } else {
      process.env.FAKE_DINDTEST_DOCKER_LOG = originalLog;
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

function createFakeGit(t: Parameters<typeof test>[1]) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'dindtest-fake-git-'));
  const gitPath = path.join(testRoot, 'git');
  const logPath = path.join(testRoot, 'git.jsonl');
  const originalPath = process.env.PATH;
  const originalLog = process.env.FAKE_DINDTEST_GIT_LOG;
  writeFileSync(logPath, '', 'utf8');

  writeFileSync(
    gitPath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');

const args = process.argv.slice(2);
appendFileSync(
  process.env.FAKE_DINDTEST_GIT_LOG,
  JSON.stringify({
    args,
    cwd: process.cwd(),
    terminalPrompt: process.env.GIT_TERMINAL_PROMPT,
  }) + '\\n',
);

process.exit(0);
`,
    'utf8',
  );
  chmodSync(gitPath, 0o755);

  process.env.PATH = `${testRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.FAKE_DINDTEST_GIT_LOG = logPath;

  t.after(() => {
    if (originalPath === undefined) {
      delete process.env.PATH;
    } else {
      process.env.PATH = originalPath;
    }
    if (originalLog === undefined) {
      delete process.env.FAKE_DINDTEST_GIT_LOG;
    } else {
      process.env.FAKE_DINDTEST_GIT_LOG = originalLog;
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

function createFakeHome(t: Parameters<typeof test>[1]) {
  const homePath = mkdtempSync(path.join(tmpdir(), 'dindtest-home-'));
  const codexPath = path.join(homePath, '.codex');
  const agentsPath = path.join(homePath, '.agents');
  const originalHome = process.env.HOME;

  mkdirSync(codexPath, {recursive: true});
  mkdirSync(agentsPath, {recursive: true});
  writeFileSync(path.join(codexPath, 'auth.json'), '{}\n', 'utf8');
  process.env.HOME = homePath;

  t.after(() => {
    if (originalHome === undefined) {
      delete process.env.HOME;
    } else {
      process.env.HOME = originalHome;
    }
    rmSync(homePath, {recursive: true, force: true});
  });

  return {agentsPath, authPath: path.join(codexPath, 'auth.json')};
}

function createSandcastleMockLoader(): string {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'dindtest-mock-'));
  const loaderPath = path.join(testRoot, 'loader.mjs');
  const sandcastlePath = path.join(testRoot, 'sandcastle.mjs');
  const dockerPath = path.join(testRoot, 'docker.mjs');
  const sandcastleSource = `
    import {appendFileSync} from 'node:fs';

    const record = (event) => {
      appendFileSync(process.env.DINDTEST_MOCK_LOG, JSON.stringify(event) + '\\n');
    };

    export function codex(model, options) {
      return {type: 'codex', model, options};
    }

    export async function run(options) {
      record({type: 'run', options});
      if (process.env.DINDTEST_MOCK_USE_PROVIDER_CREATE === '1') {
        const sandbox = await options.sandbox.create({
          worktreePath: process.env.DINDTEST_MOCK_WORKTREE,
          hostRepoPath: process.cwd(),
          mounts: [
            {
              hostPath: process.env.DINDTEST_MOCK_WORKTREE,
              sandboxPath: '/home/agent/workspace',
            },
          ],
          env: {},
        });
        await sandbox.close();
      }
      return {commits: []};
    }

    export async function createSandbox(options) {
      record({type: 'createSandbox', options});
      if (process.env.DINDTEST_MOCK_USE_PROVIDER_CREATE === '1') {
        return await options.sandbox.create({
          worktreePath: process.env.DINDTEST_MOCK_WORKTREE,
          hostRepoPath: process.cwd(),
          mounts: [
            {
              hostPath: process.env.DINDTEST_MOCK_WORKTREE,
              sandboxPath: '/home/agent/workspace',
            },
          ],
          env: {},
        });
      }
      return {
        worktreePath: process.env.DINDTEST_MOCK_WORKTREE,
        exec: async (command, execOptions) => {
          record({
            type: 'exec',
            command,
            streamsLines: typeof execOptions?.onLine === 'function',
          });
          execOptions?.onLine?.('join http://localhost:5000');
          return {stdout: '', stderr: '', exitCode: 0};
        },
        close: async () => {
          record({type: 'close'});
          return {preservedWorktreePath: '/tmp/dindtest-preserved-worktree'};
        },
      };
    }

    export function createBindMountSandboxProvider(options) {
      return {
        tag: 'bind-mount',
        name: options.name,
        env: options.env ?? {},
        sandboxHomedir: options.sandboxHomedir,
        create: options.create,
      };
    }
  `;
  const dockerSource = `
    export function docker(options = {}) {
      return {
        tag: 'bind-mount',
        name: 'docker',
        imageName: options.imageName,
        env: options.env ?? {},
        mounts: options.mounts ?? [],
        sandboxHomedir: '/home/agent',
        create: async () => ({
          worktreePath: '/home/agent/workspace',
          exec: async () => ({stdout: '', stderr: '', exitCode: 0}),
          close: async () => undefined,
        }),
      };
    }
  `;
  writeFileSync(sandcastlePath, sandcastleSource, 'utf8');
  writeFileSync(dockerPath, dockerSource, 'utf8');

  const loaderSource = `
    import {registerHooks} from 'node:module';

    const modules = new Map([
      ['@ai-hero/sandcastle', new URL('./sandcastle.mjs', import.meta.url).href],
      ['@ai-hero/sandcastle/sandboxes/docker', new URL('./docker.mjs', import.meta.url).href],
    ]);

    registerHooks({
      resolve(specifier, context, nextResolve) {
        const url = modules.get(specifier);
        if (url !== undefined) {
          return {
            url,
            shortCircuit: true,
          };
        }
        return nextResolve(specifier, context);
      },
    });
  `;

  writeFileSync(loaderPath, loaderSource, 'utf8');
  return loaderPath;
}

function runDindtestWithMock(
  t: Parameters<typeof test>[1],
  args: readonly string[],
  options: {
    readonly useProviderCreate?: boolean;
    readonly withGitmodules?: boolean;
  } = {},
) {
  const loaderPath = createSandcastleMockLoader();
  const fakeHome = createFakeHome(t);
  const worktreePath = mkdtempSync(path.join(tmpdir(), 'dindtest-worktree-'));
  if (options.withGitmodules === true) {
    writeFileSync(
      path.join(worktreePath, '.gitmodules'),
      '[submodule "third_party/willflame-bot"]\n',
      'utf8',
    );
  }
  const logPath = path.join(path.dirname(loaderPath), 'events.jsonl');
  t.after(() => {
    rmSync(path.dirname(loaderPath), {recursive: true, force: true});
    rmSync(worktreePath, {recursive: true, force: true});
  });

  const env = {
    ...process.env,
    DINDTEST_MOCK_LOG: logPath,
    DINDTEST_MOCK_WORKTREE: worktreePath,
    GH_TOKEN: 'gh-token',
  };
  if (options.useProviderCreate === true) {
    env.DINDTEST_MOCK_USE_PROVIDER_CREATE = '1';
  }

  const result = spawnSync(
    process.execPath,
    [
      '--import',
      'tsx',
      '--import',
      loaderPath,
      '.sandcastle/dindtest.mts',
      ...args,
    ],
    {
      cwd: process.cwd(),
      encoding: 'utf8',
      env,
    },
  );
  const events = result.status === 0
    ? readFileSync(logPath, 'utf8')
        .trim()
        .split('\n')
        .filter(Boolean)
        .map((line) => JSON.parse(line))
    : [];

  return {fakeHome, result, events, worktreePath};
}

function runDindtestCli(args: readonly string[]) {
  return spawnSync(
    process.execPath,
    ['--import', 'tsx', '.sandcastle/dindtest.mts', ...args],
    {
      cwd: process.cwd(),
      encoding: 'utf8',
      env: {...process.env},
    },
  );
}

test('dindtest --exec runs the Hanabi command in a Sandcastle sandbox and leaves lifecycle cleanup to Sandcastle', (t) => {
  const {result, events} = runDindtestWithMock(t, [
    '--config',
    'configs/hanabi_live/docker_willflame.yaml',
    '--exec',
  ]);

  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /join http:\/\/localhost:5000/);

  const createSandbox = events.find(
    (event) => event.type === 'createSandbox',
  );
  assert.ok(createSandbox);
  assert.match(
    createSandbox.options.branch,
    /^sandcastle\/dindtest-exec-\d+$/,
  );
  assert.equal(createSandbox.options.sandbox.name, 'docker-compose');
  assert.equal(createSandbox.options.copyToWorktree, undefined);
  assert.equal(createSandbox.options.hooks, undefined);

  assert.deepEqual(
    events
      .filter((event) => event.type === 'exec' || event.type === 'close')
      .map((event) => event.type),
    ['exec', 'close'],
  );
  assert.equal(
    events.find((event) => event.type === 'exec')?.command,
    expectedHanabiCommand('configs/hanabi_live/docker_willflame.yaml'),
  );
});

test('dindtest --exec starts the .sandcastle Compose topology', (t) => {
  const fakeDocker = createFakeDocker(t);
  const {result} = runDindtestWithMock(
    t,
    [
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {useProviderCreate: true},
  );

  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /join http:\/\/localhost:5000/);

  const composeRunCall = fakeDocker
    .readCalls()
    .find((call) => call.args[0] === 'compose' && call.args.includes('run'));
  assert.ok(composeRunCall);
  const files = composeFiles(composeRunCall.args);
  assert.equal(files[0], 'compose.yaml');
  assert.equal(composeRunCall.cwd, providerComposeDirectory());
  assert.equal(
    composeRunCall.args[composeRunCall.args.indexOf('--project-directory') + 1],
    providerComposeDirectory(),
  );
  assert.equal(composeRunCall.args.at(-1), 'agent');
});

test('dindtest --exec and prompt mode use the same stable Compose project name', (t) => {
  const fakeDocker = createFakeDocker(t);

  const execRun = runDindtestWithMock(
    t,
    [
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {useProviderCreate: true},
  );
  assert.equal(execRun.result.status, 0, execRun.result.stderr);

  const promptRun = runDindtestWithMock(
    t,
    ['--config', 'configs/hanabi_live/docker_willflame.yaml'],
    {useProviderCreate: true},
  );
  assert.equal(promptRun.result.status, 0, promptRun.result.stderr);

  const projectNames = fakeDocker
    .readCalls()
    .filter((call) => call.args[0] === 'compose' && call.args.includes('run'))
    .map((call) => composeProjectName(call.args));

  assert.deepEqual(projectNames, [
    DINDTEST_PROJECT_NAME,
    DINDTEST_PROJECT_NAME,
  ]);
});

test('dindtest --exec starts Compose with worktree, auth, and skills mounts', (t) => {
  const fakeDocker = createFakeDocker(t);
  const {fakeHome, result} = runDindtestWithMock(
    t,
    [
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {useProviderCreate: true},
  );

  assert.equal(result.status, 0, result.stderr);

  const composeRunCall = fakeDocker
    .readCalls()
    .find((call) => call.args[0] === 'compose' && call.args.includes('run'));
  assert.ok(composeRunCall, 'Expected docker compose run to start the agent.');
  assert.deepEqual(
    composeRunCall.args.filter((arg) => arg === '-v'),
    ['-v', '-v', '-v'],
  );
  assert.ok(
    composeRunCall.args.includes(
      `${fakeHome.authPath}:/home/agent/.codex/auth.json:ro`,
    ),
  );
  assert.ok(
    composeRunCall.args.includes(
      `${fakeHome.agentsPath}:/home/agent/.agents:ro`,
    ),
  );
});

test('dindtest --exec mounts the worktree at the host path for host-daemon Docker', (t) => {
  const fakeDocker = createFakeDocker(t);
  const {result, worktreePath} = runDindtestWithMock(
    t,
    [
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {useProviderCreate: true},
  );

  assert.equal(result.status, 0, result.stderr);

  const composeRunCall = fakeDocker
    .readCalls()
    .find((call) => call.args[0] === 'compose' && call.args.includes('run'));
  assert.ok(composeRunCall, 'Expected docker compose run to start the agent.');

  const files = composeFiles(composeRunCall.args);
  assert.equal(files[0], 'compose.yaml');
  assert.equal(files.length, 1);
  assert.ok(composeRunCall.args.includes(`${worktreePath}:${worktreePath}`));
  assert.equal(
    composeRunCall.args[composeRunCall.args.indexOf('--workdir') + 1],
    worktreePath,
  );
});

test('dindtest --exec prepares declared submodules through the Compose provider', (t) => {
  createFakeDocker(t);
  const fakeGit = createFakeGit(t);
  const {result, worktreePath} = runDindtestWithMock(
    t,
    [
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {useProviderCreate: true, withGitmodules: true},
  );

  assert.equal(result.status, 0, result.stderr);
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
  ]);
});

test('dindtest gives Sandcastle the Compose provider with host-socket shim env', (t) => {
  const {result, events} = runDindtestWithMock(t, [
    '--config',
    'configs/hanabi_live/docker_willflame.yaml',
    '--exec',
  ]);

  assert.equal(result.status, 0, result.stderr);

  const createSandbox = events.find(
    (event) => event.type === 'createSandbox',
  );
  assert.ok(createSandbox);
  assert.equal(createSandbox.options.sandbox.name, 'docker-compose');
  assert.deepEqual(createSandbox.options.sandbox.env, {
    COMPOSE_PROJECT_NAME: DINDTEST_PROJECT_NAME,
    DOCKER_HOST: 'unix:///run/sandcastle/docker.sock',
    SANDCASTLE_AGENT_CONTAINER_NAME: `${DINDTEST_PROJECT_NAME}-agent`,
  });
});

test('dindtest prompt mode starts a Sandcastle run with the Hanabi command and Compose provider', (t) => {
  const {result, events} = runDindtestWithMock(t, [
    '--config',
    'configs/hanabi_live/docker_willflame.yaml',
  ]);

  assert.equal(result.status, 0, result.stderr);

  const run = events.find((event) => event.type === 'run');
  assert.ok(run);
  assert.equal(run.options.name, 'hanabi-live');
  assert.equal(run.options.sandbox.name, 'docker-compose');
  assert.equal(run.options.copyToWorktree, undefined);
  assert.equal(run.options.maxIterations, 1);
  assert.deepEqual(run.options.branchStrategy, {type: 'head'});
  assert.deepEqual(run.options.logging, {type: 'stdout'});
  assert.deepEqual(run.options.agent, {
    type: 'codex',
    model: 'gpt-5.5',
    options: {
      effort: 'xhigh',
      env: {CODEX_HOME: '/home/agent/.codex'},
    },
  });
  assert.ok(
    run.options.prompt.includes(
      `Run this command: \`${expectedHanabiCommand('configs/hanabi_live/docker_willflame.yaml')}\``,
    ),
  );
  assert.match(run.options.prompt, /COMPLETE/);
  assert.equal(run.options.hooks, undefined);
  assert.equal(
    events.some((event) => event.type === 'createSandbox'),
    false,
  );
});

test('dindtest rejects --docker', () => {
  const result = runDindtestCli([
    '--docker',
    '--config',
    'configs/hanabi_live/docker_willflame.yaml',
  ]);

  assert.equal(result.status, 1);
  assert.equal(result.stdout, '');
  assert.match(result.stderr, /unknown option '--docker'/);
});

test('dindtest Compose topology keeps static services separate from dynamic Sandcastle mounts', () => {
  const topology = readFileSync(DINDTEST_COMPOSE_FILE, 'utf8');

  assert.doesNotMatch(topology, /^name:/m);
  assert.match(
    topology,
    /agent:\n(?:.*\n)*?\s+image: sandcastle:llm-hanabi$/m,
  );
  assert.doesNotMatch(topology, /depends_on:/);
  assert.doesNotMatch(topology, /^\s+container_name:/m);
  assert.match(topology, /DOCKER_HOST: unix:\/\/\/run\/sandcastle\/docker\.sock/);
  assert.match(topology, /SANDCASTLE_HOST_DOCKER_SOCKET: \/run\/host-docker\.sock/);
  assert.match(
    topology,
    /\$\{SANDCASTLE_HOST_DOCKER_SOCKET:-\/var\/run\/docker\.sock\}:\/run\/host-docker\.sock/,
  );
  assert.match(topology, /command: \["\/usr\/local\/bin\/sandcastle-agent-start"\]/);
  assert.doesNotMatch(topology, /network_mode:/);
  assert.doesNotMatch(topology, /^\s+working_dir:/m);
  assert.doesNotMatch(topology, /GH_TOKEN:/);
  assert.doesNotMatch(topology, /\.codex-host/);
  assert.doesNotMatch(topology, /\.agents/);

  assert.doesNotMatch(topology, /^  docker:/m);
  assert.doesNotMatch(topology, /docker:dind/);
  assert.doesNotMatch(topology, /privileged: true/);
  assert.doesNotMatch(topology, /healthcheck:/);

  assert.doesNotMatch(topology, /^\s*ports:/m);
  assert.doesNotMatch(topology, /2375:2375/);

  assert.equal(
    countOccurrences(topology, 'source: ${SANDCASTLE_HOST_WORKTREE_PATH:'),
    0,
  );
  assert.equal(
    countOccurrences(topology, 'target: ${SANDCASTLE_CONTAINER_WORKTREE_PATH:'),
    0,
  );
  assert.doesNotMatch(topology, /docker-cache/);
});

test('dindtest requires a config', () => {
  const result = runDindtestCli(['--exec']);

  assert.equal(result.status, 1);
  assert.equal(result.stdout, '');
  assert.match(
    result.stderr,
    /required option '--config <path-to-yaml>' not specified/,
  );
});

test('sandcastle docker reset stops the stable Compose project and agent service', (t) => {
  const fakeDocker = createFakeDocker(t);

  const result = spawnSync(process.execPath, ['.sandcastle/docker-reset.mjs'], {
    cwd: process.cwd(),
    encoding: 'utf8',
    env: process.env,
  });

  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(
    fakeDocker.readCalls().map((call) => call.args),
    [
      [
        'compose',
        '-f',
        '.sandcastle/compose.yaml',
        '--project-directory',
        '.sandcastle',
        '-p',
        DINDTEST_PROJECT_NAME,
        'down',
        '--remove-orphans',
      ],
      [
        'compose',
        '-f',
        '.sandcastle/compose.yaml',
        '--project-directory',
        '.sandcastle',
        '-p',
        DINDTEST_PROJECT_NAME,
        'rm',
        '--stop',
        '-f',
        'agent',
      ],
    ],
  );
});

test('package sandcastle docker reset script uses the reset helper', () => {
  const packageJson = JSON.parse(readFileSync('package.json', 'utf8'));

  assert.equal(
    packageJson.scripts['sandcastle:docker-reset'],
    'node .sandcastle/docker-reset.mjs',
  );
});

test('dindtest --exec passes the CLI config path directly to hanabi-live', (t) => {
  const {result, events} = runDindtestWithMock(t, [
    '--config',
    '../outside.yaml',
    '--exec',
  ]);

  assert.equal(result.status, 0, result.stderr);
  assert.equal(
    events.find((event) => event.type === 'exec')?.command,
    expectedHanabiCommand('../outside.yaml'),
  );
});
