import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {EventEmitter} from 'node:events';
import {
  chmodSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';
import {PassThrough} from 'node:stream';

const DINDTEST_COMPOSE_FILE = '.sandcastle/compose.yaml';
const EXPECTED_PREPARE_SUBMODULES_COMMAND =
  'GIT_TERMINAL_PROMPT=0 git submodule sync --recursive -- third_party/hanabi-live third_party/willflame-bot && ' +
  'GIT_TERMINAL_PROMPT=0 git submodule update --init --recursive -- third_party/hanabi-live third_party/willflame-bot && ' +
  'test -f third_party/hanabi-live/install/database_schema.sql && ' +
  'test -f third_party/willflame-bot/package.json';
const DINDTEST_SUBMODULE_TIMEOUT_MS = 300_000;
const EXPECTED_HANABI_LIVE_DEPENDENCIES = [
  'pyyaml',
  'websockets',
] as const;

interface FakeDockerCall {
  readonly args: readonly string[];
  readonly cwd: string;
}

function countOccurrences(text: string, needle: string): number {
  return text.split(needle).length - 1;
}

function expectedHanabiCommand(configPath: string): string {
  return [
    'python3 -m venv .dindtest-venv',
    '. .dindtest-venv/bin/activate',
    [
      'python -m pip install',
      '--disable-pip-version-check',
      '--timeout 300',
      '--retries 10',
      '--quiet',
      ...EXPECTED_HANABI_LIVE_DEPENDENCIES,
    ].join(' '),
    [
      'PYTHONPATH=src',
      'python -m hanabi_live.cli',
      `--config ${configPath}`,
      '--no-browser',
    ].join(' '),
  ].join(' && ');
}

function commandCalls(calls: readonly FakeDockerCall[]) {
  return calls.map((call) => ['docker', ...call.args]);
}

function createFakeDocker(t: Parameters<typeof test>[1]) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'dindtest-fake-docker-'));
  const dockerPath = path.join(testRoot, 'docker');
  const logPath = path.join(testRoot, 'docker.jsonl');
  const originalPath = process.env.PATH;
  const originalLog = process.env.FAKE_DINDTEST_DOCKER_LOG;

  writeFileSync(
    dockerPath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');

const args = process.argv.slice(2);
appendFileSync(
  process.env.FAKE_DINDTEST_DOCKER_LOG,
  JSON.stringify({args, cwd: process.cwd()}) + '\\n',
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

function createSandcastleMockLoader(): string {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'dindtest-mock-'));
  const loaderPath = path.join(testRoot, 'loader.mjs');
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
  const loaderSource = `
    import {registerHooks} from 'node:module';

    const modules = new Map([
      ['@ai-hero/sandcastle', ${JSON.stringify(sandcastleSource)}],
      ['@ai-hero/sandcastle/sandboxes/docker', ${JSON.stringify(dockerSource)}],
    ]);

    registerHooks({
      resolve(specifier, context, nextResolve) {
        const source = modules.get(specifier);
        if (source !== undefined) {
          return {
            url: 'data:text/javascript,' + encodeURIComponent(source),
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
    readonly copyToWorktree?: string;
    readonly useProviderCreate?: boolean;
  } = {},
) {
  const loaderPath = createSandcastleMockLoader();
  const worktreePath = mkdtempSync(path.join(tmpdir(), 'dindtest-worktree-'));
  const logPath = path.join(path.dirname(loaderPath), 'events.jsonl');
  t.after(() => {
    rmSync(path.dirname(loaderPath), {recursive: true, force: true});
    rmSync(worktreePath, {recursive: true, force: true});
  });

  const env = {
    ...process.env,
    DINDTEST_MOCK_LOG: logPath,
    DINDTEST_MOCK_WORKTREE: worktreePath,
    DINDTEST_COPY_TO_WORKTREE: options.copyToWorktree ?? '',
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

  return {result, events};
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

test('dindtest --docker --exec runs the Hanabi command in a Sandcastle sandbox and leaves lifecycle cleanup to Sandcastle', (t) => {
  const {result, events} = runDindtestWithMock(t, [
    '--docker',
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
  assert.deepEqual(createSandbox.options.hooks, {
    host: {
      onWorktreeReady: [
        {
          command: EXPECTED_PREPARE_SUBMODULES_COMMAND,
          timeoutMs: DINDTEST_SUBMODULE_TIMEOUT_MS,
        },
      ],
    },
  });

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

test('dindtest --docker --exec copies dirty working tree files into the Sandcastle worktree', (t) => {
  const {result, events} = runDindtestWithMock(
    t,
    [
      '--docker',
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {
      copyToWorktree: [
        'src/hanabi_live/cli.py',
        'configs/hanabi_live/docker_willflame.yaml',
      ].join('\n'),
    },
  );

  assert.equal(result.status, 0, result.stderr);

  const createSandbox = events.find(
    (event) => event.type === 'createSandbox',
  );
  assert.ok(createSandbox);
  assert.deepEqual(createSandbox.options.copyToWorktree, [
    'src/hanabi_live/cli.py',
    'configs/hanabi_live/docker_willflame.yaml',
  ]);
});

test('dindtest --docker --exec uses default Compose discovery from .sandcastle', (t) => {
  const fakeDocker = createFakeDocker(t);
  const {result} = runDindtestWithMock(
    t,
    [
      '--docker',
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {useProviderCreate: true},
  );

  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /join http:\/\/localhost:5000/);

  const startupCalls = fakeDocker
    .readCalls()
    .filter((call) => call.args[0] === 'compose')
    .slice(0, 3);
  assert.deepEqual(commandCalls(startupCalls), [
    ['docker', 'compose', 'down', '--remove-orphans'],
    ['docker', 'compose', 'up', '--wait', '--remove-orphans'],
    ['docker', 'compose', 'ps', '--quiet', 'agent'],
  ]);
  assert.deepEqual(
    startupCalls.map((call) => call.cwd),
    [
      path.resolve('.sandcastle'),
      path.resolve('.sandcastle'),
      path.resolve('.sandcastle'),
    ],
  );
});

test('dindtest --docker gives Sandcastle the Compose provider without provider env', (t) => {
  const {result, events} = runDindtestWithMock(t, [
    '--docker',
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
  assert.deepEqual(createSandbox.options.sandbox.env, {});
});

test('dindtest --exec uses the standard Docker provider with Codex mounts and no provider env', (t) => {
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
  assert.equal(createSandbox.options.sandbox.name, 'docker');
  assert.deepEqual(createSandbox.options.sandbox.env, {});
  assert.deepEqual(createSandbox.options.sandbox.mounts, [
    {
      hostPath: '~/.codex-shared',
      sandboxPath: '/home/agent/.codex-host',
      readonly: true,
    },
    {
      hostPath: '~/.agents',
      sandboxPath: '/home/agent/.agents',
      readonly: true,
    },
  ]);
});

test('dindtest --docker prompt mode starts a Sandcastle run with the Hanabi command and sandbox hooks', (t) => {
  const {result, events} = runDindtestWithMock(t, [
    '--docker',
    '--config',
    'configs/hanabi_live/docker_willflame.yaml',
  ]);

  assert.equal(result.status, 0, result.stderr);

  const run = events.find((event) => event.type === 'run');
  assert.ok(run);
  assert.equal(run.options.name, 'hanabi-live');
  assert.equal(run.options.sandbox.name, 'docker-compose');
  assert.equal(run.options.maxIterations, 1);
  assert.deepEqual(run.options.branchStrategy, {type: 'head'});
  assert.deepEqual(run.options.logging, {type: 'stdout', verbose: true});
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
  assert.match(run.options.prompt, /DINDTEST_COMPLETE/);
  assert.deepEqual(run.options.hooks.host, {
    onWorktreeReady: [
      {
        command: EXPECTED_PREPARE_SUBMODULES_COMMAND,
        timeoutMs: DINDTEST_SUBMODULE_TIMEOUT_MS,
      },
    ],
  });
  const sandboxReadyCommand =
    run.options.hooks.sandbox.onSandboxReady[0].command;
  assert.match(sandboxReadyCommand, /rm -rf \/home\/agent\/\.codex/);
  assert.match(sandboxReadyCommand, /test -s \/home\/agent\/\.codex\/auth\.json/);
  assert.match(
    sandboxReadyCommand,
    /test -s \/home\/agent\/\.codex\/config\.toml/,
  );
  assert.equal(
    events.some((event) => event.type === 'createSandbox'),
    false,
  );
});

test('dindtest Compose topology declares the loopback DinD sidecar and Docker-client agent', () => {
  const topology = readFileSync(DINDTEST_COMPOSE_FILE, 'utf8');

  assert.match(topology, /^name: sandcastle-llm-hanabi-dindtest$/m);
  assert.match(
    topology,
    /agent:\n(?:.*\n)*?\s+image: sandcastle:llm-hanabi$/m,
  );
  assert.doesNotMatch(topology, /^\s+container_name:/m);
  assert.match(topology, /DOCKER_HOST: tcp:\/\/127\.0\.0\.1:2375/);
  assert.match(topology, /network_mode: service:dind/);

  assert.match(topology, /dind:\n(?:.*\n)*?\s+image: docker:dind/);
  assert.match(topology, /privileged: true/);
  assert.match(topology, /--host=tcp:\/\/127\.0\.0\.1:2375/);
  assert.match(topology, /--tls=false/);

  assert.doesNotMatch(topology, /^\s*ports:/m);
  assert.doesNotMatch(topology, /2375:2375/);

  assert.equal(
    countOccurrences(topology, 'source: ${SANDCASTLE_HOST_WORKTREE_PATH:'),
    2,
  );
  assert.equal(
    countOccurrences(topology, 'target: ${SANDCASTLE_CONTAINER_WORKTREE_PATH:'),
    2,
  );
  assert.match(topology, /sandcastle-llm-hanabi-dind-cache:\/var\/lib\/docker/);
  assert.match(topology, /name: sandcastle-llm-hanabi-dind-cache/);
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
