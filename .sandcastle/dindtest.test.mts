import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {EventEmitter} from 'node:events';
import {
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';
import {PassThrough} from 'node:stream';

import {
  DOCKER_CAPABLE_IMAGE_NAME,
  DOCKER_CAPABLE_WORKTREE_PATH,
  DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV,
  DOCKER_COMPOSE_HOST_WORKTREE_ENV,
  DOCKER_COMPOSE_MOUNTS_ENV,
  DIND_SIDECAR_CONTAINER_NAME,
  DIND_CACHE_VOLUME_NAME,
  type DockerComposeDriver,
} from './provider.mts';
import {
  PREPARE_CODEX_HOME_COMMAND,
  buildHanabiLiveCommand,
  buildDindtestProvider,
  DINDTEST_AGENT_CONTAINER_NAME,
  DINDTEST_CODEX_SHARED_HOST_PATH_ENV,
  DINDTEST_COMPOSE_FILE,
  DINDTEST_COMPOSE_PROJECT_NAME,
  DINDTEST_AGENT_SERVICE_NAME,
  DINDTEST_AGENTS_HOST_PATH_ENV,
  DINDTEST_PREPARE_SUBMODULES_COMMAND,
  DINDTEST_SUBMODULE_TIMEOUT_MS,
  resolveConfigPath,
} from './dindtest.mts';

function createDriver(existingContainers: readonly string[]) {
  const execCalls: {
    command: string;
    args: readonly string[];
    env?: NodeJS.ProcessEnv;
  }[] = [];

  const driver: DockerComposeDriver = {
    exec: async (command, args, options) => {
      execCalls.push({command, args, env: options?.env});
      if (
        args[0] === 'ps' &&
        args.includes('-a') &&
        args.includes('--format')
      ) {
        return {stdout: `${existingContainers.join('\n')}\n`, stderr: ''};
      }
      if (
        args[0] === 'compose' &&
        args.includes('ps') &&
        args.includes('--quiet')
      ) {
        return {stdout: 'agent-container\n', stderr: ''};
      }
      return {stdout: '', stderr: ''};
    },
    execSync: (command, args, options) => {
      execCalls.push({command, args, env: options?.env});
    },
    spawn: (command, args) => {
      const proc = new EventEmitter() as EventEmitter & {
        stdin: PassThrough;
        stdout: PassThrough;
        stderr: PassThrough;
      };
      proc.stdin = new PassThrough();
      proc.stdout = new PassThrough();
      proc.stderr = new PassThrough();

      queueMicrotask(() => {
        proc.stdout.end('');
        proc.stderr.end('');
        proc.emit('close', 0);
      });

      return proc as never;
    },
  };

  return {driver, execCalls};
}

function countOccurrences(text: string, needle: string): number {
  return text.split(needle).length - 1;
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
) {
  const loaderPath = createSandcastleMockLoader();
  const worktreePath = mkdtempSync(path.join(tmpdir(), 'dindtest-worktree-'));
  const logPath = path.join(path.dirname(loaderPath), 'events.jsonl');
  t.after(() => {
    rmSync(path.dirname(loaderPath), {recursive: true, force: true});
    rmSync(worktreePath, {recursive: true, force: true});
  });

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
      env: {
        ...process.env,
        DINDTEST_MOCK_LOG: logPath,
        DINDTEST_MOCK_WORKTREE: worktreePath,
        GH_TOKEN: 'gh-token',
      },
    },
  );
  const events = readFileSync(logPath, 'utf8')
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line));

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

test('dindtest --docker selects the Compose provider without leaking nested Docker host to host Docker commands', async (t) => {
  const originalDockerHost = process.env.DOCKER_HOST;
  delete process.env.DOCKER_HOST;
  t.after(() => {
    if (originalDockerHost === undefined) {
      delete process.env.DOCKER_HOST;
      return;
    }
    process.env.DOCKER_HOST = originalDockerHost;
  });

  const {driver, execCalls} = createDriver([
    DINDTEST_AGENT_CONTAINER_NAME,
    DIND_SIDECAR_CONTAINER_NAME,
  ]);
  const provider = buildDindtestProvider({
    withDocker: true,
    githubToken: 'gh-token',
    dockerComposeDriver: driver,
  }) as any;

  assert.equal(provider.name, 'docker-compose');
  assert.equal(provider.imageName, DOCKER_CAPABLE_IMAGE_NAME);
  assert.equal(provider.env.GH_TOKEN, 'gh-token');
  assert.equal(provider.env.DOCKER_HOST, undefined);
  assert.equal(provider.env.UV_PROJECT_ENVIRONMENT, undefined);
  assert.equal(provider.env.UV_CACHE_DIR, undefined);

  const handle = await provider.create({
    worktreePath: '/tmp/sandcastle-worktree',
    hostRepoPath: '/repo',
    mounts: [
      {
        hostPath: '/tmp/sandcastle-worktree',
        sandboxPath: DOCKER_CAPABLE_WORKTREE_PATH,
      },
    ],
    env: {},
  });

  assert.deepEqual(
    execCalls.map((call) => [call.command, ...call.args]),
    [
      ['docker', 'image', 'inspect', 'docker:dind', '--format', '{{.Id}}'],
      ['docker', 'ps', '-a', '--format', '{{.Names}}'],
      ['docker', 'rm', '-f', DINDTEST_AGENT_CONTAINER_NAME],
      ['docker', 'rm', '-f', DIND_SIDECAR_CONTAINER_NAME],
      [
        'docker',
        'compose',
        '--project-name',
        DINDTEST_COMPOSE_PROJECT_NAME,
        '--file',
        DINDTEST_COMPOSE_FILE,
        'up',
        '-d',
      ],
      [
        'docker',
        'compose',
        '--project-name',
        DINDTEST_COMPOSE_PROJECT_NAME,
        '--file',
        DINDTEST_COMPOSE_FILE,
        'ps',
        '--quiet',
        DINDTEST_AGENT_SERVICE_NAME,
      ],
      [
        'docker',
        'exec',
        'agent-container',
        'sh',
        '-c',
        `docker version >/dev/null && test -d ${DOCKER_CAPABLE_WORKTREE_PATH}`,
      ],
    ],
  );

  const composeEnv = execCalls.find((call) =>
    call.args.includes('up'),
  )?.env;
  assert.equal(composeEnv?.DOCKER_HOST, undefined);
  assert.equal(
    composeEnv?.[DOCKER_COMPOSE_HOST_WORKTREE_ENV],
    '/tmp/sandcastle-worktree',
  );
  assert.equal(
    composeEnv?.[DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV],
    DOCKER_CAPABLE_WORKTREE_PATH,
  );
  assert.equal(composeEnv?.GH_TOKEN, 'gh-token');
  assert.equal(
    composeEnv?.[DINDTEST_CODEX_SHARED_HOST_PATH_ENV]?.endsWith(
      '/.codex-shared',
    ),
    true,
  );
  assert.equal(
    composeEnv?.[DINDTEST_AGENTS_HOST_PATH_ENV]?.endsWith('/.agents'),
    true,
  );

  const mounts = JSON.parse(composeEnv?.[DOCKER_COMPOSE_MOUNTS_ENV] ?? '[]');
  assert.deepEqual(
    mounts.map((mount: {sandboxPath: string; readonly?: boolean}) => [
      mount.sandboxPath,
      mount.readonly ?? false,
    ]),
    [
      [DOCKER_CAPABLE_WORKTREE_PATH, false],
      ['/home/agent/.codex-host', true],
      ['/home/agent/.agents', true],
    ],
  );

  await handle.close();
});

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
          command: DINDTEST_PREPARE_SUBMODULES_COMMAND,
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
    'uv run --no-cache hanabi-live --config configs/hanabi_live/docker_willflame.yaml --no-browser',
  );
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
  assert.match(
    run.options.prompt,
    /Run this command: `uv run --no-cache hanabi-live --config configs\/hanabi_live\/docker_willflame\.yaml --no-browser`/,
  );
  assert.match(run.options.prompt, /DINDTEST_COMPLETE/);
  assert.deepEqual(run.options.hooks, {
    host: {
      onWorktreeReady: [
        {
          command: DINDTEST_PREPARE_SUBMODULES_COMMAND,
          timeoutMs: DINDTEST_SUBMODULE_TIMEOUT_MS,
        },
      ],
    },
    sandbox: {
      onSandboxReady: [{command: PREPARE_CODEX_HOME_COMMAND}],
    },
  });
  assert.equal(
    events.some((event) => event.type === 'createSandbox'),
    false,
  );
});

test('dindtest Compose topology declares the loopback DinD sidecar and Docker-client agent', () => {
  const topology = readFileSync(DINDTEST_COMPOSE_FILE, 'utf8');

  assert.match(
    topology,
    /agent:\n(?:.*\n)*?\s+image: sandcastle:llm-hanabi-docker/,
  );
  assert.match(
    topology,
    new RegExp(`container_name: ${DINDTEST_AGENT_CONTAINER_NAME}`),
  );
  assert.match(topology, /DOCKER_HOST: tcp:\/\/127\.0\.0\.1:2375/);
  assert.match(topology, /network_mode: service:dind/);

  assert.match(
    topology,
    new RegExp(
      `dind:\\n(?:.*\\n)*?\\s+container_name: ${DIND_SIDECAR_CONTAINER_NAME}`,
    ),
  );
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
  assert.match(
    topology,
    new RegExp(`${DIND_CACHE_VOLUME_NAME}:/var/lib/docker`),
  );
  assert.match(topology, new RegExp(`name: ${DIND_CACHE_VOLUME_NAME}`));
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

test('dindtest builds the Hanabi live no-browser command for a repo config', () => {
  const configPath = resolveConfigPath(
    'configs/hanabi_live/docker_willflame.yaml',
    '/repo',
  );

  assert.equal(configPath, 'configs/hanabi_live/docker_willflame.yaml');
  assert.equal(
    buildHanabiLiveCommand(configPath),
    'uv run --no-cache hanabi-live --config configs/hanabi_live/docker_willflame.yaml --no-browser',
  );
});
