import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {
  copyFileSync,
  mkdirSync,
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
  buildDindtestProvider,
  DINDTEST_AGENT_CONTAINER_NAME,
  DINDTEST_CODEX_SHARED_HOST_PATH_ENV,
  DINDTEST_COPY_TO_WORKTREE_PATHS,
  DINDTEST_COMPOSE_FILE,
  DINDTEST_COMPOSE_PROJECT_NAME,
  DINDTEST_AGENT_SERVICE_NAME,
  DINDTEST_AGENTS_HOST_PATH_ENV,
  DINDTEST_PREPARE_SUBMODULES_COMMAND,
  DINDTEST_SUBMODULE_TIMEOUT_MS,
  main,
  parseOptions,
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
  assert.throws(
    () => parseOptions(['node', 'dindtest', '--exec']),
    /required option '--config <path-to-yaml>' not specified/,
  );
});

test('dindtest live exec initializes pinned submodules before sandbox startup', async () => {
  let createdSandboxOptions: any;
  let executedCommand = '';
  let closed = false;
  const worktreePath = '/repo/.sandcastle/worktrees/sandcastle-dindtest-exec';

  const fakeProvider = {
    tag: 'bind-mount',
    name: 'docker-compose',
    env: {},
    sandboxHomedir: '/home/agent',
    create: async () => {
      throw new Error('create should be owned by createSandbox');
    },
  };

  await main(
    [
      'node',
      'dindtest',
      '--docker',
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {
      buildProvider: (options) => {
        assert.equal(options.withDocker, true);
        assert.equal(options.githubToken, 'gh-token');
        return fakeProvider as never;
      },
      createSandbox: async (options) => {
        createdSandboxOptions = options;
        return {
          worktreePath,
          exec: async (command: string) => {
            executedCommand = command;
            return {stdout: 'live ok\n', stderr: '', exitCode: 0};
          },
          close: async () => {
            closed = true;
          },
        } as never;
      },
      env: {GH_TOKEN: 'gh-token'},
      registerWorktreeExitCleanup: () => () => undefined,
      removeWorktree: async () => undefined,
      stageConfigFile: async () => undefined,
      stdout: {write: () => true},
      stderr: {write: () => true},
    },
  );

  assert.equal(createdSandboxOptions.sandbox, fakeProvider);
  assert.deepEqual(
    createdSandboxOptions.copyToWorktree,
    DINDTEST_COPY_TO_WORKTREE_PATHS,
  );
  assert.equal(closed, true);
  assert.match(executedCommand, /hanabi-live --config/);
  assert.match(
    executedCommand,
    /--config configs\/hanabi_live\/docker_willflame\.yaml/,
  );

  const hooks = createdSandboxOptions.hooks?.host?.onWorktreeReady;
  assert.equal(hooks?.length, 1);
  assert.equal(hooks[0].timeoutMs, DINDTEST_SUBMODULE_TIMEOUT_MS);
  assert.equal(hooks[0].command, DINDTEST_PREPARE_SUBMODULES_COMMAND);
  assert.match(
    hooks[0].command,
    /GIT_TERMINAL_PROMPT=0 git submodule sync --recursive -- third_party\/hanabi-live third_party\/willflame-bot/,
  );
  assert.match(
    hooks[0].command,
    /GIT_TERMINAL_PROMPT=0 git submodule update --init --recursive -- third_party\/hanabi-live third_party\/willflame-bot/,
  );
  assert.match(
    hooks[0].command,
    /test -f third_party\/hanabi-live\/install\/database_schema\.sql/,
  );
  assert.match(
    hooks[0].command,
    /test -f third_party\/willflame-bot\/package\.json/,
  );
  assert.doesNotMatch(executedCommand, /--replay-dir/);
});

test('dindtest agent prompt prepares Codex home before Codex starts', async () => {
  let runOptions: any;
  const fakeProvider = {
    tag: 'bind-mount',
    name: 'docker-compose',
    env: {},
    sandboxHomedir: '/home/agent',
    create: async () => {
      throw new Error('create should be owned by Sandcastle run');
    },
  };

  await main(
    [
      'node',
      'dindtest',
      '--docker',
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
    ],
    {
      buildProvider: () => fakeProvider as never,
      run: async (options) => {
        runOptions = options;
      },
      env: {GH_TOKEN: 'gh-token'},
    },
  );

  const hooks = runOptions?.hooks?.sandbox?.onSandboxReady;
  assert.ok(
    hooks?.length,
    'expected dindtest agent mode to prepare /home/agent/.codex before Codex starts',
  );
  assert.match(hooks[0].command, /\/home\/agent\/\.codex-host/);
  assert.match(hooks[0].command, /auth\.json/);
  assert.match(hooks[0].command, /config\.toml/);
  assert.match(
    hooks[0].command,
    /test -s \/home\/agent\/\.codex\/auth\.json/,
  );
});

test('dindtest live exec stages the host config into the sandbox worktree', async (t) => {
  const hostRoot = mkdtempSync(path.join(tmpdir(), 'dindtest-host-'));
  const worktreePath = mkdtempSync(path.join(tmpdir(), 'dindtest-worktree-'));
  t.after(() => {
    rmSync(hostRoot, {recursive: true, force: true});
    rmSync(worktreePath, {recursive: true, force: true});
  });

  const configPath = 'configs/hanabi_live/docker_willflame.yaml';
  const hostConfigPath = path.join(hostRoot, configPath);
  const worktreeConfigPath = path.join(worktreePath, configPath);
  const hostConfig = [
    'mode: single_game',
    'players:',
    '  - human:',
    '      location: remote',
    '      name: Ravi',
    '  - willflame:',
    '      name: Willflame1',
    '  - willflame:',
    '      name: Willflame2',
    '',
  ].join('\n');
  const staleWorktreeConfig = [
    'mode: single_game',
    'players:',
    '  - human:',
    '      location: local',
    '      name: Ravi',
    '  - willflame:',
    '      name: Willflame',
    '',
  ].join('\n');

  mkdirSync(path.dirname(hostConfigPath), {recursive: true});
  mkdirSync(path.dirname(worktreeConfigPath), {recursive: true});
  writeFileSync(hostConfigPath, hostConfig, 'utf8');
  writeFileSync(worktreeConfigPath, staleWorktreeConfig, 'utf8');

  let observedWorktreeConfig = '';
  let executedCommand = '';
  let closed = false;
  const fakeProvider = {
    tag: 'bind-mount',
    name: 'docker-compose',
    env: {},
    sandboxHomedir: '/home/agent',
    create: async () => {
      throw new Error('create should be owned by createSandbox');
    },
  };

  await main(
    [
      'node',
      'dindtest',
      '--docker',
      '--config',
      configPath,
      '--exec',
    ],
    {
      cwd: hostRoot,
      buildProvider: () => fakeProvider as never,
      createSandbox: async () =>
        ({
          worktreePath,
          exec: async (command: string) => {
            executedCommand = command;
            observedWorktreeConfig = readFileSync(worktreeConfigPath, 'utf8');
            return {stdout: '', stderr: '', exitCode: 0};
          },
          close: async () => {
            closed = true;
          },
        }) as never,
      registerWorktreeExitCleanup: () => () => undefined,
      removeWorktree: async () => undefined,
      stdout: {write: () => true},
      stderr: {write: () => true},
    },
  );

  assert.equal(closed, true);
  assert.match(
    executedCommand,
    /--config configs\/hanabi_live\/docker_willflame\.yaml/,
  );
  assert.equal(observedWorktreeConfig, hostConfig);
});

test('dindtest live exec stages the host Hanabi Compose file into the sandbox worktree', async (t) => {
  const hostRoot = mkdtempSync(path.join(tmpdir(), 'dindtest-host-'));
  const worktreePath = mkdtempSync(path.join(tmpdir(), 'dindtest-worktree-'));
  t.after(() => {
    rmSync(hostRoot, {recursive: true, force: true});
    rmSync(worktreePath, {recursive: true, force: true});
  });

  const configPath = 'configs/hanabi_live/docker_willflame.yaml';
  const composePath = 'docker-compose.hanabi-live.yml';
  const hostConfigPath = path.join(hostRoot, configPath);
  const hostComposePath = path.join(hostRoot, composePath);
  const worktreeComposePath = path.join(worktreePath, composePath);
  const hostCompose = [
    'services:',
    '  cloudflared:',
    '    command:',
    '      - tunnel',
    '      - --no-autoupdate',
    '      - --url',
    '      - http://hanabi-live-server:80',
    '',
  ].join('\n');
  const staleWorktreeCompose = [
    'services:',
    '  cloudflared:',
    '    command:',
    '      - tunnel',
    '      - --no-autoupdate',
    '      - --url',
    '      - http://host.docker.internal:${HANABI_LIVE_PORT:-1212}',
    '',
  ].join('\n');

  mkdirSync(path.dirname(hostConfigPath), {recursive: true});
  writeFileSync(hostConfigPath, 'mode: single_game\nplayers: []\n', 'utf8');
  writeFileSync(hostComposePath, hostCompose, 'utf8');
  writeFileSync(worktreeComposePath, staleWorktreeCompose, 'utf8');

  let observedWorktreeCompose = '';
  const fakeProvider = {
    tag: 'bind-mount',
    name: 'docker-compose',
    env: {},
    sandboxHomedir: '/home/agent',
    create: async () => {
      throw new Error('create should be owned by createSandbox');
    },
  };

  await main(
    [
      'node',
      'dindtest',
      '--docker',
      '--config',
      configPath,
      '--exec',
    ],
    {
      cwd: hostRoot,
      buildProvider: () => fakeProvider as never,
      createSandbox: async (options) => {
        for (const relativePath of options.copyToWorktree ?? []) {
          const sourcePath = path.join(hostRoot, relativePath);
          const targetPath = path.join(worktreePath, relativePath);
          mkdirSync(path.dirname(targetPath), {recursive: true});
          copyFileSync(sourcePath, targetPath);
        }
        return {
          worktreePath,
          exec: async () => {
            observedWorktreeCompose = readFileSync(worktreeComposePath, 'utf8');
            return {stdout: '', stderr: '', exitCode: 0};
          },
          close: async () => undefined,
        } as never;
      },
      registerWorktreeExitCleanup: () => () => undefined,
      removeWorktree: async () => undefined,
      stdout: {write: () => true},
      stderr: {write: () => true},
    },
  );

  assert.equal(observedWorktreeCompose, hostCompose);
});

test('dindtest live exec force-removes a dirty preserved worktree on close', async () => {
  let executedCommand = '';
  let exitCleanupWorktree = '';
  let exitCleanupBranch = '';
  let exitCleanupUnregistered = false;
  const removedWorktrees: Array<{worktreePath: string; branch: string}> = [];
  const worktreePath =
    '/repo/.sandcastle/worktrees/sandcastle-dindtest-exec-123';
  const fakeProvider = {
    tag: 'bind-mount',
    name: 'docker-compose',
    env: {},
    sandboxHomedir: '/home/agent',
    create: async () => {
      throw new Error('create should be owned by createSandbox');
    },
  };

  await main(
    [
      'node',
      'dindtest',
      '--docker',
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {
      buildProvider: () => fakeProvider as never,
      createSandbox: async () =>
        ({
          worktreePath,
          exec: async (command: string) => {
            executedCommand = command;
            return {stdout: '', stderr: '', exitCode: 0};
          },
          close: async () => ({preservedWorktreePath: worktreePath}),
        }) as never,
      registerWorktreeExitCleanup: (path, branch) => {
        exitCleanupWorktree = path;
        exitCleanupBranch = branch;
        return () => {
          exitCleanupUnregistered = true;
        };
      },
      removeWorktree: async (path, branch) => {
        removedWorktrees.push({worktreePath: path, branch});
      },
      stageConfigFile: async () => undefined,
      stdout: {write: () => true},
      stderr: {write: () => true},
    },
  );

  assert.doesNotMatch(executedCommand, /--replay-dir/);
  assert.match(executedCommand, /hanabi-live --config/);
  assert.match(executedCommand, / --no-browser$/);
  assert.equal(exitCleanupWorktree, worktreePath);
  assert.match(exitCleanupBranch, /^sandcastle\/dindtest-exec-\d+$/);
  assert.equal(exitCleanupUnregistered, true);
  assert.deepEqual(removedWorktrees, [
    {worktreePath, branch: exitCleanupBranch},
  ]);
});

test('dindtest live exec streams sandbox stdout lines before command exits', async () => {
  let stdout = '';
  let releaseExec: (() => void) | undefined;
  let closed = false;
  const worktreePath = '/repo/.sandcastle/worktrees/sandcastle-dindtest-exec';
  const fakeProvider = {
    tag: 'bind-mount',
    name: 'docker-compose',
    env: {},
    sandboxHomedir: '/home/agent',
    create: async () => {
      throw new Error('create should be owned by createSandbox');
    },
  };

  const mainPromise = main(
    [
      'node',
      'dindtest',
      '--docker',
      '--config',
      'configs/hanabi_live/docker_willflame.yaml',
      '--exec',
    ],
    {
      buildProvider: () => fakeProvider as never,
      createSandbox: async () =>
        ({
          worktreePath,
          exec: async (_command: string, options?: {onLine?: (line: string) => void}) => {
            assert.equal(typeof options?.onLine, 'function');
            options.onLine('live setup started');
            await new Promise<void>((resolve) => {
              releaseExec = resolve;
            });
            return {stdout: '', stderr: '', exitCode: 0};
          },
          close: async () => {
            closed = true;
          },
        }) as never,
      registerWorktreeExitCleanup: () => () => undefined,
      removeWorktree: async () => undefined,
      stageConfigFile: async () => undefined,
      stdout: {
        write: (chunk: string | Uint8Array) => {
          stdout += chunk.toString();
          return true;
        },
      },
      stderr: {write: () => true},
    },
  );

  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(stdout, 'live setup started\n');
  assert.equal(closed, false);
  assert.ok(releaseExec);

  releaseExec();
  await mainPromise;
  assert.equal(closed, true);
});
