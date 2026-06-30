import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {readFileSync} from 'node:fs';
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
  SANDCASTLE_UV_CACHE_DIR,
  SANDCASTLE_UV_PROJECT_ENVIRONMENT,
  type DockerComposeDriver,
} from './provider.mts';
import {
  buildDindtestProvider,
  DINDTEST_AGENT_CONTAINER_NAME,
  DINDTEST_CODEX_SHARED_HOST_PATH_ENV,
  DINDTEST_COMPOSE_FILE,
  DINDTEST_COMPOSE_PROJECT_NAME,
  DINDTEST_AGENT_SERVICE_NAME,
  DINDTEST_AGENTS_HOST_PATH_ENV,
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
  assert.equal(
    provider.env.UV_PROJECT_ENVIRONMENT,
    SANDCASTLE_UV_PROJECT_ENVIRONMENT,
  );
  assert.equal(provider.env.UV_CACHE_DIR, SANDCASTLE_UV_CACHE_DIR);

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

test('dindtest still requires a config outside smoke mode', () => {
  assert.throws(
    () => parseOptions(['node', 'dindtest', '--exec']),
    /--config is required unless --smoke is set/,
  );
});

test('dindtest smoke mode requires the Docker-capable sandbox', () => {
  assert.throws(
    () => parseOptions(['node', 'dindtest', '--smoke', '--exec']),
    /--smoke requires --docker/,
  );
  assert.deepEqual(parseOptions(['node', 'dindtest', '--docker', '--smoke']), {
    docker: true,
    smoke: true,
    exec: false,
  });
});

test('dindtest --docker --smoke --exec runs the Docker-capable smoke script without a Hanabi config', async () => {
  let createdSandboxProvider: unknown;
  let executedCommand = '';
  let closed = false;
  let stdout = '';

  const fakeProvider = {
    tag: 'bind-mount',
    name: 'docker-compose',
    env: {},
    sandboxHomedir: '/home/agent',
    create: async () => {
      throw new Error('create should be owned by createSandbox');
    },
  };

  await main(['node', 'dindtest', '--docker', '--smoke', '--exec'], {
    buildProvider: (options) => {
      assert.equal(options.withDocker, true);
      assert.equal(options.githubToken, 'gh-token');
      return fakeProvider as never;
    },
    createSandbox: async (options) => {
      createdSandboxProvider = options.sandbox;
      return {
        exec: async (command: string) => {
          executedCommand = command;
          return {stdout: 'smoke ok\n', stderr: '', exitCode: 0};
        },
        close: async () => {
          closed = true;
        },
      } as never;
    },
    env: {GH_TOKEN: 'gh-token'},
    stdout: {
      write: (chunk: string | Uint8Array) => {
        stdout += chunk.toString();
        return true;
      },
    },
  });

  assert.equal(createdSandboxProvider, fakeProvider);
  assert.equal(closed, true);
  assert.equal(stdout, 'smoke ok\n');
  assert.doesNotMatch(executedCommand, /hanabi-live play/);
  assert.match(executedCommand, /test "\$\(pwd\)" = "\/home\/agent\/workspace"/);
  assert.match(executedCommand, /test "\$\{DOCKER_HOST:-\}" = "tcp:\/\/127\.0\.0\.1:2375"/);
  assert.match(executedCommand, /docker version/);
  assert.match(executedCommand, /source=\/home\/agent\/workspace/);
  assert.match(executedCommand, /docker compose -f "\$compose_file" up -d/);
  assert.match(executedCommand, /docker compose -f "\$compose_file" logs/);
  assert.match(executedCommand, /wait_for 10 compose_logs_include_ready/);
  assert.match(executedCommand, /wait_for 10 curl_localhost_smoke/);
  assert.match(
    executedCommand,
    /grep -F 'sandcastle nested compose log ready'/,
  );
  assert.match(executedCommand, /curl -fsS http:\/\/localhost:18080/);
  assert.match(executedCommand, /test -z "\$\(git status --short\)"/);
});
