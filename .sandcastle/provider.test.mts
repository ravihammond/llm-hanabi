import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {test} from 'node:test';

import {
  DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV,
  DOCKER_COMPOSE_HOST_WORKTREE_ENV,
  DOCKER_COMPOSE_MOUNTS_ENV,
  dockerCompose,
  type DockerComposeDriver,
} from './provider.mts';

function createDriver(
  driverOptions?: {readonly existingContainers?: readonly string[]},
) {
  const execCalls: {
    command: string;
    args: readonly string[];
    env?: NodeJS.ProcessEnv;
  }[] = [];
  const spawnCalls: {
    command: string;
    args: readonly string[];
  }[] = [];

  const driver: DockerComposeDriver = {
    exec: async (command, args, options) => {
      execCalls.push({command, args, env: options?.env});
      if (
        args[0] === 'ps' &&
        args.includes('-a') &&
        args.includes('--format')
      ) {
        return {
          stdout: `${(driverOptions?.existingContainers ?? []).join('\n')}\n`,
          stderr: '',
        };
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
    spawn: (command, args) => {
      spawnCalls.push({command, args});
      const proc = new EventEmitter() as EventEmitter & {
        stdin: PassThrough;
        stdout: PassThrough;
        stderr: PassThrough;
      };
      proc.stdin = new PassThrough();
      proc.stdout = new PassThrough();
      proc.stderr = new PassThrough();

      queueMicrotask(() => {
        proc.stdout.end('ok\n');
        proc.stderr.end('');
        proc.emit('close', 0);
      });

      return proc as never;
    },
  };

  return {driver, execCalls, spawnCalls};
}

test('dockerCompose returns a bind-mount provider with configured env', () => {
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    env: {MODE: 'test'},
  }) as any;

  assert.equal(provider.tag, 'bind-mount');
  assert.equal(provider.name, 'docker-compose');
  assert.deepEqual(provider.env, {MODE: 'test'});
  assert.equal(provider.sandboxHomedir, '/home/agent');
});

test('dockerCompose starts a Compose project and injects runtime worktree env', async () => {
  const {driver, execCalls} = createDriver({
    existingContainers: ['stale-agent'],
  });
  const provider = dockerCompose({
    composeFile: ['./compose.yml', './compose.override.yml'],
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    env: {PROVIDER_ENV: '1'},
    mounts: [{hostPath: './cache', sandboxPath: 'cache', readonly: true}],
    replaceContainers: ['stale-agent'],
    readiness: {command: 'test -d /home/agent/workspace'},
    driver,
  }) as any;

  const handle = await provider.create({
    worktreePath: '/tmp/host-worktree',
    hostRepoPath: '/repo',
    mounts: [
      {
        hostPath: '/tmp/host-worktree',
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {CREATE_ENV: '2'},
  });

  assert.equal(handle.worktreePath, '/home/agent/workspace');
  assert.deepEqual(
    execCalls.map((call) => [call.command, ...call.args]),
    [
      ['docker', 'ps', '-a', '--format', '{{.Names}}'],
      ['docker', 'rm', '-f', 'stale-agent'],
      [
        'docker',
        'compose',
        '--project-name',
        'sandcastle-test',
        '--file',
        './compose.yml',
        '--file',
        './compose.override.yml',
        'up',
        '-d',
      ],
      [
        'docker',
        'compose',
        '--project-name',
        'sandcastle-test',
        '--file',
        './compose.yml',
        '--file',
        './compose.override.yml',
        'ps',
        '--quiet',
        'agent',
      ],
      [
        'docker',
        'exec',
        'agent-container',
        'sh',
        '-c',
        'test -d /home/agent/workspace',
      ],
    ],
  );

  const composeEnv = execCalls[1].env;
  assert.equal(composeEnv?.PROVIDER_ENV, '1');
  assert.equal(composeEnv?.CREATE_ENV, '2');
  assert.equal(
    composeEnv?.[DOCKER_COMPOSE_HOST_WORKTREE_ENV],
    '/tmp/host-worktree',
  );
  assert.equal(
    composeEnv?.[DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV],
    '/home/agent/workspace',
  );
  const mounts = JSON.parse(composeEnv?.[DOCKER_COMPOSE_MOUNTS_ENV] ?? '[]');
  assert.equal(mounts[0].sandboxPath, '/home/agent/workspace');
  assert.deepEqual(mounts[1], {
    hostPath: '/tmp/host-worktree/cache',
    sandboxPath: '/home/agent/workspace/cache',
    readonly: true,
  });
});

test('dockerCompose skips missing replacement containers before startup', async () => {
  const {driver, execCalls} = createDriver({existingContainers: []});
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    replaceContainers: ['missing-agent'],
    driver,
  }) as any;

  await provider.create({
    worktreePath: '/tmp/host-worktree',
    hostRepoPath: '/repo',
    mounts: [
      {
        hostPath: '/tmp/host-worktree',
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  assert.deepEqual(
    execCalls.map((call) => [call.command, ...call.args]),
    [
      ['docker', 'ps', '-a', '--format', '{{.Names}}'],
      [
        'docker',
        'compose',
        '--project-name',
        'sandcastle-test',
        '--file',
        './compose.yml',
        'up',
        '-d',
      ],
      [
        'docker',
        'compose',
        '--project-name',
        'sandcastle-test',
        '--file',
        './compose.yml',
        'ps',
        '--quiet',
        'agent',
      ],
    ],
  );
});

test('dockerCompose executes commands inside the resolved agent container', async () => {
  const {driver, spawnCalls} = createDriver();
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;
  const handle = await provider.create({
    worktreePath: '/tmp/host-worktree',
    hostRepoPath: '/repo',
    mounts: [
      {
        hostPath: '/tmp/host-worktree',
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  const result = await handle.exec('echo ok', {cwd: '/home/agent/workspace'});

  assert.deepEqual(result, {stdout: 'ok\n', stderr: '', exitCode: 0});
  assert.deepEqual(spawnCalls.map((call) => [call.command, ...call.args]), [
    [
      'docker',
      'exec',
      '--workdir',
      '/home/agent/workspace',
      'agent-container',
      'sh',
      '-c',
      'echo ok',
    ],
  ]);
});

test('dockerCompose closes the Compose project without removing volumes', async () => {
  const {driver, execCalls} = createDriver();
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;
  const handle = await provider.create({
    worktreePath: '/tmp/host-worktree',
    hostRepoPath: '/repo',
    mounts: [
      {
        hostPath: '/tmp/host-worktree',
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  });

  await handle.close();

  const closeCall = execCalls.at(-1);
  assert.deepEqual(closeCall && [closeCall.command, ...closeCall.args], [
    'docker',
    'compose',
    '--project-name',
    'sandcastle-test',
    '--file',
    './compose.yml',
    'down',
    '--remove-orphans',
  ]);
  assert.equal(closeCall?.args.includes('--volumes'), false);
  assert.equal(closeCall?.args.includes('-v'), false);
});
