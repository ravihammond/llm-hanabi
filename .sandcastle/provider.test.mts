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

type MockSpawnProcess = EventEmitter & {
  stdin: PassThrough;
  stdout: PassThrough;
  stderr: PassThrough;
};

function createDriver(
  driverOptions?: {
    readonly existingContainers?: readonly string[];
    readonly serviceContainerStdout?: string;
    readonly fail?: (
      command: string,
      args: readonly string[],
    ) => Error | undefined;
    readonly spawn?: (
      proc: MockSpawnProcess,
      command: string,
      args: readonly string[],
    ) => void;
    readonly spawnExitCode?: number;
    readonly spawnStdout?: string;
    readonly spawnStderr?: string;
    readonly activeDockerHost?: string;
  },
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
      const failure = driverOptions?.fail?.(command, args);
      if (failure !== undefined) {
        throw failure;
      }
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
        return {
          stdout: driverOptions?.serviceContainerStdout ?? 'agent-container\n',
          stderr: '',
        };
      }
      if (args[0] === 'context' && args[1] === 'inspect') {
        return {
          stdout: `${JSON.stringify(
            driverOptions?.activeDockerHost ??
              'unix:///var/run/docker.sock',
          )}\n`,
          stderr: '',
        };
      }
      if (args[0] === 'image' && args[1] === 'inspect') {
        return {
          stdout: 'sha256:present\n',
          stderr: '',
        };
      }
      return {stdout: '', stderr: ''};
    },
    spawn: (command, args) => {
      spawnCalls.push({command, args});
      const proc = new EventEmitter() as MockSpawnProcess;
      proc.stdin = new PassThrough();
      proc.stdout = new PassThrough();
      proc.stderr = new PassThrough();

      if (driverOptions?.spawn !== undefined) {
        driverOptions.spawn(proc, command, args);
        return proc as never;
      }

      queueMicrotask(() => {
        proc.stdout.end(driverOptions?.spawnStdout ?? 'ok\n');
        proc.stderr.end(driverOptions?.spawnStderr ?? '');
        proc.emit('close', driverOptions?.spawnExitCode ?? 0);
      });

      return proc as never;
    },
    execSync: (command, args, options) => {
      execCalls.push({command, args, env: options?.env});
    },
  };

  return {driver, execCalls, spawnCalls};
}

function createSandboxOptions(worktreePath = '/tmp/host-worktree') {
  return {
    worktreePath,
    hostRepoPath: '/repo',
    mounts: [
      {
        hostPath: worktreePath,
        sandboxPath: '/home/agent/workspace',
      },
    ],
    env: {},
  };
}

function waitForEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    setImmediate(resolve);
  });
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

  await handle.close();
});

test('dockerCompose pulls missing public images without host credential helpers', async (t) => {
  const originalDockerConfig = process.env.DOCKER_CONFIG;
  const originalDockerHost = process.env.DOCKER_HOST;
  const originalDockerContext = process.env.DOCKER_CONTEXT;
  process.env.DOCKER_CONFIG = '/Users/ravi/.docker';
  delete process.env.DOCKER_HOST;
  process.env.DOCKER_CONTEXT = 'colima';
  t.after(() => {
    if (originalDockerConfig === undefined) {
      delete process.env.DOCKER_CONFIG;
    } else {
      process.env.DOCKER_CONFIG = originalDockerConfig;
    }
    if (originalDockerHost === undefined) {
      delete process.env.DOCKER_HOST;
    } else {
      process.env.DOCKER_HOST = originalDockerHost;
    }
    if (originalDockerContext === undefined) {
      delete process.env.DOCKER_CONTEXT;
    } else {
      process.env.DOCKER_CONTEXT = originalDockerContext;
    }
  });

  const missingImageError = new Error('No such image: docker:dind') as Error & {
    stderr: string;
  };
  missingImageError.stderr =
    'Error response from daemon: No such image: docker:dind';
  const {driver, execCalls} = createDriver({
    activeDockerHost: 'unix:///Users/ravi/.colima/default/docker.sock',
    fail: (_command, args) =>
      args[0] === 'image' &&
      args[1] === 'inspect' &&
      args.includes('docker:dind')
        ? missingImageError
        : undefined,
  });
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    publicPullImages: ['docker:dind'],
    driver,
  }) as any;

  const handle = await provider.create(createSandboxOptions());
  try {
    const pullCall = execCalls.find(
      (call) => call.command === 'docker' && call.args[0] === 'pull',
    );
    assert.ok(pullCall);
    assert.equal(pullCall.args[1], 'docker:dind');
    assert.equal(
      pullCall.env?.DOCKER_HOST,
      'unix:///Users/ravi/.colima/default/docker.sock',
    );
    assert.match(
      pullCall.env?.DOCKER_CONFIG ?? '',
      /sandcastle-public-docker-config$/,
    );
    assert.equal(pullCall.env?.DOCKER_CONTEXT, undefined);
    assert.notEqual(pullCall.env?.DOCKER_CONFIG, '/Users/ravi/.docker');
  } finally {
    await handle.close();
  }
});

test('dockerCompose removes only exact replacement container names before startup', async () => {
  const {driver, execCalls} = createDriver({
    existingContainers: ['missing-agent-extra'],
  });
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    replaceContainers: ['missing-agent'],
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

  await handle.close();
});

test('dockerCompose does not inspect containers without replacement targets', async () => {
  const {driver, execCalls} = createDriver({
    existingContainers: ['stale-agent'],
  });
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

  assert.equal(
    execCalls.some(
      (call) =>
        call.args[0] === 'ps' &&
        call.args.includes('-a') &&
        call.args.includes('--format'),
    ),
    false,
  );

  await handle.close();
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

  await handle.close();
});

test('dockerCompose streamed exec delivers live lines and returns bounded tails', async () => {
  let execProc: MockSpawnProcess | undefined;
  const streamedLines: string[] = [];
  const {driver, spawnCalls} = createDriver({
    spawn: (proc) => {
      execProc = proc;
    },
  });
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    maxOutputTailChars: 13,
    driver,
  }) as any;
  const handle = await provider.create(createSandboxOptions());

  const execPromise = handle.exec('tail -f log', {
    onLine: (line: string) => {
      streamedLines.push(line);
    },
  });

  assert.ok(execProc);
  execProc.stdout.write('alpha\n');
  await waitForEventLoop();

  assert.deepEqual(streamedLines, ['alpha']);

  execProc.stdout.write('bravo\n');
  execProc.stdout.write('charlie\n');
  execProc.stderr.write('stderr-one-');
  execProc.stderr.write('stderr-two');
  await waitForEventLoop();
  execProc.stdout.end();
  execProc.stderr.end();
  execProc.emit('close', 7);

  assert.deepEqual(await execPromise, {
    stdout: 'bravo\ncharlie',
    stderr: 'stderr-two',
    exitCode: 7,
  });
  assert.deepEqual(spawnCalls.map((call) => [call.command, ...call.args]), [
    ['docker', 'exec', 'agent-container', 'sh', '-c', 'tail -f log'],
  ]);

  await handle.close();
});

test('dockerCompose non-streaming exec collects stdout stderr and exit code', async () => {
  const {driver} = createDriver({
    spawnStdout: 'stdout-one\nstdout-two\n',
    spawnStderr: 'stderr-one\nstderr-two\n',
    spawnExitCode: 19,
  });
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;
  const handle = await provider.create(createSandboxOptions());

  const result = await handle.exec('run command');

  assert.deepEqual(result, {
    stdout: 'stdout-one\nstdout-two\n',
    stderr: 'stderr-one\nstderr-two\n',
    exitCode: 19,
  });

  await handle.close();
});

test('dockerCompose interactive exec targets the resolved agent container', async () => {
  const {driver, spawnCalls} = createDriver({spawnExitCode: 5});
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;
  const handle = await provider.create(createSandboxOptions());
  const stdin = Object.assign(new PassThrough(), {isTTY: true});
  const stdout = new PassThrough();
  const stderr = new PassThrough();

  const result = await handle.interactiveExec(['codex', 'exec'], {
    stdin,
    stdout,
    stderr,
    cwd: '/home/agent/workspace',
  });

  assert.deepEqual(result, {exitCode: 5});
  assert.deepEqual(spawnCalls.map((call) => [call.command, ...call.args]), [
    [
      'docker',
      'exec',
      '-it',
      '--workdir',
      '/home/agent/workspace',
      'agent-container',
      'codex',
      'exec',
    ],
  ]);

  await handle.close();
});

test('dockerCompose copy operations target the resolved agent container', async () => {
  const {driver, execCalls} = createDriver();
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;
  const handle = await provider.create(createSandboxOptions());

  await handle.copyFileIn('/host/input.txt', '/sandbox/input.txt');
  await handle.copyFileOut('/sandbox/output.txt', '/host/output.txt');

  assert.deepEqual(
    execCalls.slice(-2).map((call) => [call.command, ...call.args]),
    [
      [
        'docker',
        'cp',
        '/host/input.txt',
        'agent-container:/sandbox/input.txt',
      ],
      [
        'docker',
        'cp',
        'agent-container:/sandbox/output.txt',
        '/host/output.txt',
      ],
    ],
  );

  await handle.close();
});

test('dockerCompose shutdown cleanup uses one shared process listener per signal', async () => {
  const before = {
    exit: process.listenerCount('exit'),
    sigint: process.listenerCount('SIGINT'),
    sigterm: process.listenerCount('SIGTERM'),
  };
  const {driver} = createDriver();
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;
  const handleA = await provider.create(createSandboxOptions('/tmp/worktree-a'));
  let handleB: any;
  let closedA = false;
  let closedB = false;

  try {
    assert.equal(process.listenerCount('exit'), before.exit + 1);
    assert.equal(process.listenerCount('SIGINT'), before.sigint + 1);
    assert.equal(process.listenerCount('SIGTERM'), before.sigterm + 1);

    handleB = await provider.create(createSandboxOptions('/tmp/worktree-b'));
    assert.equal(process.listenerCount('exit'), before.exit + 1);
    assert.equal(process.listenerCount('SIGINT'), before.sigint + 1);
    assert.equal(process.listenerCount('SIGTERM'), before.sigterm + 1);

    await handleA.close();
    closedA = true;
    assert.equal(process.listenerCount('exit'), before.exit + 1);
    assert.equal(process.listenerCount('SIGINT'), before.sigint + 1);
    assert.equal(process.listenerCount('SIGTERM'), before.sigterm + 1);

    await handleB.close();
    closedB = true;
    assert.equal(process.listenerCount('exit'), before.exit);
    assert.equal(process.listenerCount('SIGINT'), before.sigint);
    assert.equal(process.listenerCount('SIGTERM'), before.sigterm);
  } finally {
    if (!closedA) {
      await handleA.close();
    }
    if (handleB !== undefined && !closedB) {
      await handleB.close();
    }
  }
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

test('dockerCompose cleans up the Compose project when startup fails', async () => {
  const {driver, execCalls} = createDriver({
    fail: (_command, args) =>
      args[0] === 'compose' && args.includes('up')
        ? new Error('compose startup failed')
        : undefined,
  });
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;

  await assert.rejects(
    () =>
      provider.create({
        worktreePath: '/tmp/host-worktree',
        hostRepoPath: '/repo',
        mounts: [
          {
            hostPath: '/tmp/host-worktree',
            sandboxPath: '/home/agent/workspace',
          },
        ],
        env: {},
      }),
    /compose startup failed/,
  );

  assert.deepEqual(
    execCalls.map((call) => [call.command, ...call.args]),
    [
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
        'down',
        '--remove-orphans',
      ],
    ],
  );
});

test('dockerCompose reports a clear error when the worktree mount is missing', async () => {
  const {driver, execCalls} = createDriver();
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;

  await assert.rejects(
    () =>
      provider.create({
        worktreePath: '/tmp/host-worktree',
        hostRepoPath: '/repo',
        mounts: [],
        env: {},
      }),
    /Could not resolve Sandcastle worktree mount for '\/tmp\/host-worktree'/,
  );

  assert.deepEqual(execCalls, []);
});

test('dockerCompose cleans up after unresolved agent service failure', async () => {
  const {driver, execCalls} = createDriver({serviceContainerStdout: '\n'});
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;

  await assert.rejects(
    () =>
      provider.create({
        worktreePath: '/tmp/host-worktree',
        hostRepoPath: '/repo',
        mounts: [
          {
            hostPath: '/tmp/host-worktree',
            sandboxPath: '/home/agent/workspace',
          },
        ],
        env: {},
      }),
    /Could not resolve Docker Compose service container for 'agent'/,
  );

  const lastCall = execCalls.at(-1);
  assert.deepEqual(lastCall && [lastCall.command, ...lastCall.args], [
    'docker',
    'compose',
    '--project-name',
    'sandcastle-test',
    '--file',
    './compose.yml',
    'down',
    '--remove-orphans',
  ]);
});

test('dockerCompose wraps Compose service resolution command failures', async () => {
  const serviceError = new Error('compose ps failed') as Error & {stderr: string};
  serviceError.stderr = 'no such service: agent';
  const {driver, execCalls} = createDriver({
    fail: (_command, args) =>
      args[0] === 'compose' && args.includes('ps') ? serviceError : undefined,
  });
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    driver,
  }) as any;

  await assert.rejects(
    () =>
      provider.create({
        worktreePath: '/tmp/host-worktree',
        hostRepoPath: '/repo',
        mounts: [
          {
            hostPath: '/tmp/host-worktree',
            sandboxPath: '/home/agent/workspace',
          },
        ],
        env: {},
      }),
    /Could not resolve Docker Compose service container for 'agent'\.\nno such service: agent\ncompose ps failed/,
  );

  const lastCall = execCalls.at(-1);
  assert.deepEqual(lastCall && [lastCall.command, ...lastCall.args], [
    'docker',
    'compose',
    '--project-name',
    'sandcastle-test',
    '--file',
    './compose.yml',
    'down',
    '--remove-orphans',
  ]);
});

test('dockerCompose cleans up after readiness timeout', async () => {
  const {driver, execCalls} = createDriver({
    fail: (_command, args) =>
      args[0] === 'exec' ? new Error('nested Docker unavailable') : undefined,
  });
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
    serviceName: 'agent',
    readiness: {
      command: 'docker version >/dev/null',
      timeoutMs: 0,
      intervalMs: 1,
    },
    driver,
  }) as any;

  await assert.rejects(
    () =>
      provider.create({
        worktreePath: '/tmp/host-worktree',
        hostRepoPath: '/repo',
        mounts: [
          {
            hostPath: '/tmp/host-worktree',
            sandboxPath: '/home/agent/workspace',
          },
        ],
        env: {},
      }),
    /Timed out waiting for Docker Compose service 'agent' readiness command to pass\.\nnested Docker unavailable/,
  );

  assert.deepEqual(
    execCalls.map((call) => [call.command, ...call.args]),
    [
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
      [
        'docker',
        'exec',
        'agent-container',
        'sh',
        '-c',
        'docker version >/dev/null',
      ],
      [
        'docker',
        'compose',
        '--project-name',
        'sandcastle-test',
        '--file',
        './compose.yml',
        'down',
        '--remove-orphans',
      ],
    ],
  );
});
