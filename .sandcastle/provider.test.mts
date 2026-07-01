import assert from 'node:assert/strict';
import {once} from 'node:events';
import {PassThrough} from 'node:stream';
import {
  chmodSync,
  createReadStream,
  createWriteStream,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test} from 'node:test';

import {
  DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV,
  DOCKER_COMPOSE_HOST_WORKTREE_ENV,
  dockerCompose,
} from './provider.mts';

interface FakeDockerCall {
  readonly args: readonly string[];
  readonly cwd: string;
  readonly env: Record<string, string>;
}

const FAKE_DOCKER_ENV_KEYS = [
  'PATH',
  'GH_TOKEN',
  'PROVIDER_ENV',
  'CREATE_ENV',
  DOCKER_COMPOSE_HOST_WORKTREE_ENV,
  DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV,
];

function createFakeDocker(
  t: Parameters<typeof test>[1],
  env: Record<string, string> = {},
) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'provider-fake-docker-'));
  const dockerPath = path.join(testRoot, 'docker');
  const logPath = path.join(testRoot, 'docker.jsonl');
  const originalEnv = new Map<string, string | undefined>();
  const envKeys = ['PATH', 'FAKE_DOCKER_LOG', ...Object.keys(env)];

  for (const key of envKeys) {
    originalEnv.set(key, process.env[key]);
  }

  writeFileSync(
    dockerPath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');

const args = process.argv.slice(2);
const envKeys = ${JSON.stringify(FAKE_DOCKER_ENV_KEYS)};
const recordedEnv = {};
for (const key of envKeys) {
  if (process.env[key] !== undefined) {
    recordedEnv[key] = process.env[key];
  }
}
appendFileSync(
  process.env.FAKE_DOCKER_LOG,
  JSON.stringify({args, cwd: process.cwd(), env: recordedEnv}) + '\\n',
);

if (
  args[0] === 'compose' &&
  args.includes('up') &&
  process.env.FAKE_DOCKER_FAIL_UP === '1'
) {
  console.error('compose startup failed');
  process.exit(1);
}

if (
  args[0] === 'compose' &&
  args.includes('ps') &&
  args.includes('--quiet')
) {
  if (process.env.FAKE_DOCKER_FAIL_PS === '1') {
    console.error('no such service: agent');
    process.exit(1);
  }
  process.stdout.write(
    process.env.FAKE_DOCKER_SERVICE_STDOUT ?? 'agent-container\\n',
  );
  process.exit(0);
}

if (args[0] === 'exec') {
  process.stdout.write(process.env.FAKE_DOCKER_EXEC_STDOUT ?? 'ok\\n');
  process.stderr.write(process.env.FAKE_DOCKER_EXEC_STDERR ?? '');
  process.exit(Number(process.env.FAKE_DOCKER_EXEC_EXIT_CODE ?? '0'));
}

process.exit(0);
`,
    'utf8',
  );
  chmodSync(dockerPath, 0o755);

  process.env.PATH = `${testRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.FAKE_DOCKER_LOG = logPath;
  for (const [key, value] of Object.entries(env)) {
    process.env[key] = value;
  }

  t.after(() => {
    for (const [key, value] of originalEnv) {
      if (value === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = value;
      }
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

function commandCalls(calls: readonly FakeDockerCall[]) {
  return calls.map((call) => ['docker', ...call.args]);
}

test('dockerCompose defaults to Compose discovery from .sandcastle', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const provider = dockerCompose() as any;

  const handle = await provider.create(createSandboxOptions());

  try {
    const startupCalls = fakeDocker.readCalls().slice(0, 3);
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
  } finally {
    await handle.close();
  }
});

test('dockerCompose returns a bind-mount provider with configured env', () => {
  const provider = dockerCompose({
    composeFile: './compose.yml',
    env: {MODE: 'test'},
  }) as any;

  assert.equal(provider.tag, 'bind-mount');
  assert.equal(provider.name, 'docker-compose');
  assert.deepEqual(provider.env, {MODE: 'test'});
  assert.equal(provider.sandboxHomedir, '/home/agent');
});

test('dockerCompose starts Compose with Compose-owned project name and default agent service', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const provider = dockerCompose({
    composeFile: ['./compose.yml', './compose.override.yml'],
    env: {PROVIDER_ENV: '1'},
  }) as any;

  const handle = await provider.create({
    ...createSandboxOptions(),
    env: {CREATE_ENV: '2'},
  });

  try {
    assert.equal(handle.worktreePath, '/home/agent/workspace');
    const calls = fakeDocker.readCalls();
    assert.deepEqual(commandCalls(calls), [
      [
        'docker',
        'compose',
        '--file',
        './compose.yml',
        '--file',
        './compose.override.yml',
        'down',
        '--remove-orphans',
      ],
      [
        'docker',
        'compose',
        '--file',
        './compose.yml',
        '--file',
        './compose.override.yml',
        'up',
        '--wait',
        '--remove-orphans',
      ],
      [
        'docker',
        'compose',
        '--file',
        './compose.yml',
        '--file',
        './compose.override.yml',
        'ps',
        '--quiet',
        'agent',
      ],
    ]);

    const startupEnv = calls.find((call) => call.args.includes('up'))?.env;
    assert.equal(startupEnv?.PROVIDER_ENV, '1');
    assert.equal(startupEnv?.CREATE_ENV, '2');
    assert.equal(
      startupEnv?.[DOCKER_COMPOSE_HOST_WORKTREE_ENV],
      '/tmp/host-worktree',
    );
    assert.equal(
      startupEnv?.[DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV],
      '/home/agent/workspace',
    );
  } finally {
    await handle.close();
  }
});

test('dockerCompose passes an explicit project name only when configured', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const provider = dockerCompose({
    composeFile: './compose.yml',
    projectName: 'sandcastle-test',
  }) as any;

  const handle = await provider.create(createSandboxOptions());
  try {
    assert.deepEqual(commandCalls(fakeDocker.readCalls()).slice(0, 3), [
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
      [
        'docker',
        'compose',
        '--project-name',
        'sandcastle-test',
        '--file',
        './compose.yml',
        'up',
        '--wait',
        '--remove-orphans',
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
    ]);
  } finally {
    await handle.close();
  }
});

test('dockerCompose executes commands inside the resolved agent container', async (t) => {
  const fakeDocker = createFakeDocker(t, {FAKE_DOCKER_EXEC_STDOUT: 'ok\n'});
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;
  const handle = await provider.create(createSandboxOptions());

  try {
    const result = await handle.exec('echo ok', {
      cwd: '/home/agent/workspace',
    });

    assert.deepEqual(result, {stdout: 'ok\n', stderr: '', exitCode: 0});
    const execCall = fakeDocker
      .readCalls()
      .find((call) => call.args[0] === 'exec');
    assert.deepEqual(execCall && ['docker', ...execCall.args], [
      'docker',
      'exec',
      '--workdir',
      '/home/agent/workspace',
      'agent-container',
      'sh',
      '-c',
      'echo ok',
    ]);
  } finally {
    await handle.close();
  }
});

test('dockerCompose streamed exec delivers live lines and returns bounded tails', async (t) => {
  const fakeDocker = createFakeDocker(t, {
    FAKE_DOCKER_EXEC_STDOUT: 'alpha\nbravo\ncharlie\n',
    FAKE_DOCKER_EXEC_STDERR: 'stderr-two',
    FAKE_DOCKER_EXEC_EXIT_CODE: '7',
  });
  const streamedLines: string[] = [];
  const provider = dockerCompose({
    composeFile: './compose.yml',
    maxOutputTailChars: 13,
  }) as any;
  const handle = await provider.create(createSandboxOptions());

  try {
    const result = await handle.exec('tail -f log', {
      onLine: (line: string) => {
        streamedLines.push(line);
      },
    });

    assert.deepEqual(streamedLines, ['alpha', 'bravo', 'charlie']);
    assert.deepEqual(result, {
      stdout: 'bravo\ncharlie',
      stderr: 'stderr-two',
      exitCode: 7,
    });
    const execCall = fakeDocker
      .readCalls()
      .find((call) => call.args[0] === 'exec');
    assert.deepEqual(execCall && ['docker', ...execCall.args], [
      'docker',
      'exec',
      'agent-container',
      'sh',
      '-c',
      'tail -f log',
    ]);
  } finally {
    await handle.close();
  }
});

test('dockerCompose non-streaming exec collects stdout stderr and exit code', async (t) => {
  const fakeDocker = createFakeDocker(t, {
    FAKE_DOCKER_EXEC_STDOUT: 'stdout-one\nstdout-two\n',
    FAKE_DOCKER_EXEC_STDERR: 'stderr-one\nstderr-two\n',
    FAKE_DOCKER_EXEC_EXIT_CODE: '19',
  });
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;
  const handle = await provider.create(createSandboxOptions());

  try {
    const result = await handle.exec('run command');

    assert.deepEqual(result, {
      stdout: 'stdout-one\nstdout-two\n',
      stderr: 'stderr-one\nstderr-two\n',
      exitCode: 19,
    });
    assert.ok(fakeDocker.readCalls().some((call) => call.args[0] === 'exec'));
  } finally {
    await handle.close();
  }
});

test('dockerCompose interactive exec targets the resolved agent container', async (t) => {
  const fakeDocker = createFakeDocker(t, {FAKE_DOCKER_EXEC_EXIT_CODE: '5'});
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;
  const handle = await provider.create(createSandboxOptions());
  const stdin = createReadStream('/dev/null');
  const stdout = createWriteStream('/dev/null');
  const stderr = createWriteStream('/dev/null');
  await Promise.all([
    once(stdin, 'open'),
    once(stdout, 'open'),
    once(stderr, 'open'),
  ]);

  try {
    const result = await handle.interactiveExec(['codex', 'exec'], {
      stdin,
      stdout,
      stderr,
      cwd: '/home/agent/workspace',
    });

    assert.deepEqual(result, {exitCode: 5});
    const execCall = fakeDocker
      .readCalls()
      .find((call) => call.args[0] === 'exec');
    assert.deepEqual(execCall && ['docker', ...execCall.args], [
      'docker',
      'exec',
      '-i',
      '--workdir',
      '/home/agent/workspace',
      'agent-container',
      'codex',
      'exec',
    ]);
  } finally {
    stdin.destroy();
    stdout.destroy();
    stderr.destroy();
    await handle.close();
  }
});

test('dockerCompose copy operations target the resolved agent container', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;
  const handle = await provider.create(createSandboxOptions());

  try {
    await handle.copyFileIn('/host/input.txt', '/sandbox/input.txt');
    await handle.copyFileOut('/sandbox/output.txt', '/host/output.txt');

    const copyCalls = fakeDocker
      .readCalls()
      .filter((call) => call.args[0] === 'cp');
    assert.deepEqual(commandCalls(copyCalls), [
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
    ]);
  } finally {
    await handle.close();
  }
});

test('dockerCompose shutdown cleanup uses one shared process listener per signal', async (t) => {
  createFakeDocker(t);
  const before = {
    exit: process.listenerCount('exit'),
    sigint: process.listenerCount('SIGINT'),
    sigterm: process.listenerCount('SIGTERM'),
  };
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;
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

test('dockerCompose closes the Compose project without removing volumes', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;
  const handle = await provider.create(createSandboxOptions());

  await handle.close();

  const closeCall = fakeDocker.readCalls().at(-1);
  assert.deepEqual(closeCall && ['docker', ...closeCall.args], [
    'docker',
    'compose',
    '--file',
    './compose.yml',
    'down',
    '--remove-orphans',
  ]);
  assert.equal(closeCall?.args.includes('--volumes'), false);
  assert.equal(closeCall?.args.includes('-v'), false);
});

test('dockerCompose cleans up the Compose project when startup fails', async (t) => {
  const fakeDocker = createFakeDocker(t, {FAKE_DOCKER_FAIL_UP: '1'});
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;

  await assert.rejects(
    () => provider.create(createSandboxOptions()),
    /compose startup failed/,
  );

  assert.deepEqual(commandCalls(fakeDocker.readCalls()), [
    [
      'docker',
      'compose',
      '--file',
      './compose.yml',
      'down',
      '--remove-orphans',
    ],
    [
      'docker',
      'compose',
      '--file',
      './compose.yml',
      'up',
      '--wait',
      '--remove-orphans',
    ],
    [
      'docker',
      'compose',
      '--file',
      './compose.yml',
      'down',
      '--remove-orphans',
    ],
  ]);
});

test('dockerCompose reports a clear error when the worktree mount is missing', async (t) => {
  const fakeDocker = createFakeDocker(t);
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;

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

  assert.throws(() => fakeDocker.readCalls(), /ENOENT/);
});

test('dockerCompose cleans up after unresolved agent service failure', async (t) => {
  const fakeDocker = createFakeDocker(t, {FAKE_DOCKER_SERVICE_STDOUT: '\n'});
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;

  await assert.rejects(
    () => provider.create(createSandboxOptions()),
    /Could not resolve Docker Compose service container for 'agent'/,
  );

  const lastCall = fakeDocker.readCalls().at(-1);
  assert.deepEqual(lastCall && ['docker', ...lastCall.args], [
    'docker',
    'compose',
    '--file',
    './compose.yml',
    'down',
    '--remove-orphans',
  ]);
});

test('dockerCompose wraps Compose service resolution command failures', async (t) => {
  const fakeDocker = createFakeDocker(t, {FAKE_DOCKER_FAIL_PS: '1'});
  const provider = dockerCompose({composeFile: './compose.yml'}) as any;

  await assert.rejects(
    () => provider.create(createSandboxOptions()),
    /Could not resolve Docker Compose service container for 'agent'\.\nno such service: agent/,
  );

  const lastCall = fakeDocker.readCalls().at(-1);
  assert.deepEqual(lastCall && ['docker', ...lastCall.args], [
    'docker',
    'compose',
    '--file',
    './compose.yml',
    'down',
    '--remove-orphans',
  ]);
});
