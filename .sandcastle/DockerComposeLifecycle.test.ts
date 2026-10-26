import assert from 'node:assert/strict';
import {
  chmodSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test, type TestContext} from 'node:test';

import {Effect} from 'effect';

import {
  removeContainer,
  startContainer,
} from './DockerComposeLifecycle.ts';

interface FakeDockerCall {
  readonly args: readonly string[];
}

function createFakeDocker(
  t: TestContext,
  env: Record<string, string> = {},
) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'lifecycle-fake-docker-'));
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
appendFileSync(
  process.env.FAKE_DOCKER_LOG,
  JSON.stringify({args}) + '\\n',
);

if (args[0] === 'ps') {
  if (process.env.FAKE_DOCKER_EXISTING_CONTAINER === '1') {
    process.stdout.write('ctr\\n');
  }
  process.exit(0);
}

if (process.env.FAKE_DOCKER_FAIL_COMMANDS === '1') {
  console.error('fake docker failure');
  process.exit(1);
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

function commandCalls(calls: readonly FakeDockerCall[]) {
  return calls.map((call) => ['docker', ...call.args]);
}

function composeRunCall(calls: readonly FakeDockerCall[]) {
  const call = calls.find(
    (entry) => entry.args[0] === 'compose' && entry.args.includes('run'),
  );
  assert.ok(call, 'Expected docker compose run to be called.');
  return call;
}

test('startContainer runs the requested Compose service as a named detached container', async (t) => {
  const fakeDocker = createFakeDocker(t);

  await Effect.runPromise(
    startContainer('ctr', 'agent', {}, {projectDirectory: '/repo'}),
  );

  assert.deepEqual(commandCalls(fakeDocker.readCalls()), [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      'name=^ctr$',
      '--format',
      '{{.Names}}',
    ],
    [
      'docker',
      'compose',
      '--project-directory',
      '/repo',
      'run',
      '-d',
      '--name',
      'ctr',
      'agent',
    ],
  ]);
});

test('startContainer injects dynamic env, mounts, workdir, and compose options', async (t) => {
  const fakeDocker = createFakeDocker(t);

  await Effect.runPromise(
    startContainer(
      'ctr',
      'worker',
      {FOO: 'bar', BAZ: 'qux'},
      {
        composeFile: '/repo/.sandcastle/compose.yaml',
        projectDirectory: '/repo',
        projectName: 'sandcastle-test',
        volumeMounts: [
          {
            hostPath: '/host/worktree',
            sandboxPath: '/home/agent/workspace',
          },
          {
            hostPath: '/host/auth.json',
            sandboxPath: '/home/agent/.codex/auth.json',
            readonly: true,
          },
        ],
        workdir: '/home/agent/workspace',
      },
    ),
  );

  const args = composeRunCall(fakeDocker.readCalls()).args;
  assert.deepEqual(args.slice(0, 8), [
    'compose',
    '-f',
    '/repo/.sandcastle/compose.yaml',
    '--project-directory',
    '/repo',
    '-p',
    'sandcastle-test',
    'run',
  ]);
  assert.ok(args.includes('FOO=bar'));
  assert.equal(args[args.indexOf('FOO=bar') - 1], '-e');
  assert.ok(args.includes('BAZ=qux'));
  assert.equal(args[args.indexOf('BAZ=qux') - 1], '-e');
  assert.ok(args.includes('/host/worktree:/home/agent/workspace'));
  assert.ok(
    args.includes('/host/auth.json:/home/agent/.codex/auth.json:ro'),
  );
  assert.equal(args[args.indexOf('--workdir') + 1], '/home/agent/workspace');
  assert.equal(args.at(-1), 'worker');
});

test('startContainer rejects when the named container already exists', async (t) => {
  createFakeDocker(t, {FAKE_DOCKER_EXISTING_CONTAINER: '1'});

  await assert.rejects(
    Effect.runPromise(startContainer('ctr', 'agent', {})),
    /already exists/,
  );
});

test('removeContainer stops and removes the named container', async (t) => {
  const fakeDocker = createFakeDocker(t);

  await Effect.runPromise(removeContainer('ctr'));

  assert.deepEqual(commandCalls(fakeDocker.readCalls()), [
    ['docker', 'stop', 'ctr'],
    ['docker', 'rm', 'ctr'],
  ]);
});

test('removeContainer ignores stop and rm failures during best-effort cleanup', async (t) => {
  createFakeDocker(t, {FAKE_DOCKER_FAIL_COMMANDS: '1'});

  await assert.doesNotReject(Effect.runPromise(removeContainer('ctr')));
});
