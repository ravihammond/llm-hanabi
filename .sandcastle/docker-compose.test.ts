import assert from 'node:assert/strict';
import {
  chmodSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test, type TestContext} from 'node:test';

import {dockerCompose} from './docker-compose.ts';

interface FakeDockerCall {
  readonly args: readonly string[];
}

function createFakeDocker(t: TestContext) {
  const testRoot = mkdtempSync(path.join(tmpdir(), 'compose-provider-docker-'));
  const dockerPath = path.join(testRoot, 'docker');
  const logPath = path.join(testRoot, 'docker.jsonl');
  const originalPath = process.env.PATH;
  const originalLog = process.env.FAKE_DOCKER_LOG;

  writeFileSync(
    dockerPath,
    `#!/usr/bin/env node
const {appendFileSync} = require('node:fs');

const args = process.argv.slice(2);
appendFileSync(
  process.env.FAKE_DOCKER_LOG,
  JSON.stringify({args}) + '\\n',
);

if (args[0] === 'exec') {
  process.stdout.write('ok\\n');
}

process.exit(0);
`,
    'utf8',
  );
  chmodSync(dockerPath, 0o755);

  process.env.PATH = `${testRoot}${path.delimiter}${process.env.PATH ?? ''}`;
  process.env.FAKE_DOCKER_LOG = logPath;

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
