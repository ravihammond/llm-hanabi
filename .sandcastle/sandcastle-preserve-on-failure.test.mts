import assert from 'node:assert/strict';
import { execFile, execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { test } from 'node:test';

import {
  createSandbox,
  run,
  type AgentProvider,
  type SandboxProvider,
} from '@ai-hero/sandcastle';

const execFileAsync = promisify(execFile);

function createGitRepo(): string {
  const repo = mkdtempSync(path.join(tmpdir(), 'sandcastle-preserve-repo-'));
  execFileSync('git', ['init', '-q'], { cwd: repo });
  execFileSync('git', ['config', 'user.name', 'Sandcastle Test'], { cwd: repo });
  execFileSync('git', ['config', 'user.email', 'sandcastle@example.test'], {
    cwd: repo,
  });
  execFileSync('git', ['commit', '--allow-empty', '-qm', 'initial'], {
    cwd: repo,
  });
  return repo;
}

function fakeAgent(exitCode: number): AgentProvider {
  return {
    name: 'failing-test-agent',
    env: {},
    captureSessions: false,
    buildPrintCommand: () => ({
      command:
        exitCode === 0
          ? "printf '%s\\n' COMPLETE"
          : `printf '%s\\n' failure >&2; exit ${exitCode}`,
    }),
    parseStreamLine: (line) =>
      line === 'COMPLETE'
        ? [
            { type: 'text', text: line },
            { type: 'result', result: line },
          ]
        : [],
  };
}

interface LifecycleCalls {
  close: number;
  preserve: number;
}

function fakeSandboxProvider(calls: LifecycleCalls): SandboxProvider {
  return {
    tag: 'bind-mount',
    name: 'fake-bind-mount',
    env: {},
    sandboxHomedir: '/tmp',
    create: async ({ worktreePath }) => ({
      worktreePath,
      exec: async (command, options) => {
        try {
          const result = await execFileAsync('sh', ['-c', command], {
            cwd: options?.cwd ?? worktreePath,
            encoding: 'utf8',
            input: options?.stdin,
          });
          for (const line of result.stdout.split('\n')) {
            if (line) options?.onLine?.(line);
          }
          return { stdout: result.stdout, stderr: result.stderr, exitCode: 0 };
        } catch (error) {
          const failed = error as Error & {
            code?: number;
            stdout?: string;
            stderr?: string;
          };
          return {
            stdout: failed.stdout ?? '',
            stderr: failed.stderr ?? failed.message,
            exitCode: failed.code ?? 1,
          };
        }
      },
      copyFileIn: async () => undefined,
      copyFileOut: async () => undefined,
      preserve: async () => {
        calls.preserve += 1;
      },
      close: async () => {
        calls.close += 1;
      },
    }),
  };
}

test('run preserves a clean worktree and open sandbox handle on failure when requested', async (t) => {
  const repo = createGitRepo();
  const calls = { close: 0, preserve: 0 };
  const preservedWorktreePath = path.join(
    repo,
    '.sandcastle',
    'worktrees',
    'sandcastle-retained-failure',
  );
  t.after(() => {
    execFileSync('git', ['worktree', 'remove', '--force', preservedWorktreePath], {
      cwd: repo,
    });
    rmSync(repo, { recursive: true, force: true });
  });

  await assert.rejects(
    run({
      cwd: repo,
      name: 'retained-failure',
      prompt: 'fail',
      agent: fakeAgent(17),
      sandbox: fakeSandboxProvider(calls),
      branchStrategy: {
        type: 'branch',
        branch: 'sandcastle/retained-failure',
      },
      preserveOnFailure: true,
    }),
    (error: Error) => {
      assert.match(error.message, /exited with code 17/);
      return true;
    },
  );

  assert.deepEqual(calls, { close: 0, preserve: 1 });
  assert.equal(
    execFileSync('git', ['worktree', 'list', '--porcelain'], {
      cwd: repo,
      encoding: 'utf8',
    }).includes(preservedWorktreePath),
    true,
  );
});

test('run still closes the sandbox and removes a clean worktree after success', async (t) => {
  const repo = createGitRepo();
  const calls = { close: 0, preserve: 0 };
  t.after(() => rmSync(repo, { recursive: true, force: true }));

  const result = await run({
    cwd: repo,
    name: 'clean-success',
    prompt: 'succeed',
    agent: fakeAgent(0),
    sandbox: fakeSandboxProvider(calls),
    branchStrategy: {
      type: 'branch',
      branch: 'sandcastle/clean-success',
    },
    completionSignal: 'COMPLETE',
    preserveOnFailure: true,
  });

  assert.equal(result.completionSignal, 'COMPLETE');
  assert.deepEqual(calls, { close: 1, preserve: 0 });
});

test('run reports parsed stdout errors even when Codex writes its stdin notice to stderr', async (t) => {
  const repo = createGitRepo();
  const calls = { close: 0, preserve: 0 };
  t.after(() => rmSync(repo, { recursive: true, force: true }));
  const agent: AgentProvider = {
    name: 'codex-shaped-test-agent',
    env: {},
    captureSessions: false,
    buildPrintCommand: () => ({
      command:
        "printf '%s\\n' '{\"type\":\"error\",\"message\":\"actual API failure\"}'; " +
        "printf '%s\\n' 'Reading prompt from stdin...' >&2; exit 1",
    }),
    parseStreamLine: (line) => {
      const event = JSON.parse(line) as { type: string; message: string };
      return event.type === 'error'
        ? [{ type: 'result', result: event.message }]
        : [];
    },
  };

  await assert.rejects(
    run({
      cwd: repo,
      name: 'stdout-error',
      prompt: 'fail',
      agent,
      sandbox: fakeSandboxProvider(calls),
      branchStrategy: { type: 'head' },
    }),
    (error: Error) => {
      assert.match(error.message, /Reading prompt from stdin/);
      assert.match(error.message, /actual API failure/);
      return true;
    },
  );
  assert.deepEqual(calls, { close: 1, preserve: 0 });
});

test('a reusable sandbox can detach provider cleanup without closing', async (t) => {
  const repo = createGitRepo();
  const calls = { close: 0, preserve: 0 };
  const sandbox = await createSandbox({
    cwd: repo,
    branch: 'sandcastle/reusable-failure',
    sandbox: fakeSandboxProvider(calls),
  });
  t.after(async () => {
    await sandbox.close();
    rmSync(repo, { recursive: true, force: true });
  });

  await sandbox.preserve();

  assert.deepEqual(calls, { close: 0, preserve: 1 });
});
