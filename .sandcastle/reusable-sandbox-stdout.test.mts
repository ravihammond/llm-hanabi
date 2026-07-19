import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  createSandbox,
  type AgentProvider,
  type Sandbox,
} from '@ai-hero/sandcastle';
import { noSandbox } from '@ai-hero/sandcastle/sandboxes/no-sandbox';

const CHILD_ENV = 'SANDCASTLE_REUSABLE_STDOUT_TEST_CHILD';
const MARKER = 'IMPLEMENT_REUSABLE_STDOUT_MARKER';
const RAW_LINE = JSON.stringify({ type: 'marker.raw', marker: MARKER });

const markerAgent: AgentProvider = {
  name: 'marker-agent',
  env: {},
  captureSessions: false,
  buildPrintCommand: () => ({
    command: `${JSON.stringify(process.execPath)} -e ${JSON.stringify(
      `process.stdout.write(${JSON.stringify(`${RAW_LINE}\n`)})`,
    )}`,
  }),
  parseStreamLine: () => [
    { type: 'text', text: MARKER },
    { type: 'result', result: MARKER },
  ],
};

async function runReusableImplement(): Promise<void> {
  const repoPath = mkdtempSync(
    path.join(tmpdir(), 'sandcastle-reusable-stdout-test-'),
  );
  execFileSync('git', ['init', '-b', 'main'], { cwd: repoPath });
  execFileSync('git', ['config', 'user.email', 'test@example.com'], {
    cwd: repoPath,
  });
  execFileSync('git', ['config', 'user.name', 'Sandcastle Test'], {
    cwd: repoPath,
  });
  writeFileSync(path.join(repoPath, 'README.md'), 'test repository\n');
  execFileSync('git', ['add', 'README.md'], { cwd: repoPath });
  execFileSync('git', ['commit', '-m', 'Initial commit'], { cwd: repoPath });

  let sandbox: Sandbox | undefined;

  try {
    sandbox = await createSandbox({
      branch: 'sandcastle/reusable-stdout-test',
      cwd: repoPath,
      sandbox: noSandbox(),
    });
    await sandbox.run({
      name: 'implement',
      agent: markerAgent,
      prompt: 'Emit the deterministic marker.',
      maxIterations: 1,
      logging: { type: 'stdout' },
    });
  } finally {
    await sandbox?.close();
    rmSync(repoPath, { recursive: true, force: true });
  }
}

if (process.env[CHILD_ENV] === '1') {
  await runReusableImplement();
} else {
  test('installed Sandcastle streams reusable implement output without raw lines', () => {
    const result = spawnSync(
      process.execPath,
      ['--import', 'tsx', fileURLToPath(import.meta.url)],
      {
        cwd: process.cwd(),
        encoding: 'utf8',
        env: { ...process.env, [CHILD_ENV]: '1' },
      },
    );

    assert.equal(result.status, 0, result.stderr);
    assert.match(result.stdout, /┌\s+implement/);
    assert.match(result.stdout, new RegExp(MARKER));
    assert.doesNotMatch(result.stdout, /"type":"marker\.raw"/);
  });
}
