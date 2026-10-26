import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';

test('Sandcastle image exposes a working Codex CLI', () => {
  const result = spawnSync(
    'docker',
    [
      'run',
      '--rm',
      '--entrypoint',
      '/usr/local/bin/codex',
      'sandcastle:llm-hanabi',
      '--version',
    ],
    { encoding: 'utf8' },
  );

  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /^codex-cli 0\.144\.5$/m);
});
