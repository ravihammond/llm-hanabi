import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {test} from 'node:test';

function prompt(name: string) {
  return readFileSync(path.join(process.cwd(), '.sandcastle', name), 'utf8');
}

test('implementation and review keep generic submodule commits local for Sandcastle handoff', () => {
  for (const name of ['implement-prompt.md', 'review-prompt.md']) {
    const contents = prompt(name);
    assert.match(contents, /mode 160000/);
    assert.match(contents, /every\s+changed submodule/i);
    assert.match(contents, /commit[\s\S]*nested repository/i);
    assert.match(contents, /parent gitlink/i);
    assert.match(contents, /do not push/i);
    assert.match(contents, /durable[\s\S]*handoff/i);
  }
});

test('merge consumes published nested results and never closes issues itself', () => {
  const contents = prompt('merge-prompt.md');
  assert.match(contents, /\{\{SUBMODULES\}\}/);
  assert.match(contents, /nested repositories only/i);
  assert.match(contents, /must not push the\s+superproject/i);
  assert.match(contents, /update.*parent gitlink/i);
  assert.match(contents, /duplicate commit pins/i);
  assert.match(contents, /fetch --no-tags.*recorded/i);
  assert.match(contents, /fresh/i);
  assert.match(contents, /do not close/i);
  assert.match(contents, /do not output COMPLETE[\s\S]*fails/i);
});
