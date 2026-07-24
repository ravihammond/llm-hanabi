import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {test} from 'node:test';

function prompt(name: string) {
  return readFileSync(path.join(process.cwd(), '.sandcastle', name), 'utf8');
}

function repositoryFile(name: string) {
  return readFileSync(path.join(process.cwd(), name), 'utf8');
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

test('agent guidance prohibits OOM-prone aggregate HSM validation', () => {
  const agents = repositoryFile('AGENTS.md');
  const implement = prompt('implement-prompt.md');

  for (const contents of [agents, implement]) {
    assert.match(contents, /aggregate (?:H-Group|HSM) test runs are prohibited/i);
    assert.match(contents, /one pytest process\s+at a time/i);
    assert.match(
      contents,
      /at most one explicitly relevant (?:H-Group|HSM) test file[\s\S]*per pytest process/i,
    );
    assert.match(contents, /tests\/obl\/obl_train\/hsm/);
  }

  assert.doesNotMatch(
    implement,
    /tests\/obl\/obl_train\/conventions\/h_group|nested `h_group`/,
  );
  assert.doesNotMatch(
    agents,
    /`uv run pytest tests\/obl\/obl_train\/conventions\/h_group\/ -q` for h_group-only work/,
  );
  assert.match(
    agents,
    /--ignore=tests\/obl\/obl_train\/hsm[\s\S]*--ignore=tests\/obl\/obl_train\/conventions\/h_group/,
  );
  assert.match(
    implement,
    /even when an issue explicitly names that path/i,
  );
});
