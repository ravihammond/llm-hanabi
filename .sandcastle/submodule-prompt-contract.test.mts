import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';
import path from 'node:path';
import {test} from 'node:test';

function prompt(name: string) {
  return readFileSync(path.join(process.cwd(), '.sandcastle', name), 'utf8');
}

function repositoryFile(name: string) {
  return readFileSync(path.join(process.cwd(), name), 'utf8');
}

test('review applies the Sandcastle coding standards', () => {
  assert.equal(
    existsSync(path.join(process.cwd(), '.sandcastle', 'CODING_STANDARDS.md')),
    true,
  );

  const review = prompt('review-prompt.md');
  assert.match(review, /`\.sandcastle\/CODING_STANDARDS\.md`/);
  assert.doesNotMatch(review, /docs\/standards\/python-docstrings\.md/);
});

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
  assert.match(contents, /do not push the superproject or any nested repository/i);
  assert.match(contents, /update.*parent gitlink/i);
  assert.match(contents, /duplicate commit pins/i);
  assert.match(contents, /fetch its listed integration ref/i);
  assert.match(contents, /do not fetch an unadvertised raw SHA/i);
  assert.match(contents, /host non-force[\s\S]*fresh remote clone/i);
  assert.match(contents, /do not close/i);
  assert.match(contents, /do not output COMPLETE[\s\S]*fails/i);
});

test('agent guidance prohibits OOM-prone aggregate HSM validation', () => {
  const agents = repositoryFile('AGENTS.md');
  const implement = prompt('implement-prompt.md');
  const review = prompt('review-prompt.md');
  const merge = prompt('merge-prompt.md');

  for (const contents of [agents, implement]) {
    assert.match(contents, /aggregate (?:H-Group|HSM) test runs are prohibited/i);
    assert.match(contents, /one pytest process\s+at a time/i);
    assert.match(
      contents,
      /at most one explicitly relevant (?:H-Group|HSM) test file[\s\S]*per pytest process/i,
    );
    assert.match(contents, /tests\/obl\/obl_train\/conventions\/h_group/);
  }

  assert.doesNotMatch(
    agents,
    /`uv run pytest tests\/obl\/obl_train\/conventions\/h_group\/ -q` for h_group-only work/,
  );
  assert.match(
    agents,
    /uv run pytest tests\/ -q --ignore=tests\/obl\/obl_train\/conventions\/h_group/,
  );
  assert.match(implement, /even when an issue explicitly\s+names that path/i);
  for (const contents of [implement, review, merge]) {
    assert.match(contents, /fast, targeted/i);
    assert.match(contents, /do not run JAX-marked tests/i);
    assert.match(contents, /known multi-minute/i);
    assert.match(contents, /exact validation gap/i);
  }
});
