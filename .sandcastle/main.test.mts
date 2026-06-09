import assert from 'node:assert/strict';
import {test} from 'node:test';

import {parseCliOptions} from './main.mts';

test('defaults to a single non-smoke, non-stdout run when no flags are given', () => {
  const options = parseCliOptions([]);
  assert.deepEqual(options, {smoke: false, stdout: false, iterations: 1});
});

test('--smoke enables smoke mode', () => {
  assert.equal(parseCliOptions(['--smoke']).smoke, true);
});

test('--stdout enables stdout logging', () => {
  assert.equal(parseCliOptions(['--stdout']).stdout, true);
});

test('--iterations reads a count in the space-separated form', () => {
  assert.equal(parseCliOptions(['--iterations', '5']).iterations, 5);
});

test('--iterations=N reads a count in the equals form', () => {
  assert.equal(parseCliOptions(['--iterations=3']).iterations, 3);
});

test('--iterations rejects a non-numeric value', () => {
  assert.throws(() => parseCliOptions(['--iterations', 'abc']));
});

test('--iterations rejects a non-positive value', () => {
  assert.throws(() => parseCliOptions(['--iterations', '0']));
});

test('flags combine into one options object', () => {
  const options = parseCliOptions(['--smoke', '--stdout', '--iterations', '4']);
  assert.deepEqual(options, {smoke: true, stdout: true, iterations: 4});
});
