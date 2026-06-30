import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

const DOCKERFILE = '.sandcastle/Dockerfile';
const DINDTEST_COMPOSE_FILE = '.sandcastle/docker-compose.dindtest.yml';

function readText(path: string): string {
  return readFileSync(path, 'utf8');
}

function composeServiceBlock(composeText: string, serviceName: string): string {
  const serviceHeader = `  ${serviceName}:\n`;
  const start = composeText.indexOf(serviceHeader);
  assert.notEqual(start, -1, `Expected Compose service '${serviceName}'.`);

  const nextTopLevel = composeText.indexOf('\nvolumes:\n', start);
  assert.notEqual(nextTopLevel, -1, 'Expected Compose volumes section.');

  return composeText.slice(start, nextTopLevel);
}

test('dindtest agent keepalive comes from the Docker image default command', () => {
  const dockerfile = readText(DOCKERFILE);
  const composeText = readText(DINDTEST_COMPOSE_FILE);
  const agentService = composeServiceBlock(composeText, 'agent');

  assert.match(dockerfile, /^CMD \["sleep", "infinity"\]$/m);
  assert.doesNotMatch(dockerfile, /^ENTRYPOINT\b/m);
  assert.doesNotMatch(agentService, /^\s+command:/m);
});
