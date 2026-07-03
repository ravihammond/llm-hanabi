import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';
import {test} from 'node:test';

const DOCKERFILE = '.sandcastle/Dockerfile';
const DINDTEST_COMPOSE_FILE = '.sandcastle/compose.yaml';

function readText(path: string): string {
  return readFileSync(path, 'utf8');
}

function composeServiceBlock(composeText: string, serviceName: string): string {
  const serviceHeader = `  ${serviceName}:\n`;
  const start = composeText.indexOf(serviceHeader);
  assert.notEqual(start, -1, `Expected Compose service '${serviceName}'.`);

  const nextService = composeText
    .slice(start + serviceHeader.length)
    .search(/\n  [A-Za-z0-9_-]+:\n/);
  const nextTopLevel = composeText.indexOf('\nvolumes:\n', start);
  assert.notEqual(nextTopLevel, -1, 'Expected Compose volumes section.');
  const end = nextService === -1
    ? nextTopLevel
    : start + serviceHeader.length + nextService;

  return composeText.slice(start, end);
}

test('dindtest agent keepalive comes from the Docker image default command', () => {
  const dockerfile = readText(DOCKERFILE);
  const composeText = readText(DINDTEST_COMPOSE_FILE);
  const agentService = composeServiceBlock(composeText, 'agent');

  assert.match(dockerfile, /^CMD \["sleep", "infinity"\]$/m);
  assert.doesNotMatch(dockerfile, /^ENTRYPOINT\b/m);
  assert.doesNotMatch(agentService, /^\s+command:/m);
});

test('single Sandcastle Dockerfile installs Docker client tooling only', () => {
  const dockerfile = readText(DOCKERFILE);

  assert.match(dockerfile, /download\.docker\.com\/linux\/debian/);
  assert.match(dockerfile, /apt-get install -y --no-install-recommends docker-ce-cli docker-compose-plugin/);
  assert.doesNotMatch(dockerfile, /\bdocker-ce\b(?!-cli)/);
  assert.doesNotMatch(dockerfile, /\bcontainerd\.io\b/);
  assert.doesNotMatch(dockerfile, /\bdocker-buildx-plugin\b/);
});

test('Sandcastle has no derived Docker-capable Dockerfile', () => {
  assert.equal(existsSync('.sandcastle/Dockerfile.docker'), false);
});
