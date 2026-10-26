import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';
import {test} from 'node:test';

const DOCKERFILE = '.sandcastle/Dockerfile';
const SANDCASTLE_AGENT_COMPOSE_FILE = '.sandcastle/compose.yaml';
const AGENT_START_SCRIPT = '.sandcastle/sandcastle-agent-start';

function readText(path: string): string {
  return readFileSync(path, 'utf8');
}

function composeServiceBlock(composeText: string, serviceName: string): string {
  const serviceHeader = `  ${serviceName}:\n`;
  const start = composeText.indexOf(serviceHeader);
  assert.notEqual(start, -1, `Expected Compose service '${serviceName}'.`);

  const nextServiceOffset = composeText
    .slice(start + serviceHeader.length)
    .search(/\n  [A-Za-z0-9_-]+:\n/);
  const nextTopLevelOffset = composeText
    .slice(start + serviceHeader.length)
    .search(/\n[A-Za-z0-9_-]+:\n/);
  const offsets = [nextServiceOffset, nextTopLevelOffset].filter(
    (offset) => offset !== -1,
  );
  const end =
    offsets.length === 0
      ? composeText.length
      : start + serviceHeader.length + Math.min(...offsets);

  return composeText.slice(start, end);
}

test('Sandcastle agent keepalive starts through the Docker socket shim command', () => {
  const dockerfile = readText(DOCKERFILE);
  const composeText = readText(SANDCASTLE_AGENT_COMPOSE_FILE);
  const agentService = composeServiceBlock(composeText, 'agent');

  assert.match(dockerfile, /^CMD \["sleep", "infinity"\]$/m);
  assert.doesNotMatch(dockerfile, /^ENTRYPOINT\b/m);
  assert.match(agentService, /command: \["\/usr\/local\/bin\/sandcastle-agent-start"\]/);
});

test('Sandcastle agent waits for the Docker socket shim before keepalive sleep', () => {
  const startScript = readText(AGENT_START_SCRIPT);

  assert.match(startScript, /while \[ ! -S "\/run\/sandcastle\/docker\.sock" \]/);
  assert.match(startScript, /kill -0 "\$shim_pid"/);
  assert.match(startScript, /sleep 0\.05/);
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

test('Sandcastle Compose runtime uses the host Docker socket through the agent shim', () => {
  const composeText = readText(SANDCASTLE_AGENT_COMPOSE_FILE);
  const agentService = composeServiceBlock(composeText, 'agent');

  assert.match(agentService, /DOCKER_HOST: unix:\/\/\/run\/sandcastle\/docker\.sock/);
  assert.match(agentService, /SANDCASTLE_HOST_DOCKER_SOCKET: \/run\/host-docker\.sock/);
  assert.match(agentService, /\/usr\/local\/bin\/sandcastle-agent-start/);
  assert.match(
    agentService,
    /\$\{SANDCASTLE_HOST_DOCKER_SOCKET:-\/var\/run\/docker\.sock\}:\/run\/host-docker\.sock/,
  );
  assert.doesNotMatch(composeText, /^\s+network_mode:/m);
  assert.doesNotMatch(composeText, /^\s+privileged:/m);
  assert.doesNotMatch(composeText, /^  docker:/m);
  assert.doesNotMatch(composeText, /docker:dind/);
  assert.doesNotMatch(composeText, /docker-cache/);

  const dockerfile = readText(DOCKERFILE);
  assert.match(dockerfile, /sandcastle-docker-socket-shim\.mjs/);
  assert.match(dockerfile, /sandcastle-agent-start/);
});
