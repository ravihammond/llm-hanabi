import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { test } from 'node:test';

function collectRequestBody(request) {
  return new Promise((resolve) => {
    const chunks = [];
    request.on('data', (chunk) => chunks.push(chunk));
    request.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
  });
}

async function startFakeDocker(t, handler) {
  const root = mkdtempSync(path.join(tmpdir(), 'docker-shim-test-'));
  const socketPath = path.join(root, 'host-docker.sock');
  const server = http.createServer(handler);

  await new Promise((resolve) => server.listen(socketPath, resolve));
  t.after(async () => {
    await new Promise((resolve) => server.close(resolve));
    rmSync(root, { recursive: true, force: true });
  });

  return { root, socketPath };
}

async function startShim(t, options) {
  const shimSocketPath = path.join(options.root, 'shim.sock');
  const child = spawn(process.execPath, ['.sandcastle/docker-socket-shim.mjs'], {
    cwd: process.cwd(),
    stdio: ['ignore', 'pipe', 'pipe'],
    env: {
      ...process.env,
      SANDCASTLE_DOCKER_SHIM_SOCKET: shimSocketPath,
      SANDCASTLE_HOST_DOCKER_SOCKET: options.hostSocketPath,
      SANDCASTLE_AGENT_CONTAINER_NAME: 'sandcastle-worker-agent',
    },
  });
  t.after(() => child.kill('SIGTERM'));

  await waitForSocket(shimSocketPath, child);
  return { child, shimSocketPath };
}

function waitForSocket(socketPath, child) {
  return new Promise((resolve, reject) => {
    const deadline = Date.now() + 3000;
    const check = () => {
      const request = http.request(
        { socketPath, path: '/_ping', method: 'GET', timeout: 100 },
        (response) => {
          response.resume();
          resolve();
        },
      );
      request.on('error', (error) => {
        if (Date.now() >= deadline) {
          reject(error);
          return;
        }
        setTimeout(check, 25);
      });
      request.end();
    };
    child.once('exit', (code) => reject(new Error(`shim exited with ${code}`)));
    check();
  });
}

function dockerRequest(socketPath, options) {
  return new Promise((resolve, reject) => {
    const body = options.body === undefined ? undefined : JSON.stringify(options.body);
    const request = http.request(
      {
        socketPath,
        path: options.path,
        method: options.method,
        headers:
          body === undefined
            ? undefined
            : {
                'content-type': 'application/json',
                'content-length': Buffer.byteLength(body),
              },
      },
      async (response) => {
        const text = await collectResponseBody(response);
        resolve({ statusCode: response.statusCode, body: text });
      },
    );
    request.on('error', reject);
    if (body !== undefined) {
      request.write(body);
    }
    request.end();
  });
}

function collectResponseBody(response) {
  return new Promise((resolve) => {
    const chunks = [];
    response.on('data', (chunk) => chunks.push(chunk));
    response.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
  });
}

async function startTcpServer(t, handler) {
  const server = net.createServer(handler);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  return server.address().port;
}

async function reserveTcpPort() {
  const server = net.createServer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  await new Promise((resolve) => server.close(resolve));
  return port;
}

async function assertTcpPortCanBeBound(port) {
  const server = net.createServer();
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', resolve);
  });
  await new Promise((resolve) => server.close(resolve));
}

function readFromTcpPort(port) {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection({ host: '127.0.0.1', port });
    const chunks = [];
    socket.on('data', (chunk) => chunks.push(chunk));
    socket.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    socket.on('error', reject);
  });
}

test('Docker socket shim removes loopback port bindings before forwarding container create', async (t) => {
  let forwardedCreateBody;
  const fakeDocker = await startFakeDocker(t, async (request, response) => {
    if (request.method === 'GET' && request.url === '/_ping') {
      response.writeHead(200);
      response.end('OK');
      return;
    }
    if (
      request.method === 'POST' &&
      request.url?.startsWith('/v1.43/containers/create')
    ) {
      forwardedCreateBody = JSON.parse(await collectRequestBody(request));
      response.writeHead(201, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ Id: 'container-1', Warnings: [] }));
      return;
    }
    response.writeHead(404);
    response.end();
  });
  const shim = await startShim(t, {
    root: fakeDocker.root,
    hostSocketPath: fakeDocker.socketPath,
  });

  const result = await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/create?name=sandcastle-llm-hanabi-worker-1-hanabi-live-server-1',
    body: {
      Config: {
        Labels: {
          'com.docker.compose.project': 'sandcastle-llm-hanabi-worker-1',
          'com.docker.compose.service': 'hanabi-live-server',
        },
      },
      HostConfig: {
        PortBindings: {
          '80/tcp': [{ HostIp: '127.0.0.1', HostPort: '1212' }],
          '8081/tcp': [{ HostIp: '127.0.0.1', HostPort: '8081' }],
        },
      },
    },
  });

  assert.equal(result.statusCode, 201);
  assert.deepEqual(JSON.parse(result.body), { Id: 'container-1', Warnings: [] });
  assert.deepEqual(forwardedCreateBody.HostConfig.PortBindings, {});
});

test('Docker socket shim brokers stripped loopback ports inside the agent namespace', async (t) => {
  const upstreamPort = await startTcpServer(t, (socket) => {
    socket.end('brokered response');
  });
  const brokerPort = await reserveTcpPort();
  const networkConnectRequests = [];
  const fakeDocker = await startFakeDocker(t, async (request, response) => {
    if (request.method === 'GET' && request.url === '/_ping') {
      response.writeHead(200);
      response.end('OK');
      return;
    }
    if (
      request.method === 'POST' &&
      request.url?.startsWith('/v1.43/containers/create')
    ) {
      await collectRequestBody(request);
      response.writeHead(201, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ Id: 'container-1', Warnings: [] }));
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/containers/container-1/start'
    ) {
      await collectRequestBody(request);
      response.writeHead(204);
      response.end();
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/networks/sandcastle-llm-hanabi-worker-1_default/connect'
    ) {
      networkConnectRequests.push(JSON.parse(await collectRequestBody(request)));
      response.writeHead(200);
      response.end();
      return;
    }
    response.writeHead(404);
    response.end();
  });
  const shim = await startShim(t, {
    root: fakeDocker.root,
    hostSocketPath: fakeDocker.socketPath,
  });

  await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/create?name=worker-server',
    body: {
      Config: {
        Labels: {
          'com.docker.compose.project': 'sandcastle-llm-hanabi-worker-1',
          'com.docker.compose.service': '127.0.0.1',
        },
      },
      HostConfig: {
        PortBindings: {
          [`${upstreamPort}/tcp`]: [
            { HostIp: '127.0.0.1', HostPort: String(brokerPort) },
          ],
        },
      },
    },
  });
  const startResult = await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/container-1/start',
  });

  assert.equal(startResult.statusCode, 204);
  assert.deepEqual(networkConnectRequests, [
    { Container: 'sandcastle-worker-agent' },
  ]);
  assert.equal(await readFromTcpPort(brokerPort), 'brokered response');
});

test('Docker socket shim reads Compose labels from top-level create labels', async (t) => {
  const upstreamPort = await startTcpServer(t, (socket) => {
    socket.end('brokered response');
  });
  const brokerPort = await reserveTcpPort();
  const networkConnectRequests = [];
  const fakeDocker = await startFakeDocker(t, async (request, response) => {
    if (request.method === 'GET' && request.url === '/_ping') {
      response.writeHead(200);
      response.end('OK');
      return;
    }
    if (
      request.method === 'POST' &&
      request.url?.startsWith('/v1.43/containers/create')
    ) {
      await collectRequestBody(request);
      response.writeHead(201, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ Id: 'container-1', Warnings: [] }));
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/containers/container-1/start'
    ) {
      await collectRequestBody(request);
      response.writeHead(204);
      response.end();
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/networks/sandcastle-llm-hanabi-worker-1_default/connect'
    ) {
      networkConnectRequests.push(JSON.parse(await collectRequestBody(request)));
      response.writeHead(200);
      response.end();
      return;
    }
    response.writeHead(404);
    response.end();
  });
  const shim = await startShim(t, {
    root: fakeDocker.root,
    hostSocketPath: fakeDocker.socketPath,
  });

  await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/create?name=worker-server',
    body: {
      Labels: {
        'com.docker.compose.project': 'sandcastle-llm-hanabi-worker-1',
        'com.docker.compose.service': '127.0.0.1',
      },
      HostConfig: {
        PortBindings: {
          [`${upstreamPort}/tcp`]: [
            { HostIp: '127.0.0.1', HostPort: String(brokerPort) },
          ],
        },
      },
    },
  });
  const startResult = await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/container-1/start',
  });

  assert.equal(startResult.statusCode, 204);
  assert.deepEqual(networkConnectRequests, [
    { Container: 'sandcastle-worker-agent' },
  ]);
  assert.equal(await readFromTcpPort(brokerPort), 'brokered response');
});

test('Docker socket shim reads Compose labels from inspect when create labels are absent', async (t) => {
  const upstreamPort = await startTcpServer(t, (socket) => {
    socket.end('brokered response');
  });
  const brokerPort = await reserveTcpPort();
  const networkConnectRequests = [];
  const fakeDocker = await startFakeDocker(t, async (request, response) => {
    if (request.method === 'GET' && request.url === '/_ping') {
      response.writeHead(200);
      response.end('OK');
      return;
    }
    if (
      request.method === 'POST' &&
      request.url?.startsWith('/v1.43/containers/create')
    ) {
      await collectRequestBody(request);
      response.writeHead(201, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ Id: 'container-1', Warnings: [] }));
      return;
    }
    if (
      request.method === 'GET' &&
      request.url === '/v1.43/containers/container-1/json'
    ) {
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({
        Config: {
          Labels: {
            'com.docker.compose.project': 'sandcastle-llm-hanabi-worker-1',
            'com.docker.compose.service': '127.0.0.1',
          },
        },
      }));
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/containers/container-1/start'
    ) {
      await collectRequestBody(request);
      response.writeHead(204);
      response.end();
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/networks/sandcastle-llm-hanabi-worker-1_default/connect'
    ) {
      networkConnectRequests.push(JSON.parse(await collectRequestBody(request)));
      response.writeHead(200);
      response.end();
      return;
    }
    response.writeHead(404);
    response.end();
  });
  const shim = await startShim(t, {
    root: fakeDocker.root,
    hostSocketPath: fakeDocker.socketPath,
  });

  await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/create?name=worker-server',
    body: {
      HostConfig: {
        PortBindings: {
          [`${upstreamPort}/tcp`]: [
            { HostIp: '127.0.0.1', HostPort: String(brokerPort) },
          ],
        },
      },
    },
  });
  const startResult = await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/container-1/start',
  });

  assert.equal(startResult.statusCode, 204);
  assert.deepEqual(networkConnectRequests, [
    { Container: 'sandcastle-worker-agent' },
  ]);
  assert.equal(await readFromTcpPort(brokerPort), 'brokered response');
});

test('Docker socket shim releases agent-local brokers when a container stops', async (t) => {
  const upstreamPort = await startTcpServer(t, (socket) => {
    socket.end('brokered response');
  });
  const brokerPort = await reserveTcpPort();
  const networkConnectRequests = [];
  let nextContainerId = 1;
  const fakeDocker = await startFakeDocker(t, async (request, response) => {
    if (request.method === 'GET' && request.url === '/_ping') {
      response.writeHead(200);
      response.end('OK');
      return;
    }
    if (
      request.method === 'POST' &&
      request.url?.startsWith('/v1.43/containers/create')
    ) {
      await collectRequestBody(request);
      response.writeHead(201, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ Id: `container-${nextContainerId++}`, Warnings: [] }));
      return;
    }
    if (
      request.method === 'POST' &&
      /^\/v1\.43\/containers\/container-\d+\/start$/.test(request.url ?? '')
    ) {
      await collectRequestBody(request);
      response.writeHead(204);
      response.end();
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/containers/container-1/stop'
    ) {
      await collectRequestBody(request);
      response.writeHead(204);
      response.end();
      return;
    }
    if (
      request.method === 'POST' &&
      request.url === '/v1.43/networks/sandcastle-llm-hanabi-worker-1_default/connect'
    ) {
      networkConnectRequests.push(JSON.parse(await collectRequestBody(request)));
      response.writeHead(200);
      response.end();
      return;
    }
    response.writeHead(404);
    response.end();
  });
  const shim = await startShim(t, {
    root: fakeDocker.root,
    hostSocketPath: fakeDocker.socketPath,
  });

  const createContainer = () =>
    dockerRequest(shim.shimSocketPath, {
      method: 'POST',
      path: '/v1.43/containers/create?name=worker-server',
      body: {
        Config: {
          Labels: {
            'com.docker.compose.project': 'sandcastle-llm-hanabi-worker-1',
            'com.docker.compose.service': '127.0.0.1',
          },
        },
        HostConfig: {
          PortBindings: {
            [`${upstreamPort}/tcp`]: [
              { HostIp: '127.0.0.1', HostPort: String(brokerPort) },
            ],
          },
        },
      },
    });

  await createContainer();
  await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/container-1/start',
  });
  assert.equal(await readFromTcpPort(brokerPort), 'brokered response');

  const stopResult = await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/container-1/stop',
  });
  assert.equal(stopResult.statusCode, 204);
  await assertTcpPortCanBeBound(brokerPort);

  await createContainer();
  await dockerRequest(shim.shimSocketPath, {
    method: 'POST',
    path: '/v1.43/containers/container-2/start',
  });

  assert.deepEqual(networkConnectRequests, [
    { Container: 'sandcastle-worker-agent' },
    { Container: 'sandcastle-worker-agent' },
  ]);
  assert.equal(await readFromTcpPort(brokerPort), 'brokered response');
});
