import { mkdirSync, rmSync } from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import { dirname } from 'node:path';

const shimSocketPath =
  process.env.SANDCASTLE_DOCKER_SHIM_SOCKET ?? '/run/sandcastle/docker.sock';
const hostDockerSocketPath =
  process.env.SANDCASTLE_HOST_DOCKER_SOCKET ?? '/run/host-docker.sock';

const portMappingsByContainer = new Map();
const connectedNetworks = new Set();
const brokers = new Map();

mkdirSync(dirname(shimSocketPath), { recursive: true });
rmSync(shimSocketPath, { force: true });

const server = http.createServer(async (request, response) => {
  try {
    await handleDockerRequest(request, response);
  } catch (error) {
    response.writeHead(502, { 'content-type': 'application/json' });
    response.end(
      JSON.stringify({
        message: error instanceof Error ? error.message : String(error),
      }),
    );
  }
});

server.listen(shimSocketPath);

async function handleDockerRequest(request, response) {
  const requestBody = await readRequestBody(request);
  const createRequest = parseCreateContainerRequest(request, requestBody);
  if (createRequest === undefined) {
    const forwarded = await forwardToDocker(request, requestBody);
    const startRequest = parseStartContainerRequest(request);
    const deactivateRequest = parseDeactivateContainerRequest(request);
    if (isSuccessful(forwarded) && startRequest !== undefined) {
      await activatePortBrokers(startRequest);
    }
    if (isSuccessful(forwarded) && deactivateRequest !== undefined) {
      await deactivatePortBrokers(deactivateRequest);
    }
    writeDockerResponse(response, forwarded);
    return;
  }

  const forwarded = await forwardToDocker(
    request,
    Buffer.from(JSON.stringify(createRequest.body)),
  );
  if (isSuccessful(forwarded)) {
    await recordCreatedContainer(createRequest, forwarded.body);
  }
  writeDockerResponse(response, forwarded);
}

function isSuccessful(response) {
  return (
    response.statusCode !== undefined &&
    response.statusCode >= 200 &&
    response.statusCode < 300
  );
}

function parseCreateContainerRequest(request, requestBody) {
  if (
    request.method !== 'POST' ||
    !containerCreatePathPattern().test(request.url ?? '')
  ) {
    return undefined;
  }
  if (requestBody.length === 0) {
    return undefined;
  }

  const body = JSON.parse(requestBody.toString('utf8'));
  const mappings = removeLoopbackPortBindings(body);
  const containerName = containerNameFromCreateUrl(request.url ?? '');
  const apiPrefix = dockerApiPrefixFromUrl(request.url ?? '');
  return { body, mappings, containerName, apiPrefix };
}

function containerCreatePathPattern() {
  return /^\/(?:v[\d.]+\/)?containers\/create(?:\?|$)/;
}

function containerNameFromCreateUrl(url) {
  const parsed = new URL(url, 'http://docker');
  return parsed.searchParams.get('name') ?? undefined;
}

function dockerApiPrefixFromUrl(url) {
  const match = url.match(/^(\/v[\d.]+)?\/containers\//);
  return match?.[1] ?? '';
}

function parseStartContainerRequest(request) {
  if (request.method !== 'POST') {
    return undefined;
  }
  const match = (request.url ?? '').match(
    /^(\/v[\d.]+)?\/containers\/([^/]+)\/start(?:\?|$)/,
  );
  if (match === null) {
    return undefined;
  }
  return {
    apiPrefix: match[1] ?? '',
    container: decodeURIComponent(match[2]),
  };
}

function parseDeactivateContainerRequest(request) {
  if (request.method === 'POST') {
    const match = (request.url ?? '').match(
      /^(?:\/v[\d.]+)?\/containers\/([^/]+)\/(?:stop|kill)(?:\?|$)/,
    );
    return match === null ? undefined : decodeURIComponent(match[1]);
  }
  if (request.method === 'DELETE') {
    const match = (request.url ?? '').match(
      /^(?:\/v[\d.]+)?\/containers\/([^/?]+)(?:\?|$)/,
    );
    return match === null ? undefined : decodeURIComponent(match[1]);
  }
  return undefined;
}

function removeLoopbackPortBindings(body) {
  const labels = body?.Config?.Labels ?? body?.Labels ?? {};
  const project = labels['com.docker.compose.project'];
  const service = labels['com.docker.compose.service'];
  const portBindings = body?.HostConfig?.PortBindings;
  if (portBindings === undefined || portBindings === null) {
    return [];
  }

  const retainedBindings = {};
  const mappings = [];
  for (const [containerPortSpec, bindings] of Object.entries(portBindings)) {
    const retainedForPort = [];
    for (const binding of bindings ?? []) {
      if (isLoopbackHost(binding.HostIp) && binding.HostPort) {
        mappings.push({
          project,
          service,
          hostIp: binding.HostIp,
          hostPort: Number(binding.HostPort),
          containerPort: Number(containerPortSpec.split('/')[0]),
          protocol: containerPortSpec.split('/')[1] ?? 'tcp',
        });
      } else {
        retainedForPort.push(binding);
      }
    }
    if (retainedForPort.length > 0) {
      retainedBindings[containerPortSpec] = retainedForPort;
    }
  }
  body.HostConfig.PortBindings = retainedBindings;
  return mappings;
}

function isLoopbackHost(host) {
  return host === '127.0.0.1' || host === 'localhost' || host === '::1';
}

async function recordCreatedContainer(createRequest, responseBody) {
  if (createRequest.mappings.length === 0) {
    return;
  }
  const response = JSON.parse(responseBody.toString('utf8'));
  const id = response.Id;
  if (typeof id !== 'string' || id.length === 0) {
    return;
  }
  const labels = await inspectContainerLabels(createRequest.apiPrefix, id);
  const mappings = createRequest.mappings.map((mapping) => ({
    ...mapping,
    project: mapping.project ?? labels['com.docker.compose.project'],
    service: mapping.service ?? labels['com.docker.compose.service'],
  }));
  const aliases = [
    id,
    ...containerNameAliases(createRequest.containerName),
  ];
  const metadata = {
    id,
    name: createRequest.containerName,
    aliases,
    mappings,
  };
  for (const alias of aliases) {
    portMappingsByContainer.set(alias, metadata);
  }
}

async function inspectContainerLabels(apiPrefix, containerId) {
  try {
    const response = await forwardRawToDocker({
      method: 'GET',
      path: `${apiPrefix}/containers/${encodeURIComponent(containerId)}/json`,
      headers: {},
      body: Buffer.alloc(0),
    });
    if (!isSuccessful(response)) {
      return {};
    }
    const body = JSON.parse(response.body.toString('utf8'));
    return body?.Config?.Labels ?? body?.Labels ?? {};
  } catch {
    return {};
  }
}

function containerNameAliases(containerName) {
  if (containerName === undefined) {
    return [];
  }
  if (containerName.startsWith('/')) {
    return [containerName, containerName.slice(1)];
  }
  return [containerName];
}

function forwardToDocker(request, body) {
  return forwardRawToDocker({
    method: request.method,
    path: request.url,
    headers: request.headers,
    body,
  });
}

function forwardRawToDocker(options) {
  const headers = { ...options.headers };
  delete headers['transfer-encoding'];
  headers['content-length'] = String(options.body.length);

  return new Promise((resolve, reject) => {
    const upstream = http.request(
      {
        socketPath: hostDockerSocketPath,
        method: options.method,
        path: options.path,
        headers,
      },
      async (upstreamResponse) => {
        resolve({
          statusCode: upstreamResponse.statusCode,
          statusMessage: upstreamResponse.statusMessage,
          headers: upstreamResponse.headers,
          body: await readResponseBody(upstreamResponse),
        });
      },
    );
    upstream.on('error', reject);
    if (options.body.length > 0) {
      upstream.write(options.body);
    }
    upstream.end();
  });
}

async function activatePortBrokers(startRequest) {
  const metadata = portMappingsByContainer.get(startRequest.container);
  if (metadata === undefined) {
    return;
  }

  const projects = [
    ...new Set(metadata.mappings.map((mapping) => mapping.project).filter(Boolean)),
  ];
  for (const project of projects) {
    await connectAgentToComposeNetwork(startRequest.apiPrefix, project);
  }
  for (const mapping of metadata.mappings) {
    await startPortBroker(mapping);
  }
}

async function deactivatePortBrokers(container) {
  const metadata = portMappingsByContainer.get(container);
  if (metadata === undefined) {
    return;
  }

  await Promise.all(metadata.mappings.map((mapping) => closePortBroker(mapping)));
  for (const project of [
    ...new Set(metadata.mappings.map((mapping) => mapping.project).filter(Boolean)),
  ]) {
    connectedNetworks.delete(`${project}_default`);
  }
  for (const alias of metadata.aliases) {
    portMappingsByContainer.delete(alias);
  }
}

async function connectAgentToComposeNetwork(apiPrefix, project) {
  const agentContainer = process.env.SANDCASTLE_AGENT_CONTAINER_NAME;
  if (!agentContainer) {
    return;
  }
  const networkName = `${project}_default`;
  if (connectedNetworks.has(networkName)) {
    return;
  }

  const response = await forwardRawToDocker({
    method: 'POST',
    path: `${apiPrefix}/networks/${encodeURIComponent(networkName)}/connect`,
    headers: { 'content-type': 'application/json' },
    body: Buffer.from(JSON.stringify({ Container: agentContainer })),
  });
  if (
    response.statusCode !== undefined &&
    response.statusCode >= 400 &&
    response.statusCode !== 403 &&
    response.statusCode !== 409
  ) {
    throw new Error(
      `Could not connect agent container to Docker network ${networkName}: ` +
        response.body.toString('utf8'),
    );
  }
  connectedNetworks.add(networkName);
}

function startPortBroker(mapping) {
  if (
    mapping.protocol !== 'tcp' ||
    !mapping.service ||
    !Number.isInteger(mapping.hostPort) ||
    !Number.isInteger(mapping.containerPort)
  ) {
    return Promise.resolve();
  }

  const key = `${mapping.hostIp}:${mapping.hostPort}`;
  if (brokers.has(key)) {
    return Promise.resolve();
  }

  const sockets = new Set();
  const server = net.createServer((clientSocket) => {
    const targetSocket = net.createConnection({
      host: mapping.service,
      port: mapping.containerPort,
    });
    sockets.add(clientSocket);
    sockets.add(targetSocket);
    clientSocket.pipe(targetSocket);
    targetSocket.pipe(clientSocket);
    const closeBoth = () => {
      clientSocket.destroy();
      targetSocket.destroy();
    };
    clientSocket.on('close', () => sockets.delete(clientSocket));
    targetSocket.on('close', () => sockets.delete(targetSocket));
    clientSocket.on('error', closeBoth);
    targetSocket.on('error', closeBoth);
  });

  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(mapping.hostPort, mapping.hostIp, () => {
      server.off('error', reject);
      brokers.set(key, { server, sockets });
      resolve();
    });
  });
}

function closePortBroker(mapping) {
  const key = `${mapping.hostIp}:${mapping.hostPort}`;
  const broker = brokers.get(key);
  if (broker === undefined) {
    return Promise.resolve();
  }
  brokers.delete(key);
  for (const socket of broker.sockets) {
    socket.destroy();
  }
  return new Promise((resolve) => {
    broker.server.close(() => resolve());
  });
}

function writeDockerResponse(response, forwarded) {
  if (forwarded.statusMessage === undefined) {
    response.writeHead(forwarded.statusCode ?? 500, forwarded.headers);
  } else {
    response.writeHead(
      forwarded.statusCode ?? 500,
      forwarded.statusMessage,
      forwarded.headers,
    );
  }
  response.end(forwarded.body);
}

function readRequestBody(request) {
  return readStream(request);
}

function readResponseBody(response) {
  return readStream(response);
}

function readStream(stream) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    stream.on('data', (chunk) => chunks.push(chunk));
    stream.on('end', () => resolve(Buffer.concat(chunks)));
    stream.on('error', reject);
  });
}
