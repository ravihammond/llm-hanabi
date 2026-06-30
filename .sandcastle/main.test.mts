import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

import {
  buildDockerCapableSandbox,
  DOCKER_CAPABLE_DOCKER_HOST,
  DOCKER_CAPABLE_IMAGE_NAME,
  DOCKER_CAPABLE_WORKTREE_PATH,
  DIND_CACHE_VOLUME_NAME,
  DIND_SIDECAR_CONTAINER_NAME,
  ensureDockerImageBuilt,
  extractParentIssue,
  filterByParent,
  parseCliOptions,
  parsePlan,
  PLANNER_AGENT,
  resetDockerCapableSandcastle,
  runCycle,
  runCycles,
  smokePromptForMode,
  startDindSidecar,
  WORKER_AGENT,
} from './main.mts';

/**
 * Builds a fake `run` that dispatches on the run's `name`, recording every call
 * and returning caller-supplied results. Lets us drive the cycle's full sequence
 * without Docker.
 */
function makeFakeRun(results: Record<string, unknown>) {
  const calls: any[] = [];
  const fn = async (options: any) => {
    calls.push(options);
    return results[options.name] ?? {stdout: '', commits: [], iterations: []};
  };
  return {fn, calls};
}

/** Builds the planner's `<plan>` stdout for the given issues (Matt's schema). */
function plan(...issues: {number: number; title: string; branch?: string}[]) {
  return `<plan>${JSON.stringify({issues})}</plan>`;
}

/** A one-issue plan used by most cycle tests. */
const PLAN_ONE = plan({
  number: 7,
  title: 'Fix auth',
  branch: 'sandcastle/issue-7',
});

/** One agent-ready issue, injected so planner-path tests never hit real `gh`. */
const READY_ISSUES = [{number: 7, title: 'Fix auth', body: ''}];

/** A completed implement result (has commits, so it gets reviewed and merged). */
const IMPLEMENT_DONE = {stdout: '', commits: [{sha: 'abc'}], iterations: []};

test('ensureDockerImageBuilt does not build when the image exists', () => {
  const calls: string[][] = [];

  ensureDockerImageBuilt(
    undefined,
    (command, args) => {
      calls.push([command, ...args]);
      return 'sha256:existing';
    },
    () => {},
  );

  assert.deepEqual(calls, [
    [
      'docker',
      'image',
      'inspect',
      'sandcastle:llm-hanabi',
      '--format',
      '{{.Id}}',
    ],
  ]);
});

test('ensureDockerImageBuilt builds when Docker reports the image is absent', () => {
  const calls: string[][] = [];
  const logs: string[] = [];

  ensureDockerImageBuilt(
    undefined,
    (command, args) => {
      calls.push([command, ...args]);
      if (command === 'docker') {
        const error = new Error('Command failed: docker image inspect');
        (error as Error & {stderr: Buffer}).stderr = Buffer.from(
          'Error: No such image: sandcastle:llm-hanabi',
        );
        throw error;
      }
      return '';
    },
    (message) => logs.push(message),
  );

  assert.deepEqual(calls, [
    [
      'docker',
      'image',
      'inspect',
      'sandcastle:llm-hanabi',
      '--format',
      '{{.Id}}',
    ],
    [
      'npx',
      'sandcastle',
      'docker',
      'build-image',
      '--image-name',
      'sandcastle:llm-hanabi',
      '--dockerfile',
      '.sandcastle/Dockerfile',
    ],
  ]);
  assert.deepEqual(logs, [
    'Docker image sandcastle:llm-hanabi is missing; building it now...',
  ]);
});

test('ensureDockerImageBuilt does not build when Docker inspection fails for another reason', () => {
  const calls: string[][] = [];

  assert.throws(
    () =>
      ensureDockerImageBuilt(
        undefined,
        (command, args) => {
          calls.push([command, ...args]);
          const error = new Error('Command failed: docker image inspect');
          (error as Error & {stderr: Buffer}).stderr = Buffer.from(
            'permission denied while trying to connect to the Docker daemon socket',
          );
          throw error;
        },
        () => {},
      ),
    /Could not inspect Docker image sandcastle:llm-hanabi/,
  );

  assert.deepEqual(calls, [
    [
      'docker',
      'image',
      'inspect',
      'sandcastle:llm-hanabi',
      '--format',
      '{{.Id}}',
    ],
  ]);
});

test('ensureDockerImageBuilt builds the Docker-capable image from its Dockerfile', () => {
  const calls: string[][] = [];
  const logs: string[] = [];

  ensureDockerImageBuilt(
    {
      imageName: DOCKER_CAPABLE_IMAGE_NAME,
      dockerfile: '.sandcastle/Dockerfile.docker',
      baseImage: {imageName: 'sandcastle:llm-hanabi'},
    },
    (command, args) => {
      calls.push([command, ...args]);
      if (command === 'docker' && args[2] === DOCKER_CAPABLE_IMAGE_NAME) {
        const error = new Error('Command failed: docker image inspect');
        (error as Error & {stderr: Buffer}).stderr = Buffer.from(
          `Error: No such image: ${DOCKER_CAPABLE_IMAGE_NAME}`,
        );
        throw error;
      }
      return 'sha256:existing';
    },
    (message) => logs.push(message),
  );

  assert.deepEqual(calls, [
    [
      'docker',
      'image',
      'inspect',
      'sandcastle:llm-hanabi',
      '--format',
      '{{.Id}}',
    ],
    [
      'docker',
      'image',
      'inspect',
      DOCKER_CAPABLE_IMAGE_NAME,
      '--format',
      '{{.Id}}',
    ],
    [
      'npx',
      'sandcastle',
      'docker',
      'build-image',
      '--image-name',
      DOCKER_CAPABLE_IMAGE_NAME,
      '--dockerfile',
      '.sandcastle/Dockerfile.docker',
    ],
  ]);
  assert.deepEqual(logs, [
    `Docker image ${DOCKER_CAPABLE_IMAGE_NAME} is missing; building it now...`,
  ]);
});

test('defaults to a non-smoke, non-stdout run with no iteration cap when no flags are given', () => {
  const options = parseCliOptions([]);
  assert.deepEqual(options, {docker: false, smoke: false, stdout: false});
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

test('--issue reads a forced issue number', () => {
  assert.equal(parseCliOptions(['--issue', '37']).issue, 37);
});

test('--prd reads a PRD/parent issue number', () => {
  assert.equal(parseCliOptions(['--prd', '50']).prd, 50);
});

test('--prd rejects a non-positive value', () => {
  assert.throws(() => parseCliOptions(['--prd', '0']));
});

test('--iterations rejects a non-numeric value', () => {
  assert.throws(() => parseCliOptions(['--iterations', 'abc']));
});

test('--iterations rejects a non-positive value', () => {
  assert.throws(() => parseCliOptions(['--iterations', '0']));
});

test('flags combine into one options object', () => {
  const options = parseCliOptions(['--smoke', '--stdout', '--iterations', '4']);
  assert.deepEqual(options, {
    docker: false,
    smoke: true,
    stdout: true,
    iterations: 4,
  });
});

test('--docker enables Docker-capable mode and composes with existing flags', () => {
  const options = parseCliOptions([
    '--docker',
    '--smoke',
    '--stdout',
    '--iterations',
    '2',
    '--issue',
    '86',
    '--prd',
    '84',
  ]);

  assert.deepEqual(options, {
    docker: true,
    smoke: true,
    stdout: true,
    iterations: 2,
    issue: 86,
    prd: 84,
  });
});

test('docker-reset command parses as a reset-only invocation', () => {
  assert.deepEqual(parseCliOptions(['docker-reset']), {
    docker: false,
    smoke: false,
    stdout: false,
    dockerReset: true,
  });
});

test('Docker-capable smoke mode uses the Docker smoke prompt', () => {
  assert.equal(
    smokePromptForMode('docker-capable'),
    './.sandcastle/prompt.docker-smoke.md',
  );
  assert.equal(smokePromptForMode('standard'), './.sandcastle/prompt.smoke.md');
});

test('Docker-capable smoke prompt verifies nested Compose parity', () => {
  const prompt = readFileSync(
    new URL('./prompt.docker-smoke.md', import.meta.url),
    'utf8',
  );

  assert.match(prompt, /test "\$\(pwd\)" = "\/home\/agent\/workspace"/);
  assert.match(prompt, /DOCKER_HOST/);
  assert.match(prompt, /source=\/home\/agent\/workspace/);
  assert.match(
    prompt,
    /docker compose -f \/tmp\/sandcastle-docker-smoke\/compose\.yml up -d/,
  );
  assert.match(
    prompt,
    /docker compose -f \/tmp\/sandcastle-docker-smoke\/compose\.yml logs/,
  );
  assert.match(prompt, /curl -fsS http:\/\/localhost:/);
});

test('extractParentIssue reads the number under the ## Parent section', () => {
  const body = '## Parent\n\n#50\n\n## What to build\n\nDo a thing.';
  assert.equal(extractParentIssue(body), 50);
});

test('extractParentIssue ignores issue refs outside the ## Parent section', () => {
  // A slice that lists sibling blockers must not be read as their child.
  const body = '## Parent\n\n#50\n\n## Blocked by\n\n- #51\n- #52\n';
  assert.equal(extractParentIssue(body), 50);
});

test('extractParentIssue returns undefined when there is no ## Parent section', () => {
  const body = '## What to build\n\nA standalone issue.\n\n## Blocked by\n\n- #51';
  assert.equal(extractParentIssue(body), undefined);
});

test('filterByParent keeps only issues whose parent is the PRD', () => {
  const issues = [
    {number: 51, title: 'child of 50', body: '## Parent\n\n#50'},
    {number: 99, title: 'child of 7', body: '## Parent\n\n#7'},
    {number: 60, title: 'no parent', body: '## What to build\n\nstandalone'},
  ];
  assert.deepEqual(
    filterByParent(issues, 50).map((issue) => issue.number),
    [51],
  );
});

test('parsePlan extracts an array of issues from a <plan> block', () => {
  const stdout = plan(
    {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
    {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
  );
  assert.deepEqual(parsePlan(stdout), [
    {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
    {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
  ]);
});

test('parsePlan ignores prose surrounding the <plan> block', () => {
  const stdout = `I analyzed the backlog.\n${plan({
    number: 12,
    title: 'X',
    branch: 'sandcastle/issue-12',
  })}\nCOMPLETE`;
  assert.deepEqual(parsePlan(stdout), [
    {number: 12, title: 'X', branch: 'sandcastle/issue-12'},
  ]);
});

test('parsePlan defaults the branch to sandcastle/issue-N when absent', () => {
  assert.deepEqual(parsePlan(plan({number: 9, title: 'Y'})), [
    {number: 9, title: 'Y', branch: 'sandcastle/issue-9'},
  ]);
});

test('parsePlan defaults a missing title to an empty string', () => {
  const stdout = '<plan>{"issues":[{"number":3}]}</plan>';
  assert.deepEqual(parsePlan(stdout), [
    {number: 3, title: '', branch: 'sandcastle/issue-3'},
  ]);
});

test('parsePlan skips entries without a numeric number', () => {
  const stdout =
    '<plan>{"issues":[{"title":"no number"},{"number":5,"title":"ok"}]}</plan>';
  assert.deepEqual(parsePlan(stdout), [
    {number: 5, title: 'ok', branch: 'sandcastle/issue-5'},
  ]);
});

test('parsePlan returns an empty array for an empty issues list', () => {
  assert.deepEqual(parsePlan('<plan>{"issues":[]}</plan>'), []);
});

test('parsePlan returns an empty array when there is no <plan> block', () => {
  assert.deepEqual(parsePlan('No unblocked issues. COMPLETE'), []);
});

test('parsePlan returns an empty array for malformed JSON', () => {
  assert.deepEqual(parsePlan('<plan>{not json}</plan>'), []);
});

test('parsePlan returns an empty array when the issues key is missing', () => {
  assert.deepEqual(parsePlan('<plan>{"number":7}</plan>'), []);
});

test('runCycle returns 0 and runs only the planner when the planner picks no issue', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: 'No unblocked issues. COMPLETE', commits: [], iterations: []},
  });

  const planned = await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
  });

  assert.equal(planned, 0);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner'],
  );
});

test('runCycle skips the planner when forced issues are supplied', async () => {
  const {fn, calls} = makeFakeRun({implement: IMPLEMENT_DONE});

  const planned = await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    forcedIssues: [
      {number: 37, title: 'Seeded layout', branch: 'sandcastle/issue-37'},
    ],
    run: fn as never,
  });

  assert.equal(planned, 1);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['implement', 'review', 'merge'],
  );
  assert.deepEqual(calls[0].promptArgs, {
    ISSUE_NUMBER: '37',
    ISSUE_TITLE: 'Seeded layout',
    BRANCH: 'sandcastle/issue-37',
    BASE_BRANCH: 'hgroup-ravi',
  });
});

test('runCycle hands the planner only issues whose parent is the PRD', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: '<plan>{"issues":[]}</plan>', commits: [], iterations: []},
  });

  await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    prd: 50,
    fetchIssues: () => [
      {number: 51, title: 'child of 50', body: '## Parent\n\n#50'},
      {number: 52, title: 'also child of 50', body: '## Parent\n\n#50'},
      {number: 99, title: 'child of 7', body: '## Parent\n\n#7'},
    ],
    run: fn as never,
  });

  const planner = calls.find((c) => c.name === 'planner');
  assert.match(planner.promptArgs.ELIGIBLE_ISSUES, /#51/);
  assert.match(planner.promptArgs.ELIGIBLE_ISSUES, /#52/);
  assert.doesNotMatch(planner.promptArgs.ELIGIBLE_ISSUES, /#99/);
  assert.match(planner.promptArgs.PRD_CONTEXT, /#50/);
});

test('runCycle returns 0 without running the planner when no issue matches the PRD', async () => {
  const {fn, calls} = makeFakeRun({});

  const planned = await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    prd: 50,
    fetchIssues: () => [{number: 99, title: 'child of 7', body: '## Parent\n\n#7'}],
    run: fn as never,
  });

  assert.equal(planned, 0);
  assert.deepEqual(calls, []); // planner never ran
});

test('runCycle does not review or merge an issue whose implement produced no commits', async () => {
  // Matt's gate: review runs only when implement committed; an issue with no
  // commits is not reviewed and is not part of the merge set.
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    implement: {stdout: '', commits: [], iterations: []},
  });

  const planned = await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
  });

  assert.equal(planned, 1); // an issue was planned and attempted
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'implement'], // no review, no merge
  );
});

test('runCycle runs the full plan→implement→review→merge flow for a completed issue', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [{sha: 'def'}], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: [], completionSignal: 'COMPLETE'},
  });

  const planned = await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
  });

  assert.equal(planned, 1);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'implement', 'review', 'merge'],
  );

  const implement = calls.find((c) => c.name === 'implement');
  const review = calls.find((c) => c.name === 'review');
  const merge = calls.find((c) => c.name === 'merge');

  // Implement and review pin the same deterministic branch worktree.
  assert.deepEqual(implement.branchStrategy, {
    type: 'branch',
    branch: 'sandcastle/issue-7',
  });
  assert.deepEqual(review.branchStrategy, {
    type: 'branch',
    branch: 'sandcastle/issue-7',
  });

  // Issue context threaded to implement (all four args).
  assert.deepEqual(implement.promptArgs, {
    ISSUE_NUMBER: '7',
    ISSUE_TITLE: 'Fix auth',
    BRANCH: 'sandcastle/issue-7',
    BASE_BRANCH: 'hgroup-ravi',
  });

  // The merged review prompt references number/branch/base but not the title.
  assert.deepEqual(review.promptArgs, {
    ISSUE_NUMBER: '7',
    BRANCH: 'sandcastle/issue-7',
    BASE_BRANCH: 'hgroup-ravi',
  });

  // The single merge agent runs in a merge-to-head worktree and receives the
  // completed branch and issue as Matt-style lists.
  assert.deepEqual(merge.branchStrategy, {type: 'merge-to-head'});
  assert.deepEqual(merge.promptArgs, {
    BRANCHES: '- sandcastle/issue-7',
    ISSUES: '- #7: Fix auth',
  });
});

test('runCycle uses the Docker-capable sandbox when selected', async () => {
  const {fn, calls} = makeFakeRun({implement: IMPLEMENT_DONE});

  await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    forcedIssues: [
      {number: 86, title: 'Docker-capable Sandcastle', branch: 'sandcastle/issue-86'},
    ],
    sandboxMode: 'docker-capable',
    run: fn as never,
  });

  assert.equal(calls[0].sandbox.name, 'docker-capable');
  assert.equal(calls[0].sandbox.env.GH_TOKEN, 't');
  assert.equal(calls[0].sandbox.env.DOCKER_HOST, DOCKER_CAPABLE_DOCKER_HOST);
  assert.equal(calls[0].sandbox.env.UV_PROJECT_ENVIRONMENT, undefined);
  assert.equal(calls[0].sandbox.env.UV_CACHE_DIR, undefined);
  assert.equal(calls[0].sandbox.imageName, DOCKER_CAPABLE_IMAGE_NAME);
});

test('worker sandboxes do not force image-owned uv cache or project environments', async () => {
  const {fn, calls} = makeFakeRun({implement: IMPLEMENT_DONE});

  await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    forcedIssues: [
      {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
    ],
    run: fn as never,
  });

  const implement = calls.find((call) => call.name === 'implement');
  assert.equal(implement.sandbox.env.UV_PROJECT_ENVIRONMENT, undefined);
  assert.equal(implement.sandbox.env.UV_CACHE_DIR, undefined);
  assert.equal(
    implement.hooks.sandbox.onSandboxReady[2].command,
    'uv sync --locked --no-cache',
  );
});

test('Sandcastle Dockerfile does not prewarm or pin uv cache paths', () => {
  const dockerfile = readFileSync('.sandcastle/Dockerfile', 'utf8');

  assert.doesNotMatch(dockerfile, /UV_PROJECT_ENVIRONMENT/);
  assert.doesNotMatch(dockerfile, /UV_CACHE_DIR/);
  assert.doesNotMatch(dockerfile, /uv sync --locked --no-install-project/);
});

test('Docker-capable provider starts and cleans up the DinD sidecar', async () => {
  const hostCalls: string[][] = [];
  const providerCreates: any[] = [];
  const handleCloses: string[] = [];
  const exec = (command: string, args: string[]) => {
    hostCalls.push([command, ...args]);
    if (args[0] === 'ps') {
      return '';
    }
    return 'ok';
  };
  const provider = buildDockerCapableSandbox(
    't',
    exec as never,
    (options: any) => {
      assert.equal(options.imageName, DOCKER_CAPABLE_IMAGE_NAME);
      assert.equal(options.network, `container:${DIND_SIDECAR_CONTAINER_NAME}`);
      assert.equal(options.env.DOCKER_HOST, DOCKER_CAPABLE_DOCKER_HOST);
      assert.equal(
        options.mounts.some((mount: any) => mount.hostPath === '~/.skills'),
        false,
      );
      return {
        tag: 'bind-mount',
        name: 'docker',
        env: options.env,
        sandboxHomedir: '/home/agent',
        create: async (createOptions: any) => {
          providerCreates.push(createOptions);
          return {
            worktreePath: '/home/agent/workspace',
            exec: async () => ({stdout: '', stderr: '', exitCode: 0}),
            copyFileIn: async () => {},
            copyFileOut: async () => {},
            close: async () => {
              handleCloses.push('agent');
            },
          };
        },
      };
    },
  ) as any;

  const handle = await provider.create({
    worktreePath: '/tmp/sandcastle-worktree',
    hostRepoPath: '/repo',
    mounts: [],
    env: {},
  });

  assert.equal(providerCreates.length, 1);
  assert.deepEqual(hostCalls[0], [
    'docker',
    'ps',
    '-a',
    '--filter',
    `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
    '--format',
    '{{.Names}}\t{{.State}}',
  ]);
  assert.deepEqual(hostCalls[1], [
    'docker',
    'run',
    '-d',
    '--privileged',
    '--name',
    DIND_SIDECAR_CONTAINER_NAME,
    '--mount',
    `type=volume,source=${DIND_CACHE_VOLUME_NAME},target=/var/lib/docker`,
    '--mount',
    'type=bind,source=/tmp/sandcastle-worktree,target=/home/agent/workspace',
    'docker:dind',
    'dockerd',
    `--host=${DOCKER_CAPABLE_DOCKER_HOST}`,
    '--tls=false',
  ]);
  assert.equal(
    hostCalls[1].some((arg) => arg === '-p' || arg === '--publish'),
    false,
  );
  assert.equal(
    hostCalls[1].some((arg) => /2375:2375/.test(arg)),
    false,
  );
  assert.ok(
    hostCalls.some(
      (call) =>
        call[0] === 'docker' &&
        call[1] === 'exec' &&
        call.at(-1) === `test -d ${DOCKER_CAPABLE_WORKTREE_PATH}`,
    ),
  );

  await handle.close();

  assert.deepEqual(handleCloses, ['agent']);
  assert.deepEqual(hostCalls.at(-1), [
    'docker',
    'rm',
    '-f',
    DIND_SIDECAR_CONTAINER_NAME,
  ]);
});

test('Docker-capable provider rejects an agent worktree path mismatch', async () => {
  const hostCalls: string[][] = [];
  const handleCloses: string[] = [];
  const exec = (command: string, args: string[]) => {
    hostCalls.push([command, ...args]);
    if (args[0] === 'ps') {
      return '';
    }
    return 'ok';
  };
  const provider = buildDockerCapableSandbox(
    't',
    exec as never,
    (options: any) => ({
      tag: 'bind-mount',
      name: 'docker',
      env: options.env,
      sandboxHomedir: '/home/agent',
      create: async () => ({
        worktreePath: '/workspace',
        exec: async () => ({stdout: '', stderr: '', exitCode: 0}),
        copyFileIn: async () => {},
        copyFileOut: async () => {},
        close: async () => {
          handleCloses.push('agent');
        },
      }),
    }),
  ) as any;

  await assert.rejects(
    () =>
      provider.create({
        worktreePath: '/tmp/sandcastle-worktree',
        hostRepoPath: '/repo',
        mounts: [],
        env: {},
      }),
    /requires the agent worktree at \/home\/agent\/workspace/,
  );

  assert.deepEqual(handleCloses, ['agent']);
  assert.deepEqual(hostCalls.at(-1), [
    'docker',
    'rm',
    '-f',
    DIND_SIDECAR_CONTAINER_NAME,
  ]);
});

test('Docker-capable provider rejects explicit worktree mount mismatches before startup', async () => {
  const hostCalls: string[][] = [];
  const providerCreates: any[] = [];
  const exec = (command: string, args: string[]) => {
    hostCalls.push([command, ...args]);
    return 'ok';
  };
  const provider = buildDockerCapableSandbox(
    't',
    exec as never,
    (options: any) => ({
      tag: 'bind-mount',
      name: 'docker',
      env: options.env,
      sandboxHomedir: '/home/agent',
      create: async (createOptions: any) => {
        providerCreates.push(createOptions);
        return {
          worktreePath: DOCKER_CAPABLE_WORKTREE_PATH,
          exec: async () => ({stdout: '', stderr: '', exitCode: 0}),
          copyFileIn: async () => {},
          copyFileOut: async () => {},
          close: async () => {},
        };
      },
    }),
  ) as any;

  await assert.rejects(
    () =>
      provider.create({
        worktreePath: '/tmp/sandcastle-worktree',
        hostRepoPath: '/repo',
        mounts: [
          {
            hostPath: '/tmp/sandcastle-worktree',
            sandboxPath: '/workspace',
          },
        ],
        env: {},
      }),
    /requires the agent worktree at \/home\/agent\/workspace/,
  );

  assert.deepEqual(hostCalls, []);
  assert.deepEqual(providerCreates, []);
});

test('Docker-capable reset refuses to remove a running sidecar', () => {
  const hostCalls: string[][] = [];

  assert.throws(
    () =>
      resetDockerCapableSandcastle((command, args) => {
        hostCalls.push([command, ...args]);
        if (args[0] === 'ps') {
          return `${DIND_SIDECAR_CONTAINER_NAME}\trunning`;
        }
        return '';
      }),
    /Cannot reset Docker-capable Sandcastle while sidecar sandcastle-llm-hanabi-dind is running/,
  );

  assert.deepEqual(hostCalls, [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
  ]);
});

test('Docker-capable reset removes only an exited sidecar and the cache volume', () => {
  const hostCalls: string[][] = [];

  resetDockerCapableSandcastle((command, args) => {
    hostCalls.push([command, ...args]);
    if (args[0] === 'ps') {
      return `${DIND_SIDECAR_CONTAINER_NAME}\texited`;
    }
    if (args[0] === 'volume' && args[1] === 'ls') {
      return `${DIND_CACHE_VOLUME_NAME}\n`;
    }
    return '';
  });

  assert.deepEqual(hostCalls, [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
    ['docker', 'volume', 'ls', '--format', '{{.Name}}'],
    ['docker', 'rm', DIND_SIDECAR_CONTAINER_NAME],
    ['docker', 'volume', 'rm', DIND_CACHE_VOLUME_NAME],
  ]);
  assert.equal(
    hostCalls.some((call) => call.includes('prune') || call.includes('-f')),
    false,
  );
});

test('Docker-capable reset skips removals when no sidecar or cache volume exists', () => {
  const hostCalls: string[][] = [];

  resetDockerCapableSandcastle((command, args) => {
    hostCalls.push([command, ...args]);
    return '';
  });

  assert.deepEqual(hostCalls, [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
    ['docker', 'volume', 'ls', '--format', '{{.Name}}'],
  ]);
});

test('Docker-capable reset removes a stopped sidecar state as stale', () => {
  const hostCalls: string[][] = [];

  resetDockerCapableSandcastle((command, args) => {
    hostCalls.push([command, ...args]);
    if (args[0] === 'ps') {
      return `${DIND_SIDECAR_CONTAINER_NAME}\tstopped`;
    }
    if (args[0] === 'volume' && args[1] === 'ls') {
      return `${DIND_CACHE_VOLUME_NAME}\n`;
    }
    return '';
  });

  assert.deepEqual(hostCalls, [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
    ['docker', 'volume', 'ls', '--format', '{{.Name}}'],
    ['docker', 'rm', DIND_SIDECAR_CONTAINER_NAME],
    ['docker', 'volume', 'rm', DIND_CACHE_VOLUME_NAME],
  ]);
});

test('Docker-capable startup refuses a running sidecar without tearing it down', () => {
  const hostCalls: string[][] = [];

  assert.throws(
    () =>
      startDindSidecar('/tmp/sandcastle-worktree', (command, args) => {
        hostCalls.push([command, ...args]);
        if (args[0] === 'ps') {
          return `${DIND_SIDECAR_CONTAINER_NAME}\trunning`;
        }
        return '';
      }),
    /sidecar sandcastle-llm-hanabi-dind is already running/,
  );

  assert.deepEqual(hostCalls, [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
  ]);
});

test('Docker-capable startup removes an exited stale sidecar before starting', () => {
  const hostCalls: string[][] = [];

  startDindSidecar('/tmp/sandcastle-worktree', (command, args) => {
    hostCalls.push([command, ...args]);
    if (args[0] === 'ps') {
      return `${DIND_SIDECAR_CONTAINER_NAME}\texited`;
    }
    return 'ok';
  });

  assert.deepEqual(hostCalls.slice(0, 3), [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
    ['docker', 'rm', DIND_SIDECAR_CONTAINER_NAME],
    [
      'docker',
      'run',
      '-d',
      '--privileged',
      '--name',
      DIND_SIDECAR_CONTAINER_NAME,
      '--mount',
      `type=volume,source=${DIND_CACHE_VOLUME_NAME},target=/var/lib/docker`,
      '--mount',
      'type=bind,source=/tmp/sandcastle-worktree,target=/home/agent/workspace',
      'docker:dind',
      'dockerd',
      `--host=${DOCKER_CAPABLE_DOCKER_HOST}`,
      '--tls=false',
    ],
  ]);
});

test('Docker-capable startup removes a stopped stale sidecar before starting', () => {
  const hostCalls: string[][] = [];

  startDindSidecar('/tmp/sandcastle-worktree', (command, args) => {
    hostCalls.push([command, ...args]);
    if (args[0] === 'ps') {
      return `${DIND_SIDECAR_CONTAINER_NAME}\tstopped`;
    }
    return 'ok';
  });

  assert.deepEqual(hostCalls.slice(0, 3), [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
    ['docker', 'rm', DIND_SIDECAR_CONTAINER_NAME],
    [
      'docker',
      'run',
      '-d',
      '--privileged',
      '--name',
      DIND_SIDECAR_CONTAINER_NAME,
      '--mount',
      `type=volume,source=${DIND_CACHE_VOLUME_NAME},target=/var/lib/docker`,
      '--mount',
      'type=bind,source=/tmp/sandcastle-worktree,target=/home/agent/workspace',
      'docker:dind',
      'dockerd',
      `--host=${DOCKER_CAPABLE_DOCKER_HOST}`,
      '--tls=false',
    ],
  ]);
});

test('Docker-capable startup refuses to remove a non-stopped sidecar', () => {
  const hostCalls: string[][] = [];

  assert.throws(
    () =>
      startDindSidecar('/tmp/sandcastle-worktree', (command, args) => {
        hostCalls.push([command, ...args]);
        if (args[0] === 'ps') {
          return `${DIND_SIDECAR_CONTAINER_NAME}\tpaused`;
        }
        return '';
      }),
    /Refusing to remove Docker-capable Sandcastle sidecar sandcastle-llm-hanabi-dind in state paused/,
  );

  assert.deepEqual(hostCalls, [
    [
      'docker',
      'ps',
      '-a',
      '--filter',
      `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
      '--format',
      '{{.Names}}\t{{.State}}',
    ],
  ]);
});

test('runCycle processes multiple planned issues and merges them all in one pass', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {
      stdout: plan(
        {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
        {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
      ),
      commits: [],
      iterations: [],
    },
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: [], completionSignal: 'COMPLETE'},
  });

  const planned = await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
  });

  assert.equal(planned, 2);

  // With MAX_PARALLEL = 1 the issues run one at a time, then a single merge.
  assert.deepEqual(
    calls.map((c) => c.name),
    ['planner', 'implement', 'review', 'implement', 'review', 'merge'],
  );

  const merge = calls.find((c) => c.name === 'merge');
  assert.deepEqual(merge.promptArgs, {
    BRANCHES: '- sandcastle/issue-7\n- sandcastle/issue-8',
    ISSUES: '- #7: Fix auth\n- #8: Add cache',
  });
});

test('runCycle forces Docker-capable worker concurrency to one', async () => {
  let activeImplementRuns = 0;
  let maxActiveImplementRuns = 0;
  const run = async (options: any) => {
    if (options.name === 'implement') {
      activeImplementRuns += 1;
      maxActiveImplementRuns = Math.max(
        maxActiveImplementRuns,
        activeImplementRuns,
      );
      await new Promise((resolve) => setTimeout(resolve, 0));
      activeImplementRuns -= 1;
      return IMPLEMENT_DONE;
    }
    return {stdout: '', commits: [], iterations: []};
  };

  await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    sandboxMode: 'docker-capable',
    forcedIssues: [
      {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
    ],
    maxParallel: 2,
    run: run as never,
  });

  assert.equal(maxActiveImplementRuns, 1);
});

test('runCycle preserves standard sandbox worker concurrency overrides', async () => {
  let activeImplementRuns = 0;
  let maxActiveImplementRuns = 0;
  const run = async (options: any) => {
    if (options.name === 'implement') {
      activeImplementRuns += 1;
      maxActiveImplementRuns = Math.max(
        maxActiveImplementRuns,
        activeImplementRuns,
      );
      await new Promise((resolve) => setTimeout(resolve, 0));
      activeImplementRuns -= 1;
      return IMPLEMENT_DONE;
    }
    return {stdout: '', commits: [], iterations: []};
  };

  await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    forcedIssues: [
      {number: 7, title: 'Fix auth', branch: 'sandcastle/issue-7'},
      {number: 8, title: 'Add cache', branch: 'sandcastle/issue-8'},
    ],
    maxParallel: 2,
    run: run as never,
  });

  assert.equal(maxActiveImplementRuns, 2);
});

test('runCycle retries once when the Docker provider reports the image missing', async () => {
  const calls: any[] = [];
  let ensureCalls = 0;
  let failedOnce = false;

  const run = async (options: any) => {
    calls.push(options);
    if (!failedOnce) {
      failedOnce = true;
      throw new Error(
        "Provider 'docker' create failed: Image 'sandcastle:llm-hanabi' not found locally. Build it first with 'sandcastle docker build-image'.",
      );
    }
    return options.name === 'implement' ? IMPLEMENT_DONE : {stdout: '', commits: [], iterations: []};
  };

  const planned = await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    forcedIssues: [
      {number: 37, title: 'Seeded layout', branch: 'sandcastle/issue-37'},
    ],
    run: run as never,
    ensureImage: () => {
      ensureCalls += 1;
    },
  });

  assert.equal(planned, 1);
  assert.equal(ensureCalls, 1);
  assert.deepEqual(
    calls.map((c) => c.name),
    ['implement', 'implement', 'review', 'merge'],
  );
});

test('runCycle uses the configured planner and worker agent specs', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    implement: IMPLEMENT_DONE,
    review: {stdout: '', commits: [], iterations: []},
    merge: {stdout: '', commits: [{sha: 'mrg'}], iterations: [], completionSignal: 'COMPLETE'},
  });

  await runCycle({
    githubToken: 't',
    baseBranch: 'hgroup-ravi',
    fetchIssues: () => READY_ISSUES,
    run: fn as never,
    // Identity factory makes the chosen agent spec observable.
    makeAgent: (spec) => spec as never,
  });

  const agentFor = (name: string) => calls.find((c) => c.name === name).agent;
  assert.deepEqual(agentFor('planner'), PLANNER_AGENT);
  assert.deepEqual(PLANNER_AGENT, {model: 'gpt-5.5', effort: 'medium'});
  assert.deepEqual(agentFor('implement'), WORKER_AGENT);
  assert.deepEqual(agentFor('review'), WORKER_AGENT);
  assert.deepEqual(agentFor('merge'), WORKER_AGENT);
  assert.deepEqual(WORKER_AGENT, {model: 'gpt-5.5', effort: 'xhigh'});
});

test('runCycles stops as soon as a cycle plans no issues', async () => {
  const {fn, calls} = makeFakeRun({
    planner: {stdout: '<plan>{"issues":[]}</plan>', commits: [], iterations: []},
  });

  await runCycles(
    {
      githubToken: 't',
      baseBranch: 'hgroup-ravi',
      fetchIssues: () => READY_ISSUES,
      run: fn as never,
    },
    5,
  );

  // The empty first cycle ends the loop; the planner runs exactly once.
  assert.deepEqual(
    calls.filter((c) => c.name === 'planner').length,
    1,
  );
});

test('runCycles loops up to maxCycles while issues remain unfinished', async () => {
  // The planner keeps returning an issue that never completes (no implement
  // commits), so each cycle plans work but merges nothing. The loop must stop at
  // the maxCycles cap rather than spinning forever.
  const {fn, calls} = makeFakeRun({
    planner: {stdout: PLAN_ONE, commits: [], iterations: []},
    implement: {stdout: '', commits: [], iterations: []},
  });

  await runCycles(
    {
      githubToken: 't',
      baseBranch: 'hgroup-ravi',
      fetchIssues: () => READY_ISSUES,
      run: fn as never,
    },
    3,
  );

  assert.equal(calls.filter((c) => c.name === 'planner').length, 3);
  assert.equal(calls.filter((c) => c.name === 'merge').length, 0);
});
