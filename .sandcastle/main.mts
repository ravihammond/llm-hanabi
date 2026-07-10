import { execFileSync } from 'node:child_process';
import { resolve as resolvePath } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

import {
  codex,
  createSandbox,
  Output,
  run,
  type Sandbox,
  type SandboxRunResult,
} from '@ai-hero/sandcastle';
import {
  Command,
  CommanderError,
  InvalidArgumentError,
} from '@commander-js/extra-typings';

import { dockerCompose } from './docker-compose.ts';
import {
  fetchIssueTitle,
  fetchReadyIssues,
  filterByParent,
  formatEligibleIssues,
} from './issues.mts';
import { planSchema, type PlannedIssue } from './plan-output.mts';

const PROJECT_NAME = 'sandcastle-llm-hanabi-main';
const WORKER_PROJECT_PREFIX = 'sandcastle-llm-hanabi-worker';
const SANDCASTLE_IMAGE_NAME = 'sandcastle:llm-hanabi';
const SANDCASTLE_DOCKERFILE = '.sandcastle/Dockerfile';
const SANDCASTLE_AGENT_START = '.sandcastle/sandcastle-agent-start';
const SANDCASTLE_DOCKER_SOCKET_SHIM = '.sandcastle/docker-socket-shim.mjs';
const DOCKER_SHIM_SOCKET = '/run/sandcastle/docker.sock';
const HOST_DOCKER_SOCKET_GROUP = 991;
const COMPLETE = 'COMPLETE';
const IMAGE_READY_CHECK = [
  'test -x /usr/local/bin/sandcastle-agent-start',
  'test -f /usr/local/lib/sandcastle-docker-socket-shim.mjs',
  'cmp -s /usr/local/bin/sandcastle-agent-start /tmp/sandcastle-agent-start',
  'cmp -s /usr/local/lib/sandcastle-docker-socket-shim.mjs /tmp/docker-socket-shim.mjs',
].join(' && ');

interface Options {
  readonly stdout: boolean;
  readonly iterations?: number;
  readonly issue?: number;
  readonly prd?: number;
  readonly parallelWorkers: number;
}

interface CompletedIssue {
  readonly issue: PlannedIssue;
  readonly commits: SandboxRunResult['commits'];
}

function positiveInteger(value: string): number {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed) || parsed < 1) {
    throw new InvalidArgumentError('Expected a positive integer.');
  }
  return parsed;
}

function parseOptions(): Options {
  const command = new Command()
    .name('sandcastle')
    .description('Configure and launch a Sandcastle agent run.')
    .option('--stdout', 'Stream sandbox logs live to stdout.', false)
    .option(
      '--iterations <count>',
      'Override the maximum number of plan/implement/review/merge cycles.',
      positiveInteger,
    )
    .option(
      '--issue <number>',
      'Run one specific GitHub issue and bypass planner selection.',
      positiveInteger,
    )
    .option(
      '--prd <number>',
      'Restrict planner selection to issues whose parent is this PRD issue.',
      positiveInteger,
    )
    .option(
      '--parallel-workers <count>',
      'Maximum number of issue implement/review pipelines to run at once.',
      positiveInteger,
      1,
    )
    .exitOverride()
    .parse(process.argv.slice(2), { from: 'user' });

  return command.opts();
}

function readGithubToken(): string {
  const tokenFromEnv = process.env.GH_TOKEN?.trim();
  if (tokenFromEnv) {
    return tokenFromEnv;
  }

  try {
    return execFileSync('gh', ['auth', 'token'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
    }).trim();
  } catch {
    throw new Error(
      'Could not get a GitHub token. Run `gh auth login`, or set GH_TOKEN before running Sandcastle.',
    );
  }
}

function loggingOptions(options: Options) {
  if (!options.stdout) {
    return undefined;
  }

  return { type: 'stdout' } as const;
}

function codexAgent() {
  return codex('gpt-5.6-sol', {
    effort: 'medium',
    env: { CODEX_HOME: '/home/agent/.codex' },
  });
}

function promptPath(filename: string): string {
  return fileURLToPath(new URL(filename, import.meta.url));
}

function workerProjectName(workerIndex: number): string {
  return `${WORKER_PROJECT_PREFIX}-${workerIndex}`;
}

function sandcastleImageIsReady(): boolean {
  try {
    execFileSync(
      'docker',
      [
        'run',
        '--rm',
        '-v',
        `${resolvePath(SANDCASTLE_AGENT_START)}:/tmp/sandcastle-agent-start:ro`,
        '-v',
        `${resolvePath(SANDCASTLE_DOCKER_SOCKET_SHIM)}:/tmp/docker-socket-shim.mjs:ro`,
        '--entrypoint',
        'sh',
        SANDCASTLE_IMAGE_NAME,
        '-c',
        IMAGE_READY_CHECK,
      ],
      { stdio: 'ignore' },
    );
    return true;
  } catch {
    return false;
  }
}

function ensureSandcastleImage(): void {
  if (sandcastleImageIsReady()) {
    return;
  }

  execFileSync(
    'sandcastle',
    [
      'docker',
      'build-image',
      '--image-name',
      SANDCASTLE_IMAGE_NAME,
      '--dockerfile',
      SANDCASTLE_DOCKERFILE,
    ],
    { stdio: 'inherit' },
  );
}

function sandbox(workerIndex?: number) {
  const githubToken = readGithubToken();
  const projectName =
    workerIndex === undefined ? PROJECT_NAME : workerProjectName(workerIndex);
  const containerName = `${projectName}-agent`;
  const dockerEnv = {
    COMPOSE_PROJECT_NAME: projectName,
    DOCKER_HOST: `unix://${DOCKER_SHIM_SOCKET}`,
    SANDCASTLE_AGENT_CONTAINER_NAME: containerName,
  };

  return dockerCompose({
    projectName,
    containerName,
    mountWorktreeAtHostPath: true,
    submodules: 'recursive',
    groups: [HOST_DOCKER_SOCKET_GROUP],
    env: { GH_TOKEN: githubToken, ...dockerEnv },
    mounts: [
      {
        hostPath: '~/.codex/auth.json',
        sandboxPath: '/home/agent/.codex/auth.json',
        readonly: true,
      },
      {
        hostPath: '~/.agents',
        sandboxPath: '/home/agent/.agents',
        readonly: true,
      },
    ],
  });
}

function installHooks() {
  return {
    sandbox: {
      onSandboxReady: [
        { command: 'npm ci', timeoutMs: 180_000 },
        { command: 'uv sync --locked', timeoutMs: 300_000 },
      ],
    },
  };
}

async function planIssues(options: Options): Promise<readonly PlannedIssue[]> {
  if (options.issue !== undefined) {
    return [
      {
        number: options.issue,
        title: fetchIssueTitle(options.issue),
        branch: `sandcastle/issue-${options.issue}`,
      },
    ];
  }

  let eligibleIssues = fetchReadyIssues();
  if (options.prd !== undefined) {
    eligibleIssues = filterByParent(eligibleIssues, options.prd);
  }

  if (eligibleIssues.length === 0) {
    return [];
  }

  let prdContext = '';
  if (options.prd !== undefined) {
    prdContext = `These candidates are the implementation children of PRD #${options.prd}.`;
  }

  const plan = await run({
    name: 'planner',
    sandbox: sandbox(),
    agent: codexAgent(),
    promptFile: promptPath('plan-prompt.md'),
    promptArgs: {
      PRD_CONTEXT: prdContext,
      ELIGIBLE_ISSUES: formatEligibleIssues(eligibleIssues),
    },
    maxIterations: 1,
    logging: loggingOptions(options),
    completionSignal: COMPLETE,
    output: Output.object({ tag: 'plan', schema: planSchema }),
  });

  return plan.output.issues;
}

async function implementAndReviewIssue(
  issue: PlannedIssue,
  options: Options,
  baseBranch: string,
  workerIndex: number,
): Promise<CompletedIssue | undefined> {
  let issueSandbox: Sandbox | undefined;

  try {
    issueSandbox = await createSandbox({
      branch: issue.branch,
      baseBranch,
      sandbox: sandbox(workerIndex),
      hooks: installHooks(),
    });

    const implement = await issueSandbox.run({
      name: 'implement',
      agent: codexAgent(),
      promptArgs: {
        ISSUE_NUMBER: String(issue.number),
        ISSUE_TITLE: issue.title,
        BRANCH: issue.branch,
        BASE_BRANCH: baseBranch,
      },
      promptFile: promptPath('implement-prompt.md'),
      maxIterations: 1,
      logging: loggingOptions(options),
      completionSignal: COMPLETE,
    });

    const commits = [...(implement.commits ?? [])];
    if (commits.length === 0) {
      return undefined;
    }

    const review = await issueSandbox.run({
      name: 'review',
      agent: codexAgent(),
      promptArgs: {
        ISSUE_NUMBER: String(issue.number),
        BRANCH: issue.branch,
        BASE_BRANCH: baseBranch,
      },
      promptFile: promptPath('review-prompt.md'),
      maxIterations: 1,
      logging: loggingOptions(options),
      completionSignal: COMPLETE,
    });

    return {
      issue,
      commits: [...commits, ...(review.commits ?? [])],
    };
  } finally {
    await issueSandbox?.close();
  }
}

async function implementAndReview(
  issues: readonly PlannedIssue[],
  options: Options,
): Promise<readonly CompletedIssue[]> {
  const baseBranch = execFileSync('git', ['rev-parse', '--abbrev-ref', 'HEAD'], {
    encoding: 'utf8',
  }).trim();
  const results: Array<CompletedIssue | undefined> = new Array(issues.length);
  let nextIssueIndex = 0;

  const workerCount = Math.min(options.parallelWorkers, issues.length);
  const workers = Array.from({ length: workerCount }, async (_, index) => {
    const workerIndex = index + 1;
    while (true) {
      const issueIndex = nextIssueIndex;
      nextIssueIndex += 1;
      const issue = issues[issueIndex];
      if (issue === undefined) {
        return;
      }

      try {
        results[issueIndex] = await implementAndReviewIssue(
          issue,
          options,
          baseBranch,
          workerIndex,
        );
      } catch (error) {
        console.error(`Issue #${issue.number} failed: ${error}`);
      }
    }
  });

  await Promise.all(workers);
  return results.filter(
    (result): result is CompletedIssue => result !== undefined,
  );
}

async function mergeIssues(
  completed: readonly CompletedIssue[],
  options: Options,
): Promise<void> {
  if (completed.length === 0) {
    return;
  }

  await run({
    name: 'merge',
    sandbox: sandbox(),
    agent: codexAgent(),
    hooks: installHooks(),
    promptArgs: {
      BRANCHES: completed.map((entry) => `- ${entry.issue.branch}`).join('\n'),
      ISSUES: completed
        .map((entry) => `- #${entry.issue.number}: ${entry.issue.title}`)
        .join('\n'),
    },
    promptFile: promptPath('merge-prompt.md'),
    branchStrategy: { type: 'merge-to-head' },
    maxIterations: 5,
    logging: loggingOptions(options),
    completionSignal: COMPLETE,
  });
}

async function main() {
  await ensureSandcastleImage();

  const options = parseOptions();
  const cycleLimit =
    options.issue === undefined ? (options.iterations ?? 1) : 1;

  for (let cycle = 1; cycle <= cycleLimit; cycle += 1) {
    const issues = await planIssues(options);
    if (issues.length === 0) {
      break;
    }

    const completed = await implementAndReview(issues, options);
    await mergeIssues(completed, options);
  }
}

if (import.meta.main) {
  try {
    await main();
  } catch (error) {
    if (error instanceof CommanderError) {
      process.exit(error.exitCode);
    }
    throw error;
  }
}
