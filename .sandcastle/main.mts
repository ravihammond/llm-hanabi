import { execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { resolve as resolvePath } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

import {
  codex,
  createSandbox,
  createWorktree,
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
  parentIssue,
} from './issues.mts';
import { planSchema, type PlannedIssue } from './plan-output.mts';
import {
  cleanupConsumedSubmoduleHandoffs,
  integrateSubmoduleHandoffs,
  verifyIntegratedGitlinks,
} from './submodule-integration.mts';
import {gitOutput} from './git-process.mts';
import {publishAndVerifyParent} from './parent-publication.mts';
import {acquireFilesystemLockSync} from './filesystem-lock.mts';

const PROJECT_NAME = 'sandcastle-llm-hanabi-main';
const WORKER_PROJECT_PREFIX = 'sandcastle-llm-hanabi-worker';
const SANDCASTLE_IMAGE_NAME = 'sandcastle:llm-hanabi';
const SANDCASTLE_DOCKERFILE = '.sandcastle/Dockerfile';
const SANDCASTLE_AGENT_START = '.sandcastle/sandcastle-agent-start';
const SANDCASTLE_DOCKER_SOCKET_SHIM = '.sandcastle/docker-socket-shim.mjs';
const DOCKER_SHIM_SOCKET = '/run/sandcastle/docker.sock';
const HOST_DOCKER_SOCKET_GROUP = 991;
const COMPLETE = 'COMPLETE';
const DEFAULT_MAX_REPAIR_CYCLES = 10;
const IMAGE_READY_CHECK = [
  'test -x /usr/local/bin/sandcastle-agent-start',
  'test -f /usr/local/lib/sandcastle-docker-socket-shim.mjs',
  'cmp -s /usr/local/bin/sandcastle-agent-start /tmp/sandcastle-agent-start',
  'cmp -s /usr/local/lib/sandcastle-docker-socket-shim.mjs /tmp/docker-socket-shim.mjs',
  'codex --version >/dev/null',
].join(' && ');

interface Options {
  readonly stdout: boolean;
  readonly idleTimeout: number;
  readonly iterations?: number;
  readonly maxRepairCycles: number;
  readonly issue?: number;
  readonly prd?: number;
  readonly parallelWorkers: number;
  readonly gitTimeout: number;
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
      '--idle-timeout <seconds>',
      'Agent-output idle timeout in seconds.',
      positiveInteger,
      1800,
    )
    .option(
      '--iterations <count>',
      'Override the maximum number of plan/implement/review/merge cycles.',
      positiveInteger,
    )
    .option(
      '--max-repair-cycles <count>',
      'Maximum Repair passes allowed before an issue is retained as non-convergent.',
      positiveInteger,
      DEFAULT_MAX_REPAIR_CYCLES,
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
    .option(
      '--git-timeout <seconds>',
      'Deadline for each Git, bundle, push, clone, and submodule command.',
      positiveInteger,
      300,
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

function codexAgent(effort: 'medium' | 'xhigh' = 'medium') {
  return codex('gpt-5.6-sol', {
    effort,
    env: { CODEX_HOME: '/home/agent/.codex' },
  });
}

function promptPath(filename: string): string {
  return fileURLToPath(new URL(filename, import.meta.url));
}

function workerProjectName(workerIndex: number): string {
  return `${WORKER_PROJECT_PREFIX}-${workerIndex}`;
}

function reportRetainedFailure(
  scope: string,
  projectName: string,
  worktreePath?: string,
): void {
  const containerName = `${projectName}-agent`;
  console.error(`\nSandcastle failure retained for ${scope}.`);
  console.error(`Container: ${containerName}`);
  if (worktreePath !== undefined) {
    console.error(`Worktree: ${worktreePath}`);
  }
  console.error('\nInspect:');
  console.error(`  docker exec -it ${containerName} bash`);
  console.error(
    `  docker exec ${containerName} find /home/agent/.codex -maxdepth 4 -type f -print`,
  );
  console.error(
    `  docker cp ${containerName}:/home/agent/.codex/log ./${containerName}-codex-log`,
  );
  console.error(
    `  docker cp ${containerName}:/home/agent/.codex/sessions ./${containerName}-codex-sessions`,
  );
  console.error(`  find . .sandcastle/worktrees -maxdepth 3 -name 'core*' -print`);
  if (worktreePath !== undefined) {
    console.error(`  find ${worktreePath} -maxdepth 2 -name 'core*' -print`);
  }
  console.error('\nClean up when diagnosis is complete:');
  console.error(
    `  docker compose -f .sandcastle/compose.yaml -p ${projectName} down --remove-orphans`,
  );
  if (worktreePath !== undefined) {
    console.error(`  git worktree remove --force ${worktreePath}`);
  }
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
    GIT_NO_REPLACE_OBJECTS: '1',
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
  if (eligibleIssues.length === 1) {
    const [{ number, title }] = eligibleIssues;
    return [{ number, title, branch: `sandcastle/issue-${number}` }];
  }

  let prdContext = '';
  if (options.prd !== undefined) {
    prdContext = `These candidates are the implementation children of PRD #${options.prd}.`;
  }

  let plan;
  try {
    plan = await run({
      name: 'planner',
      sandbox: sandbox(),
      agent: codexAgent(),
      promptFile: promptPath('plan-prompt.md'),
      promptArgs: {
        PARALLEL_WORKERS: String(options.parallelWorkers),
        PRD_CONTEXT: prdContext,
        ELIGIBLE_ISSUES: formatEligibleIssues(eligibleIssues),
      },
      maxIterations: 1,
      logging: loggingOptions(options),
      completionSignal: COMPLETE,
      idleTimeoutSeconds: options.idleTimeout,
      preserveOnFailure: true,
      output: Output.object({ tag: 'plan', schema: planSchema }),
    });
  } catch (error) {
    reportRetainedFailure('planner', PROJECT_NAME);
    throw error;
  }

  const candidates = new Map(eligibleIssues.map((issue) => [issue.number, issue]));
  const plannedIssues = plan.output.issues.map(({ number }) => {
    const candidate = candidates.get(number);
    if (candidate === undefined) {
      throw new Error(`Planner selected ineligible issue #${number}.`);
    }
    return {
      number,
      title: candidate.title,
      branch: `sandcastle/issue-${number}`,
    };
  });
  return plannedIssues.slice(0, options.parallelWorkers);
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
      agent: codexAgent('xhigh'),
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
      idleTimeoutSeconds: options.idleTimeout,
    });

    if (implement.completionSignal !== COMPLETE) {
      throw new Error(
        `Implement did not emit ${COMPLETE} for issue #${issue.number}.`,
      );
    }
    const implementStatus = await issueSandbox.exec('git status --porcelain');
    if (implementStatus.exitCode !== 0) {
      throw new Error(
        `Could not verify the Implement worktree for issue #${issue.number}: ${implementStatus.stderr}`,
      );
    }
    if (implementStatus.stdout.trim() !== '') {
      throw new Error(
        `Implement left a dirty worktree for issue #${issue.number}.`,
      );
    }

    const commits = [...(implement.commits ?? [])];
    const branchCommitCount = Number.parseInt(
      gitOutput(process.cwd(), [
        'rev-list',
        '--count',
        `${baseBranch}..${issue.branch}`,
      ]),
      10,
    );
    if (commits.length === 0 && branchCommitCount === 0) {
      throw new Error(`Implement made no commit for issue #${issue.number}.`);
    }

    let repairCycles = 0;
    while (true) {
      const review = await issueSandbox.run({
        name: 'review',
        agent: codexAgent('xhigh'),
        promptArgs: {
          ISSUE_NUMBER: String(issue.number),
          BRANCH: issue.branch,
          BASE_BRANCH: baseBranch,
        },
        promptFile: promptPath('review-prompt.md'),
        maxIterations: 1,
        logging: loggingOptions(options),
        completionSignal: COMPLETE,
        idleTimeoutSeconds: options.idleTimeout,
      });

      if (review.commits.length > 0) {
        throw new Error(
          `Review modified history for issue #${issue.number}.`,
        );
      }
      const reviewStatus = await issueSandbox.exec('git status --porcelain');
      if (reviewStatus.exitCode !== 0) {
        throw new Error(
          `Could not verify the Review worktree for issue #${issue.number}: ${reviewStatus.stderr}`,
        );
      }
      if (reviewStatus.stdout.trim() !== '') {
        throw new Error(
          `Review left a dirty worktree for issue #${issue.number}.`,
        );
      }

      const reviewOutput = review.stdout.trim();
      const reviewPassed =
        review.completionSignal === COMPLETE &&
        reviewOutput === '<promise>COMPLETE</promise>';
      if (reviewPassed) {
        const completed = {issue, commits};
        const closeResult = await issueSandbox.close();
        if (closeResult.preservedWorktreePath !== undefined) {
          throw new Error(
            `Issue sandbox remained dirty at ${closeResult.preservedWorktreePath}.`,
          );
        }
        return completed;
      }

      const hasSingleFindingsPair =
        reviewOutput.indexOf('<findings>') ===
          reviewOutput.lastIndexOf('<findings>') &&
        reviewOutput.indexOf('</findings>') ===
          reviewOutput.lastIndexOf('</findings>');
      const findingsMatch =
        hasSingleFindingsPair && !reviewOutput.includes('<promise>')
          ? reviewOutput.match(
              /^<findings>\s*(\S[\s\S]*?)\s*<\/findings>$/,
            )
          : null;
      if (findingsMatch === null) {
        throw new Error(
          `Review returned an invalid protocol outcome for issue #${issue.number}.`,
        );
      }
      if (repairCycles === options.maxRepairCycles) {
        throw new Error(
          `Review did not converge after ${options.maxRepairCycles} repair cycles for issue #${issue.number}.`,
        );
      }

      const repair = await issueSandbox.run({
        name: 'repair',
        agent: codexAgent('xhigh'),
        promptArgs: {
          ISSUE_NUMBER: String(issue.number),
          ISSUE_TITLE: issue.title,
          BRANCH: issue.branch,
          BASE_BRANCH: baseBranch,
          FINDINGS: findingsMatch[1].trim(),
        },
        promptFile: promptPath('repair-prompt.md'),
        maxIterations: 1,
        logging: loggingOptions(options),
        completionSignal: COMPLETE,
        idleTimeoutSeconds: options.idleTimeout,
      });
      const repairStatus = await issueSandbox.exec('git status --porcelain');
      if (repairStatus.exitCode !== 0) {
        throw new Error(
          `Could not verify the Repair worktree for issue #${issue.number}: ${repairStatus.stderr}`,
        );
      }
      if (repairStatus.stdout.trim() !== '') {
        throw new Error(
          `Repair left a dirty worktree for issue #${issue.number}.`,
        );
      }
      commits.push(...repair.commits);
      repairCycles += 1;
    }
  } catch (error) {
    if (issueSandbox !== undefined) {
      await issueSandbox.preserve();
      reportRetainedFailure(
        `issue #${issue.number}`,
        workerProjectName(workerIndex),
        issueSandbox.worktreePath,
      );
    } else {
      console.error(
        `Issue #${issue.number} failed before its sandbox was ready; no sandbox was retained.`,
      );
    }
    throw error;
  }
}

async function implementAndReview(
  issues: readonly PlannedIssue[],
  options: Options,
): Promise<readonly CompletedIssue[]> {
  const baseBranch = gitOutput(process.cwd(), [
    'rev-parse',
    '--abbrev-ref',
    'HEAD',
  ]);
  const results: Array<CompletedIssue | undefined> = new Array(issues.length);
  const failures: unknown[] = [];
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
        failures.push(error);
        return;
      }
    }
  });

  await Promise.all(workers);
  if (failures.length > 0) {
    throw new AggregateError(failures, 'One or more issue sandboxes failed.');
  }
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

  const repositoryRoot = process.cwd();
  const gitCommonDir = gitOutput(repositoryRoot, [
    'rev-parse',
    '--git-common-dir',
  ]);
  const releaseTransaction = acquireFilesystemLockSync(
    resolvePath(repositoryRoot, gitCommonDir, 'sandcastle-parent-transaction'),
    {label: 'Sandcastle parent publication transaction'},
  );
  try {
    await mergeIssuesUnderLock(completed, options, repositoryRoot);
  } finally {
    releaseTransaction();
  }
}

async function mergeIssuesUnderLock(
  completed: readonly CompletedIssue[],
  options: Options,
  repositoryRoot: string,
): Promise<void> {
  const preMergeBaseSha = gitOutput(repositoryRoot, ['rev-parse', 'HEAD']);
  const plan = integrateSubmoduleHandoffs({
    repositoryRoot,
    branches: completed.map((entry) => entry.issue.branch),
    baseRef: 'HEAD',
    integrationId: `${Date.now()}-${process.pid}-${randomUUID()}`,
  });
  const integrations = plan.instructions;
  const mergeWorktree = await createWorktree({
    cwd: repositoryRoot,
    branchStrategy: {type: 'merge-to-head'},
    hooks: installHooks(),
  });
  let mergeSandbox: Sandbox | undefined;
  let lifecycleComplete = false;
  try {
    mergeSandbox = await mergeWorktree.createSandbox({
      sandbox: sandbox(),
      hooks: installHooks(),
    });
    await mergeSandbox.run({
      name: 'merge',
      agent: codexAgent(),
      promptArgs: {
        BRANCHES: completed.map((entry) => `- ${entry.issue.branch}`).join('\n'),
        ISSUES: completed
          .map((entry) => `- #${entry.issue.number}: ${entry.issue.title}`)
          .join('\n'),
        SUBMODULES:
          integrations.length === 0
            ? '(none)'
            : integrations
                .map(
                  (entry) =>
                    entry.deleted
                      ? `- ${entry.path}: DELETE (base ${entry.baseSha})`
                      : `- ${entry.path}: ${entry.resultSha} (${entry.remoteRef})`,
                )
                .join('\n'),
      },
      promptFile: promptPath('merge-prompt.md'),
      maxIterations: 5,
      logging: loggingOptions(options),
      completionSignal: COMPLETE,
      idleTimeoutSeconds: options.idleTimeout,
    });
    const expectedParentSha = gitOutput(repositoryRoot, ['rev-parse', 'HEAD']);
    verifyIntegratedGitlinks(
      repositoryRoot,
      integrations,
      preMergeBaseSha,
    );
    publishAndVerifyParent({
      repositoryRoot,
      expectedSha: expectedParentSha,
      preMergeBaseSha,
      plan,
    });
    cleanupConsumedSubmoduleHandoffs(repositoryRoot, plan);
    await mergeSandbox.close();
    const worktreeClose = await mergeWorktree.close();
    if (worktreeClose.preservedWorktreePath !== undefined) {
      throw new Error(
        `Verified merge worktree remained dirty at ${worktreeClose.preservedWorktreePath}.`,
      );
    }
    lifecycleComplete = true;
  } catch (error) {
    await mergeSandbox?.preserve().catch(() => undefined);
    const currentParentSha = (() => {
      try {
        return gitOutput(repositoryRoot, ['rev-parse', 'HEAD']);
      } catch {
        return '(unavailable)';
      }
    })();
    console.error(
      `Parent lifecycle state: pre-merge ${preMergeBaseSha}; current ${currentParentSha}.`,
    );
    reportRetainedFailure(
      'merge',
      PROJECT_NAME,
      mergeWorktree.worktreePath,
    );
    throw error;
  }
  if (!lifecycleComplete) {
    throw new Error('Merge lifecycle did not complete.');
  }

  for (const entry of completed) {
    gitOutput(process.cwd(), [
      'merge-base',
      '--is-ancestor',
      entry.issue.branch,
      'HEAD',
    ]);
    gitOutput(process.cwd(), ['branch', '--delete', entry.issue.branch], {
      stdio: 'inherit',
    });
  }

  const parentIssues = new Set<number>();
  for (const entry of completed) {
    const body = execFileSync(
      'gh',
      ['issue', 'view', String(entry.issue.number), '--json', 'body', '--jq', '.body'],
      {encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit']},
    );
    const parent = parentIssue(body);
    if (parent !== undefined) {
      parentIssues.add(parent);
    }
    execFileSync('gh', ['issue', 'close', String(entry.issue.number)], {
      stdio: 'inherit',
    });
  }

  if (parentIssues.size > 0) {
    const openIssues = JSON.parse(
      execFileSync(
        'gh',
        ['issue', 'list', '--state', 'open', '--limit', '1000', '--json', 'number,body'],
        {encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit']},
      ),
    ) as { readonly body: string }[];
    for (const parent of parentIssues) {
      if (!openIssues.some((issue) => parentIssue(issue.body) === parent)) {
        execFileSync('gh', ['issue', 'close', String(parent)], {stdio: 'inherit'});
      }
    }
  }
}

async function main() {
  const options = parseOptions();
  process.env.SANDCASTLE_GIT_TIMEOUT_MS = String(options.gitTimeout * 1000);
  if (gitOutput(process.cwd(), ['status', '--porcelain'])) {
    throw new Error('Repository must be clean before running Sandcastle.');
  }

  await ensureSandcastleImage();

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
