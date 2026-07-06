import { execFileSync } from 'node:child_process';
import process from 'node:process';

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
const COMPLETE = 'COMPLETE';
const MAX_CYCLES = 10;

interface Options {
  readonly stdout: boolean;
  readonly iterations?: number;
  readonly issue?: number;
  readonly prd?: number;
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
    .exitOverride()
    .parse(process.argv.slice(2), { from: 'user' });

  return command.opts();
}

function sandbox() {
  const tokenFromEnv = process.env.GH_TOKEN?.trim();
  const githubToken =
    tokenFromEnv ||
    (() => {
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
    })();

  return dockerCompose({
    projectName: PROJECT_NAME,
    submodules: 'recursive',
    env: { GH_TOKEN: githubToken },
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
    worktreeMountServices: ['docker'],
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

  const eligibleIssues =
    options.prd === undefined
      ? fetchReadyIssues()
      : filterByParent(fetchReadyIssues(), options.prd);

  if (eligibleIssues.length === 0) {
    console.log(
      options.prd === undefined
        ? 'No agent-ready issues; stopping.'
        : `No agent-ready issues with parent PRD #${options.prd}; stopping.`,
    );
    return [];
  }

  const plan = await run({
    name: 'planner',
    sandbox: sandbox(),
    agent: codex('gpt-5.4', {
      effort: 'medium',
      env: { CODEX_HOME: '/home/agent/.codex' },
    }),
    promptFile: './.sandcastle/plan-prompt.md',
    promptArgs: {
      PRD_CONTEXT:
        options.prd === undefined
          ? ''
          : `These candidates are the implementation children of PRD #${options.prd}.`,
      ELIGIBLE_ISSUES: formatEligibleIssues(eligibleIssues),
    },
    maxIterations: 1,
    logging: options.stdout ? { type: 'stdout' } : undefined,
    completionSignal: COMPLETE,
    output: Output.object({ tag: 'plan', schema: planSchema }),
  });

  if (plan.output.issues.length === 0) {
    console.log('Planner selected no unblocked issues; stopping.');
  }
  return plan.output.issues;
}

async function workIssue(
  issue: PlannedIssue,
  options: Options,
): Promise<CompletedIssue | undefined> {
  const baseBranch = execFileSync('git', ['rev-parse', '--abbrev-ref', 'HEAD'], {
    encoding: 'utf8',
  }).trim();
  let issueSandbox: Sandbox | undefined;

  try {
    issueSandbox = await createSandbox({
      branch: issue.branch,
      baseBranch,
      sandbox: sandbox(),
      hooks: installHooks(),
    });

    const implement = await issueSandbox.run({
      name: 'implement',
      agent: codex('gpt-5.5', {
        effort: 'medium',
        env: { CODEX_HOME: '/home/agent/.codex' },
      }),
      promptArgs: {
        ISSUE_NUMBER: String(issue.number),
        ISSUE_TITLE: issue.title,
        BRANCH: issue.branch,
        BASE_BRANCH: baseBranch,
      },
      promptFile: './.sandcastle/implement-prompt.md',
      maxIterations: 1,
      logging: options.stdout ? { type: 'stdout' } : undefined,
      completionSignal: COMPLETE,
    });

    const commits = [...(implement.commits ?? [])];
    if (commits.length === 0) {
      console.log(
        `Issue #${issue.number}: implement produced no commits this run; skipping review.`,
      );
      return undefined;
    }

    const review = await issueSandbox.run({
      name: 'review',
      agent: codex('gpt-5.5', {
        effort: 'medium',
        env: { CODEX_HOME: '/home/agent/.codex' },
      }),
      promptArgs: {
        ISSUE_NUMBER: String(issue.number),
        BRANCH: issue.branch,
        BASE_BRANCH: baseBranch,
      },
      promptFile: './.sandcastle/review-prompt.md',
      maxIterations: 1,
      logging: options.stdout ? { type: 'stdout' } : undefined,
      completionSignal: COMPLETE,
    });

    return {
      issue,
      commits: [...commits, ...(review.commits ?? [])],
    };
  } catch (error) {
    console.error(`Issue #${issue.number} failed: ${error}`);
    return undefined;
  } finally {
    await issueSandbox?.close();
  }
}

async function mergeIssues(
  completed: readonly CompletedIssue[],
  options: Options,
): Promise<void> {
  if (completed.length === 0) {
    console.log('No issues completed this cycle; nothing to merge.');
    return;
  }

  await run({
    name: 'merge',
    sandbox: sandbox(),
    agent: codex('gpt-5.5', {
      effort: 'medium',
      env: { CODEX_HOME: '/home/agent/.codex' },
    }),
    hooks: installHooks(),
    promptArgs: {
      BRANCHES: completed.map((entry) => `- ${entry.issue.branch}`).join('\n'),
      ISSUES: completed
        .map((entry) => `- #${entry.issue.number}: ${entry.issue.title}`)
        .join('\n'),
    },
    promptFile: './.sandcastle/merge-prompt.md',
    branchStrategy: { type: 'merge-to-head' },
    maxIterations: 5,
    logging: options.stdout ? { type: 'stdout' } : undefined,
    completionSignal: COMPLETE,
  });

  console.log(
    `Cycle merged ${completed.length} issue(s) locally and closed them. Nothing pushed - review and push by hand when the PRD is complete.`,
  );
}

async function main(): Promise<void> {
  const options = parseOptions();
  const cycleLimit =
    options.issue === undefined ? options.iterations ?? MAX_CYCLES : 1;

  for (let cycle = 1; cycle <= cycleLimit; cycle += 1) {
    console.log(`-- Cycle ${cycle}/${cycleLimit} --`);

    const issues = await planIssues(options);
    if (issues.length === 0) {
      break;
    }

    console.log(
      `Planned ${issues.length} issue(s): ${issues
        .map((issue) => `#${issue.number}`)
        .join(', ')}`,
    );

    const completed: CompletedIssue[] = [];
    for (const issue of issues) {
      const result = await workIssue(issue, options);
      if (result !== undefined) {
        completed.push(result);
      }
    }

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
