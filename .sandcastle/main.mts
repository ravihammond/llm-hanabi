import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  codex,
  createSandbox,
  run,
  type CreateSandboxOptions,
  type PromptArgs,
  type RunOptions,
  type Sandbox,
} from "@ai-hero/sandcastle";
import { docker, type DockerOptions } from "@ai-hero/sandcastle/sandboxes/docker";

const IMAGE_NAME = "sandcastle:llm-hanabi";
const SMOKE_COMPLETION_SIGNAL = "__SANDCASTLE_SMOKE_DO_NOT_STOP__";
const NORMAL_COMPLETION_SIGNAL = "COMPLETE";

export interface CliOptions {
  isSmoke: boolean;
  iterations: number;
  useStdoutLogging: boolean;
}

export interface GitHubIssue {
  number: number;
  title: string;
  body: string;
  labels: { name: string }[];
  comments: { body: string }[];
}

export interface SelectedIssue {
  number: number;
  title: string;
  body: string;
  comments: string[];
  branch: string;
}

type ExecFileString = (command: string, args: string[]) => string;

function getArgValue(args: readonly string[], name: string) {
  const equalsPrefix = `${name}=`;
  const equalsArg = args.find((arg) => arg.startsWith(equalsPrefix));

  if (equalsArg) {
    return equalsArg.slice(equalsPrefix.length);
  }

  const index = args.indexOf(name);

  if (index === -1) {
    return undefined;
  }

  return args[index + 1];
}

export function parseCliOptions(args = process.argv.slice(2)): CliOptions {
  const isSmoke = args.includes("--smoke");
  const rawIterations = getArgValue(args, "--iterations");
  const iterations = rawIterations ? Number(rawIterations) : 1;

  if (!Number.isInteger(iterations) || iterations < 1) {
    throw new Error(
      `Invalid --iterations value: ${rawIterations}. Expected a positive integer.`,
    );
  }

  return {
    isSmoke,
    iterations,
    useStdoutLogging: args.includes("--stdout"),
  };
}

function isBlockedIssue(issue: GitHubIssue) {
  return issue.labels.some((label) => label.name.toLowerCase() === "blocked");
}

function isParentPlanningIssue(issue: GitHubIssue) {
  const title = issue.title.toLowerCase();

  if (!/(parent|prd|planning)/.test(title)) {
    return false;
  }

  return /(^|\s)#\d+\b/.test(issue.body);
}

export function selectReadyIssue(
  issues: readonly GitHubIssue[],
): SelectedIssue | undefined {
  const selected = [...issues]
    .sort((left, right) => left.number - right.number)
    .find((issue) => !isBlockedIssue(issue) && !isParentPlanningIssue(issue));

  if (!selected) {
    return undefined;
  }

  return {
    number: selected.number,
    title: selected.title,
    body: selected.body,
    comments: selected.comments.map((comment) => comment.body),
    branch: `sandcastle/issue-${selected.number}`,
  };
}

export function listReadyIssues(
  execFile: ExecFileString = (command, args) =>
    execFileSync(command, args, { encoding: "utf8" }),
): GitHubIssue[] {
  const output = execFile("gh", [
    "issue",
    "list",
    "--state",
    "open",
    "--label",
    "ready-for-agent",
    "--limit",
    "100",
    "--json",
    "number,title,body,labels,comments",
  ]);

  return JSON.parse(output) as GitHubIssue[];
}

function findMarkdownPathReferences(text: string) {
  const matches = text.matchAll(/(?:^|[\s`'"(])((?:\.{1,2}|\/)[^\s`'")]+\.md)\b/g);
  return [...matches].map((match) => match[1]);
}

function readLinkedContext(issue: SelectedIssue) {
  const references = [
    ...findMarkdownPathReferences(issue.body),
    ...issue.comments.flatMap(findMarkdownPathReferences),
  ];
  const uniqueReferences = [...new Set(references)];

  return uniqueReferences
    .filter((path) => existsSync(path))
    .map((path) => `# ${path}\n\n${readFileSync(path, "utf8")}`)
    .join("\n\n---\n\n");
}

export function buildIssuePromptArgs(input: {
  issue: SelectedIssue;
}): PromptArgs {
  return {
    ISSUE_NUMBER: String(input.issue.number),
    ISSUE_TITLE: input.issue.title,
    ISSUE_BODY: input.issue.body,
    ISSUE_COMMENTS: input.issue.comments.join("\n\n---\n\n"),
    ISSUE_BRANCH: input.issue.branch,
    LINKED_CONTEXT: readLinkedContext(input.issue),
  };
}

function ensureDockerImage() {
  try {
    execFileSync("docker", [
      "image",
      "inspect",
      IMAGE_NAME,
      "--format",
      "{{.Id}}",
    ], {
      stdio: ["ignore", "ignore", "ignore"],
    });

    console.log(
      `Docker image ${IMAGE_NAME} already exists. Rebuild it manually after Dockerfile changes.`,
    );
  } catch {
    console.log(`Docker image ${IMAGE_NAME} is missing; building it now...`);

    execFileSync("npx", [
      "sandcastle",
      "docker",
      "build-image",
      "--image-name",
      IMAGE_NAME,
    ], {
      stdio: "inherit",
    });
  }
}

function getGitHubToken() {
  const tokenFromEnv = process.env.GH_TOKEN?.trim();

  if (tokenFromEnv) {
    return tokenFromEnv;
  }

  try {
    return execFileSync("gh", ["auth", "token"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "inherit"],
    }).trim();
  } catch {
    throw new Error(
      "Could not get a GitHub token. Run `gh auth login`, or set GH_TOKEN before running Sandcastle.",
    );
  }
}

function codexAuthSetupCommand(isSmoke: boolean) {
  const copyAuth =
    "set -eu && rm -rf /home/agent/.codex && mkdir -p /home/agent/.codex && for item in auth.json config.toml AGENTS.md rules; do if [ -e \"/home/agent/.codex-host/$item\" ]; then cp -R \"/home/agent/.codex-host/$item\" /home/agent/.codex/; fi; done && if id agent >/dev/null 2>&1; then chown -R agent:agent /home/agent/.codex 2>/dev/null || true; fi && chmod -R u+rwX /home/agent/.codex && test -s /home/agent/.codex/auth.json && test -s /home/agent/.codex/config.toml";

  if (isSmoke) {
    return copyAuth;
  }

  return `${copyAuth} && uv sync --locked`;
}

export interface BuildRunOptionsInput {
  cli: CliOptions;
  githubToken: string;
}

export interface BuildIssueSandboxOptionsInput {
  issue: SelectedIssue;
  githubToken: string;
}

export interface RealModeResult {
  status:
    | "implemented"
    | "reviewed"
    | "no-implementer-commits"
    | "no-suitable-issue";
  message: string;
  issue?: SelectedIssue;
  implementerCommits?: { sha: string }[];
  implementerStdout?: string;
  reviewerCommits?: { sha: string }[];
  reviewerStdout?: string;
}

export interface RunRealModeInput {
  githubToken: string;
  listIssues?: () => GitHubIssue[];
  createIssueSandbox?: (
    options: CreateSandboxOptions,
  ) => Promise<Pick<Sandbox, "close" | "run">>;
}

export function buildDockerOptions(githubToken: string): DockerOptions {
  return {
    imageName: IMAGE_NAME,
    env: {
      GH_TOKEN: githubToken,
      CODEX_HOME: "/home/agent/.codex",
      JAX_PLATFORMS: "cpu",
      MUJOCO_GL: "osmesa",
      PYGAME_HIDE_SUPPORT_PROMPT: "1",
      WANDB_MODE: "disabled",
    },
    mounts: [
      {
        hostPath: "~/.codex-shared",
        sandboxPath: "/home/agent/.codex-host",
        readonly: true,
      },
    ],
  };
}

export function buildIssueSandboxOptions(
  input: BuildIssueSandboxOptionsInput,
): CreateSandboxOptions {
  return {
    branch: input.issue.branch,
    sandbox: docker(buildDockerOptions(input.githubToken)),
    copyToWorktree: [],
    hooks: {
      sandbox: {
        onSandboxReady: [
          {
            command: codexAuthSetupCommand(false),
          },
        ],
      },
    },
  };
}

function buildImplementerRunOptions(input: {
  issue: SelectedIssue;
}): Parameters<Sandbox["run"]>[0] {
  return {
    name: "implementer",
    agent: codex("gpt-5.4", {
      effort: "high",
      env: {
        CODEX_HOME: "/home/agent/.codex",
      },
    }),
    promptFile: "./.sandcastle/implement-prompt.md",
    promptArgs: buildIssuePromptArgs({ issue: input.issue }),
    maxIterations: 1,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
  };
}

function formatCommits(commits: readonly { sha: string; message?: string }[]) {
  return commits
    .map((commit) =>
      commit.message ? `${commit.sha} ${commit.message}` : commit.sha,
    )
    .join("\n");
}

export function buildReviewPromptArgs(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
}): PromptArgs {
  return {
    ...buildIssuePromptArgs({ issue: input.issue }),
    IMPLEMENTER_COMMITS: formatCommits(input.implementerCommits),
    DIFF_CONTEXT:
      "Inspect the selected issue branch diff, changed files, and implementer commits in the sandbox before deciding the verdict.",
  };
}

function buildReviewerRunOptions(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
}): Parameters<Sandbox["run"]>[0] {
  return {
    name: "reviewer",
    agent: codex("gpt-5.4", {
      effort: "high",
      env: {
        CODEX_HOME: "/home/agent/.codex",
      },
    }),
    promptFile: "./.sandcastle/review-prompt.md",
    promptArgs: buildReviewPromptArgs({
      issue: input.issue,
      implementerCommits: input.implementerCommits,
    }),
    maxIterations: 1,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
  };
}

export async function runRealMode(
  input: RunRealModeInput,
): Promise<RealModeResult> {
  const issues = input.listIssues ? input.listIssues() : listReadyIssues();
  const issue = selectReadyIssue(issues);

  if (!issue) {
    const message =
      "No suitable ready-for-agent issue found; no sandbox was created.";
    console.log(message);
    return { status: "no-suitable-issue", message };
  }

  console.log(`Selected issue #${issue.number}: ${issue.title}`);
  console.log(`Using branch ${issue.branch}`);

  const createIssueSandbox = input.createIssueSandbox ?? createSandbox;
  const sandbox = await createIssueSandbox(
    buildIssueSandboxOptions({
      issue,
      githubToken: input.githubToken,
    }),
  );

  try {
    const implementer = await sandbox.run(buildImplementerRunOptions({ issue }));

    if (implementer.commits.length === 0) {
      return {
        status: "no-implementer-commits",
        message:
          "Implementer produced no commits; stopping before review, extraction, push, comment, or closure.",
        issue,
        implementerCommits: [],
        implementerStdout: implementer.stdout,
      };
    }

    const reviewer = await sandbox.run(
      buildReviewerRunOptions({
        issue,
        implementerCommits: implementer.commits,
      }),
    );

    return {
      status: "reviewed",
      message: `Reviewer completed for issue #${issue.number} after ${implementer.commits.length} implementer commit(s).`,
      issue,
      implementerCommits: implementer.commits,
      implementerStdout: implementer.stdout,
      reviewerCommits: reviewer.commits,
      reviewerStdout: reviewer.stdout,
    };
  } finally {
    await sandbox.close();
  }
}

export function buildRunOptions(input: BuildRunOptionsInput): RunOptions {
  return {
    name: input.cli.isSmoke ? "smoke" : "worker",

    sandbox: docker(buildDockerOptions(input.githubToken)),

    agent: codex("gpt-5.4"),

    promptFile: input.cli.isSmoke
      ? "./.sandcastle/prompt.smoke.md"
      : "./.sandcastle/implement-prompt.md",

    maxIterations: input.cli.iterations,

    branchStrategy: { type: "merge-to-head" },

    copyToWorktree: [],

    completionSignal: input.cli.isSmoke
      ? SMOKE_COMPLETION_SIGNAL
      : NORMAL_COMPLETION_SIGNAL,

    logging: input.cli.useStdoutLogging ? { type: "stdout" } : undefined,

    hooks: {
      sandbox: {
        onSandboxReady: [
          {
            command: codexAuthSetupCommand(input.cli.isSmoke),
          },
        ],
      },
    },
  };
}

export async function main(args = process.argv.slice(2)) {
  const options = parseCliOptions(args);

  ensureDockerImage();

  const GH_TOKEN = getGitHubToken();

  if (!options.isSmoke) {
    await runRealMode({ githubToken: GH_TOKEN });
    return;
  }

  await run(
    buildRunOptions({
      cli: options,
      githubToken: GH_TOKEN,
    }),
  );
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await main();
}
