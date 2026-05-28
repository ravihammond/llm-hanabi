import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { codex, run, type RunOptions } from "@ai-hero/sandcastle";
import { docker, type DockerOptions } from "@ai-hero/sandcastle/sandboxes/docker";

const IMAGE_NAME = "sandcastle:llm-hanabi";
const SMOKE_COMPLETION_SIGNAL = "__SANDCASTLE_SMOKE_DO_NOT_STOP__";
const NORMAL_COMPLETION_SIGNAL = "COMPLETE";

export interface CliOptions {
  isSmoke: boolean;
  iterations: number;
  useStdoutLogging: boolean;
}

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

export function buildRunOptions(input: BuildRunOptionsInput): RunOptions {
  return {
    name: input.cli.isSmoke ? "smoke" : "worker",

    sandbox: docker(buildDockerOptions(input.githubToken)),

    agent: codex("gpt-5.4", {
      env: {
        CODEX_HOME: "/home/agent/.codex",
      },
    }),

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
