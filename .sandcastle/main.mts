import { execFileSync } from "node:child_process";
import { run, codex } from "@ai-hero/sandcastle";
import { docker } from "@ai-hero/sandcastle/sandboxes/docker";

// Usage:
//
// Normal simple-loop mode:
//   npm run sandcastle
//
// Normal simple-loop mode with live stdout logging:
//   npm run sandcastle -- --stdout
//
// Smoke-test mode, default 1 iteration:
//   npm run sandcastle -- --smoke
//
// Smoke-test mode with N iterations:
//   npm run sandcastle -- --smoke --iterations 3
//
// Smoke-test mode with live stdout logging:
//   npm run sandcastle -- --smoke --stdout
//
// Normal mode with N iterations:
//   npm run sandcastle -- --iterations 5
//
// Codex auth is expected to already be prepared on the host at:
//   ~/.codex-shared/auth.json
//   ~/.codex-shared/config.toml

const IMAGE_NAME = "sandcastle:llm-hanabi";

const isSmoke = process.argv.includes("--smoke");
const useStdoutLogging = process.argv.includes("--stdout");

function getArgValue(name: string) {
  const equalsPrefix = `${name}=`;
  const equalsArg = process.argv.find((arg) => arg.startsWith(equalsPrefix));

  if (equalsArg) {
    return equalsArg.slice(equalsPrefix.length);
  }

  const index = process.argv.indexOf(name);

  if (index === -1) {
    return undefined;
  }

  return process.argv[index + 1];
}

function getIterations() {
  const rawIterations = getArgValue("--iterations");
  const defaultIterations = 1;

  if (!rawIterations) {
    return defaultIterations;
  }

  const iterations = Number.parseInt(rawIterations, 10);

  if (!Number.isFinite(iterations) || iterations < 1) {
    throw new Error(
      `Invalid --iterations value: ${rawIterations}. Expected a positive integer.`,
    );
  }

  return iterations;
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

    return;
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

ensureDockerImage();

const GH_TOKEN = getGitHubToken();
const maxIterations = getIterations();

await run({
  name: isSmoke ? "smoke" : "worker",

  sandbox: docker({
    imageName: IMAGE_NAME,
    env: {
      GH_TOKEN,
    },
    mounts: [
      {
        hostPath: "~/.codex-shared",
        sandboxPath: "/home/agent/.codex-host",
        readonly: true,
      },
    ],
  }),

  agent: codex("gpt-5.4-mini", {
    env: {
      CODEX_HOME: "/home/agent/.codex",
    },
  }),

  promptFile: isSmoke ? "./.sandcastle/prompt.smoke.md" : "./.sandcastle/prompt.md",

  maxIterations,

  branchStrategy: { type: "merge-to-head" },

  copyToWorktree: isSmoke ? [] : ["node_modules"],

  // Normal mode uses COMPLETE to stop early when all actionable issues are done.
  // Smoke mode deliberately uses a signal the prompt will not print, so
  // --iterations N actually runs N smoke iterations.
  completionSignal: isSmoke ? "__SANDCASTLE_SMOKE_DO_NOT_STOP__" : "COMPLETE",

  logging: useStdoutLogging ? { type: "stdout" } : undefined,

  hooks: {
    sandbox: {
      onSandboxReady: [
        {
          command:
            "set -eu && rm -rf /home/agent/.codex && mkdir -p /home/agent/.codex && for item in auth.json config.toml AGENTS.md rules; do if [ -e \"/home/agent/.codex-host/$item\" ]; then cp -R \"/home/agent/.codex-host/$item\" /home/agent/.codex/; fi; done && if id agent >/dev/null 2>&1; then chown -R agent:agent /home/agent/.codex 2>/dev/null || true; fi && chmod -R u+rwX /home/agent/.codex && test -s /home/agent/.codex/auth.json && test -s /home/agent/.codex/config.toml",
        },
        ...(isSmoke
          ? []
          : [
              {
                command:
                  "npm install && uv sync --locked",
              },
            ]),
      ],
    },
  },
});
