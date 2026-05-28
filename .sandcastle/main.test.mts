import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { buildDockerOptions, buildRunOptions, parseCliOptions } from "./main.mts";

test("smoke mode defaults to one iteration and supports stdout logging", () => {
  assert.deepEqual(parseCliOptions(["--smoke", "--stdout"]), {
    isSmoke: true,
    iterations: 1,
    useStdoutLogging: true,
  });
});

test("iterations must be a positive integer", () => {
  assert.equal(parseCliOptions(["--iterations", "3"]).iterations, 3);
  assert.throws(
    () => parseCliOptions(["--iterations", "0"]),
    /Expected a positive integer/,
  );
  assert.throws(
    () => parseCliOptions(["--iterations=abc"]),
    /Expected a positive integer/,
  );
  assert.throws(
    () => parseCliOptions(["--iterations=3abc"]),
    /Expected a positive integer/,
  );
});

test("smoke run options use the read-only smoke path and sandbox env", () => {
  const options = buildRunOptions({
    cli: parseCliOptions(["--smoke", "--stdout", "--iterations", "3"]),
    githubToken: "gh-test-token",
  });

  assert.equal(options.name, "smoke");
  assert.equal(options.promptFile, "./.sandcastle/prompt.smoke.md");
  assert.equal(options.maxIterations, 3);
  assert.deepEqual(options.copyToWorktree, []);
  assert.equal(options.logging?.type, "stdout");
  assert.equal(options.completionSignal, "__SANDCASTLE_SMOKE_DO_NOT_STOP__");

  assert.match(JSON.stringify(options), /"GH_TOKEN":"gh-test-token"/);
  assert.match(JSON.stringify(options), /"CODEX_HOME":"\/home\/agent\/.codex"/);
  assert.match(JSON.stringify(options), /"JAX_PLATFORMS":"cpu"/);
  assert.match(JSON.stringify(options), /"MUJOCO_GL":"osmesa"/);
  assert.match(JSON.stringify(options), /"PYGAME_HIDE_SUPPORT_PROMPT":"1"/);
  assert.match(JSON.stringify(options), /"WANDB_MODE":"disabled"/);

  const dockerOptions = buildDockerOptions("gh-test-token");
  assert.deepEqual(dockerOptions.mounts, [
    {
      hostPath: "~/.codex-shared",
      sandboxPath: "/home/agent/.codex-host",
      readonly: true,
    },
  ]);

  const setupCommand =
    options.hooks?.sandbox?.onSandboxReady?.[0]?.command ?? "";
  assert.match(setupCommand, /auth\.json config\.toml AGENTS\.md rules/);
  assert.doesNotMatch(setupCommand, /uv sync --locked/);
});

test("sandbox and agent env keys do not overlap", () => {
  const options = buildRunOptions({
    cli: parseCliOptions(["--smoke"]),
    githubToken: "gh-test-token",
  });

  const sandboxEnv = Object.keys(options.sandbox.env ?? {});
  const agentEnv = Object.keys(options.agent.env ?? {});
  const overlapping = sandboxEnv.filter((key) => agentEnv.includes(key));

  assert.deepEqual(overlapping, []);
});

test("smoke prompt verifies auth, clean repo state, and only writes to tmp", () => {
  const prompt = readFileSync(".sandcastle/prompt.smoke.md", "utf8");

  for (const expected of [
    "Do not modify repository files.",
    "Run `pwd`.",
    "Run `git status --short`.",
    "CODEX_HOME=/home/agent/.codex codex login status",
    "gh auth status",
    "/tmp/sandcastle-smoke-test.txt",
    "Do not output the normal completion signal.",
  ]) {
    assert.match(prompt, new RegExp(expected.replaceAll("/", "\\/")));
  }
});

test("sandcastle gitignore excludes local runtime artifacts", () => {
  const gitignore = readFileSync(".sandcastle/.gitignore", "utf8");

  for (const expected of [".env", "logs/", "worktrees/", "artifacts/"]) {
    assert.match(gitignore, new RegExp(`^${expected}$`, "m"));
  }
});

test("dockerfile provides the CPU-only Sandcastle runtime baseline", () => {
  const dockerfile = readFileSync(".sandcastle/Dockerfile", "utf8");

  assert.match(dockerfile, /^FROM ghcr\.io\/astral-sh\/uv:.* AS uv/m);
  assert.match(dockerfile, /^FROM node:22-bookworm/m);
  assert.match(dockerfile, /apt-get install -y/);
  assert.match(dockerfile, /\bgh\b/);
  assert.match(dockerfile, /npm install -g @openai\/codex/);
  assert.match(dockerfile, /COPY --from=uv \/uv \/uvx \/bin\//);
  assert.match(dockerfile, /uv python install 3\.11/);
  assert.match(dockerfile, /libosmesa6/);
  assert.match(dockerfile, /libgl1/);
  assert.match(dockerfile, /groupdel node/);
  assert.match(dockerfile, /useradd/);
  assert.match(dockerfile, /\/home\/agent\/\.codex/);
  assert.match(dockerfile, /\/home\/agent\/\.config/);
});
