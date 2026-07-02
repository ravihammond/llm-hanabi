import process from 'node:process';

import {
  codex,
  createSandbox as sandcastleCreateSandbox,
  run,
} from '@ai-hero/sandcastle';
import { Command, CommanderError } from '@commander-js/extra-typings';

import {
  dockerCompose,
} from './provider.mts';

const PREPARE_CODEX_HOME_COMMAND = 'set -eu && rm -rf /home/agent/.codex && mkdir -p /home/agent/.codex && for item in auth.json config.toml AGENTS.md rules; do if [ -e "/home/agent/.codex-host/$item" ]; then cp -R "/home/agent/.codex-host/$item" /home/agent/.codex/; fi; done && if id agent >/dev/null 2>&1; then chown -R agent:agent /home/agent/.codex 2>/dev/null || true; fi && chmod -R u+rwX /home/agent/.codex && test -s /home/agent/.codex/auth.json && test -s /home/agent/.codex/config.toml';

const PREPARE_SUBMODULES_COMMAND = "GIT_TERMINAL_PROMPT=0 git submodule update --init --recursive";
const SUBMODULE_TIMEOUT_MS = 300_000;

async function runDirectExec(command: string): Promise<void> {
  const branch = `sandcastle/dindtest-exec-${Date.now()}`;
  const sandbox = await sandcastleCreateSandbox({
    branch,
    sandbox: dockerCompose(),
    hooks: {
      host: {
        onWorktreeReady: [
          {
            command: PREPARE_SUBMODULES_COMMAND,
            timeoutMs: SUBMODULE_TIMEOUT_MS,
          },
        ],
      },
    },
  });

  try {
    let streamedStdout = false;
    const result = await sandbox.exec(command, {
      onLine: (line) => {
        streamedStdout = true;
        process.stdout.write(`${line}\n`);
      },
    });
    if (!streamedStdout) {
      process.stdout.write(result.stdout);
    }
    process.stderr.write(result.stderr);
    if (result.exitCode !== 0) {
      throw new Error(`sandbox.exec failed with exit code ${result.exitCode}`);
    }
  } finally {
    await sandbox.close();
  }
}

async function runViaAgentPrompt(command: string): Promise<void> {
  const completionSignal = 'COMPLETE';
  const prompt = `
  Run this command: \`${command}\`.
  When the game is ready, print the join link, and I'll play
  When finished, print exactly: ${completionSignal}.
  `;

  await run({
    name: 'hanabi-live',
    sandbox: dockerCompose(),
    agent: codex('gpt-5.5', {
      effort: 'xhigh',
      env: { CODEX_HOME: '/home/agent/.codex' },
    }),
    prompt,
    maxIterations: 1,
    branchStrategy: { type: 'head' },
    logging: { type: 'stdout', verbose: true },
    hooks: {
      host: {
        onWorktreeReady: [
          {
            command: PREPARE_SUBMODULES_COMMAND,
            timeoutMs: SUBMODULE_TIMEOUT_MS,
          },
        ],
      },
      sandbox: {
        onSandboxReady: [{ command: PREPARE_CODEX_HOME_COMMAND }],
      },
    },
  });
}

function parseOptions() {
  const args = process.argv.slice(2).filter((arg) => arg !== '--docker');
  const command = new Command()
    .name('dindtest')
    .requiredOption(
      '--config <path-to-yaml>',
      '--config is required; requires a value.',
    )
    .option(
      '--exec',
      'Run the Hanabi live command directly via sandbox.exec().',
      false,
    )
    .allowExcessArguments(false)
    .exitOverride()
    .parse(args, { from: 'user' });
  return command.opts();
}

async function main(): Promise<void> {
  const options = parseOptions();
  const command = `uv run hanabi-live --config ${options.config} --no-browser`;

  if (options.exec) {
    await runDirectExec(command);
    return;
  }

  await runViaAgentPrompt(command);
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
