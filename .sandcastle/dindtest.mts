import {execFileSync} from 'node:child_process';
import process from 'node:process';

import {codex, createSandbox, run} from '@ai-hero/sandcastle';
import {Command, CommanderError} from '@commander-js/extra-typings';

import {buildProvider} from './provider.mts';

function parseOptions() {
  const command = new Command()
    .name('dindtest')
    .requiredOption(
      '--config <path-to-yaml>',
      '--config is required; requires a value.',
    )
    .option('--docker', 'Run inside the Docker-capable Sandcastle Sandbox.', false)
    .option(
      '--exec',
      'Run the Hanabi live command directly via sandbox.exec().',
      false,
    )
    .allowExcessArguments(false)
    .exitOverride()
    .parse(process.argv);

  return command.opts();
}

async function runDirectExec(sandboxProvider: Sandbox, command: string) {
  const sandbox = await createSandbox({
    branch: `sandcastle/dindtest-exec-${Date.now()}`,
    sandbox: sandboxProvider
  });

  try {
    const result = await sandbox.exec(command);
    process.stdout.write(result.stdout);
    process.stderr.write(result.stderr);
    if (result.exitCode !== 0) {
      throw new Error(`sandbox.exec failed with exit code ${result.exitCode}`);
    }
  } finally {
    await sandbox.close();
  }
}

async function runViaAgentPrompt(sandboxProvider: Sandbox, command: string) {
  const completionSignal = 'DINDTEST_COMPLETE';
  const prompt = `
  Run this command: \`${command}\`.
  When finished, print exactly: ${completionSignal}
  `;

  await run({
    name: 'hanabi-live',
    sandbox: sandboxProvider,
    agent: codex('gpt-5.5', {
      effort: 'xhigh',
      env: {CODEX_HOME: '/home/agent/.codex'},
    }),
    prompt,
    maxIterations: 1,
    branchStrategy: {type: 'head'},
    logging: {type: 'stdout', verbose: true},
  });
}

async function main(): Promise<void> {
  const options = parseOptions();

  const command = `uv run hanabi-live play --config ${options.config} --no-browser`;

  const provider = buildProvider({
    withDocker: options.docker,
    githubToken: process.env.GH_TOKEN,
    exec: execFileSync,
  });

  if (options.exec) {
    await runDirectExec(provider, command);
    return;
  }

  await runViaAgentPrompt(provider, command);
}

try {
  await main();
} catch (error) {
  if (error instanceof CommanderError) {
    process.exit(error.exitCode);
  }
  throw error;
}
