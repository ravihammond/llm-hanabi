import {execFileSync} from 'node:child_process';
import process from 'node:process';

import {codex, run} from '@ai-hero/sandcastle';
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
    .allowExcessArguments(false)
    .exitOverride()
    .parse(process.argv);

  return command.opts();
}

async function main(): Promise<void> {
  const options = parseOptions();

  const completionSignal = "DINDTEST_COMPLETE";
  const hanabiLiveCommand = `uv run hanabi-live play --config ${options.config} --no-browser`
  const prompt = `
  Run this command: \`hanabiLiveCommand\`.

  When finished, print exactly: ${completionSignal}
  `

  await run({
    name: 'hanabi-live',
    sandbox: buildProvider({
      withDocker: options.docker,
      githubToken: process.env.GH_TOKEN,
      exec: execFileSync,
    }),
    agent: codex('gpt-5.5', {
      effort: 'xhigh',
      env: {CODEX_HOME: '/home/agent/.codex'},
    }),
    prompt,
    maxIterations: 1,
    branchStrategy: {type: 'head'},
    logging: { type: "stdout", verbose: true },
  })
}

try {
  await main();
} catch (error) {
  if (error instanceof CommanderError) {
    process.exit(error.exitCode);
  }
  throw error;
}
