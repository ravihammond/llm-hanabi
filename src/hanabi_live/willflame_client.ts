import { Bot } from '../../third_party/willflame-bot/src/command-handler.ts';

declare var WebSocket: typeof import('undici-types').WebSocket;

type Args = Record<string, string>;

const SUPPORTED_CONVENTIONS = new Set(['HGroup', 'RefSieve', 'PlayfulSieve']);

function parseArgs(): Args {
  const args: Args = {};
  for (const arg of process.argv.slice(2)) {
    const index = arg.indexOf('=');
    if (index === -1) {
      args[arg] = 'true';
    } else {
      args[arg.slice(0, index)] = arg.slice(index + 1);
    }
  }
  return args;
}

function required(args: Args, key: string): string {
  const value = args[key];
  if (value === undefined || value === '') {
    throw new Error(`Missing required Willflame client argument: ${key}`);
  }
  return value;
}

function websocketURL(serverURL: string, joinCredential: string): string {
  const url = new URL(serverURL);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.pathname = '/ws';
  url.search = '';
  url.searchParams.set('researchMagicJoin', joinCredential);
  return url.toString();
}

async function main() {
  if (Number(process.versions.node.split('.')[0]) < 22) {
    throw new Error(`Willflame live play requires Node v22 or above; got ${process.versions.node}.`);
  }

  const args = parseArgs();
  const serverURL = required(args, 'server_url');
  const joinCredential = required(args, 'join_credential');
  const convention = required(args, 'convention');
  if (!SUPPORTED_CONVENTIONS.has(convention)) {
    throw new Error(`Unsupported Willflame convention: ${convention}`);
  }

  const bot = new Bot(
    new WebSocket(websocketURL(serverURL, joinCredential)),
    false,
  );
  bot.settings = {
    convention: convention as 'HGroup' | 'RefSieve' | 'PlayfulSieve',
    level: convention === 'HGroup' ? Number(args.level ?? 1) : undefined,
  };

  bot.ws.addEventListener('open', () => {
    console.log(`Willflame connected to ${serverURL} with ${convention}.`);
  });
  bot.ws.addEventListener('error', (event) => {
    console.error('Willflame websocket error:', event);
  });
  bot.ws.addEventListener('close', (event) => {
    console.error(`Willflame websocket closed: ${event.code} ${event.reason}`);
    process.exitCode = event.code === 1000 ? 0 : 1;
  });
  bot.ws.addEventListener('message', (event) => {
    const text = event.data.toString();
    const index = text.indexOf(' ');
    if (index === -1) {
      console.error(`Willflame received malformed websocket message: ${text}`);
      return;
    }
    const command = text.slice(0, index);
    const payload = JSON.parse(text.slice(index + 1));
    bot.handle_msg(command, payload).catch((error) => {
      console.error('Willflame message handling failed:', error);
      process.exitCode = 1;
      bot.ws.close();
    });
  });
}

main().catch((error) => {
  console.error('Willflame client failed:', error);
  process.exit(1);
});
