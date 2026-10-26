import crypto from 'node:crypto';
import { existsSync } from 'node:fs';
import http from 'node:http';
import { dirname, resolve } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const BOT_ROOT = resolve(HERE, '../../third_party/willflame-bot');
const BOT_HGROUP = resolve(BOT_ROOT, 'src/conventions/h-group.js');

const NO_VARIANT = Object.freeze({
	id: 0,
	name: 'No Variant',
	suits: ['Red', 'Yellow', 'Green', 'Blue', 'Purple'],
	shortForms: ['r', 'y', 'g', 'b', 'p']
});

let botModules;
let activeSocket;

async function loadBotModules() {
	if (botModules)
		return botModules;
	if (!existsSync(BOT_HGROUP))
		throw new Error(`WillFlame Bot submodule is not checked out at ${BOT_ROOT}.`);

	const [
		{ default: HGroup },
		{ State },
		{ ACTION, END_CONDITION, MAX_H_LEVEL },
		Utils,
		{ default: logger }
	] = await Promise.all([
		import('../../third_party/willflame-bot/src/conventions/h-group.js'),
		import('../../third_party/willflame-bot/src/basics/State.js'),
		import('../../third_party/willflame-bot/src/constants.js'),
		import('../../third_party/willflame-bot/src/tools/util.js'),
		import('../../third_party/willflame-bot/src/tools/logger.js')
	]);

	logger.setLevel(logger.LEVELS.ERROR);
	botModules = { HGroup, State, ACTION, END_CONDITION, MAX_H_LEVEL, Utils };
	return botModules;
}

class BotSeatGame {
	constructor({ deck, players, botSeat, convention, level }, modules) {
		const { HGroup, State, MAX_H_LEVEL, Utils } = modules;

		if (convention !== 'HGroup')
			throw new Error(`WillFlame adapter supports only HGroup, got ${convention}.`);
		if (!Number.isInteger(level) || level < 1 || level > MAX_H_LEVEL)
			throw new Error(`Invalid H-Group level ${level}.`);
		if (!Array.isArray(players) || players.length !== 2)
			throw new Error('WillFlame adapter supports exactly 2 players.');
		if (!Number.isInteger(botSeat) || botSeat < 0 || botSeat >= players.length)
			throw new Error(`Invalid bot seat ${botSeat}.`);
		if (!Array.isArray(deck) || deck.length !== 50)
			throw new Error(`Expected a 50-card deck, got ${deck?.length}.`);

		this.deck = deck;
		this.players = players;
		this.botSeat = botSeat;
		this.currentPlayerIndex = 0;
		this.turn = 0;
		this.turnPrepared = false;

		Utils.globalModify({ variant: NO_VARIANT, playerNames: players, cache: new Map() });

		let game = new HGroup(new State(players, botSeat, NO_VARIANT, {}), false, undefined, level);
		game.catchup = true;

		for (let playerIndex = 0; playerIndex < players.length; playerIndex++) {
			for (let i = 0; i < game.state.handSize; i++) {
				const order = game.state.cardOrder + 1;
				const identity = playerIndex !== botSeat ? deck[order] : { suitIndex: -1, rank: -1 };
				game = game.handle_action({ type: 'draw', playerIndex, order, ...identity });
			}
		}

		this.game = game;
		this.modules = modules;
	}

	async takeAction() {
		if (this.currentPlayerIndex !== this.botSeat)
			throw new Error(`Cannot request bot action on player ${this.currentPlayerIndex}'s turn.`);
		this.prepareTurn();
		const action = await this.game.take_action();
		return normalizePerformAction(action);
	}

	notifyAction(actor, action) {
		if (actor !== this.currentPlayerIndex)
			throw new Error(`Expected action from player ${this.currentPlayerIndex}, got ${actor}.`);
		this.prepareTurn();

		const stateBefore = this.game.state;
		const order = stateBefore.cardOrder + 1;
		const { END_CONDITION, Utils } = this.modules;
		const internalAction = Utils.performToAction(stateBefore, action, actor, this.deck);
		let nextGame = this.game.handle_action(internalAction);

		if (nextGame.state.strikes !== 3 && nextGame.state.score !== stateBefore.variant.suits.length * 5) {
			if ((internalAction.type === 'play' || internalAction.type === 'discard') && order < this.deck.length) {
				const identity = actor !== this.botSeat ? this.deck[order] : { suitIndex: -1, rank: -1 };
				nextGame = nextGame.handle_action({ type: 'draw', playerIndex: actor, order, ...identity });
			}
		}

		if (nextGame.state.strikes === 3)
			nextGame = nextGame.handle_action({ type: 'gameOver', playerIndex: actor, endCondition: END_CONDITION.STRIKEOUT });

		this.game = nextGame;
		this.currentPlayerIndex = this.game.state.nextPlayerIndex(this.currentPlayerIndex);
		this.turn++;
		this.turnPrepared = false;

		return {
			type: 'action-applied',
			score: this.game.state.score,
			strikes: this.game.state.strikes,
			turn: this.turn
		};
	}

	prepareTurn() {
		if (this.turn !== 0 && !this.turnPrepared) {
			this.game = this.game.handle_action({
				type: 'turn',
				num: this.turn,
				currentPlayerIndex: this.currentPlayerIndex
			});
			this.turnPrepared = true;
		}
	}
}

function validateNativeSelfPlayRequest({ deck, players, convention, level, variant }) {
	if (variant !== NO_VARIANT.name)
		throw new Error(`WillFlame native parity supports only ${NO_VARIANT.name}, got ${variant}.`);
	if (convention !== 'HGroup')
		throw new Error(`WillFlame native parity supports only HGroup, got ${convention}.`);
	if (!Number.isInteger(level) || level < 1)
		throw new Error(`Invalid HGroup level ${level}.`);
	if (!Array.isArray(players) || players.length < 2 || players.length > 5)
		throw new Error('WillFlame native parity supports 2 through 5 physical seats.');
	if (!Array.isArray(deck) || deck.length !== 50)
		throw new Error(`Expected a supplied 50-card Deck Order, got ${deck?.length}.`);
}

async function simulateNativeSelfPlay({ deck, players, convention, level, variant = NO_VARIANT.name }) {
	const { HGroup, State, ACTION, END_CONDITION, Utils } = await loadBotModules();

	validateNativeSelfPlayRequest({ deck, players, convention, level, variant });

	Utils.globalModify({ variant: NO_VARIANT, playerNames: players, cache: new Map() });

	let games = players.map((_, index) => {
		const game = new HGroup(new State(players, index, NO_VARIANT, {}), false, undefined, level);
		game.catchup = true;
		return game;
	});

	games = games.map((game) => {
		let newGame = game;
		for (let playerIndex = 0; playerIndex < players.length; playerIndex++) {
			for (let i = 0; i < game.state.handSize; i++) {
				const order = newGame.state.cardOrder + 1;
				const identity = playerIndex !== game.state.ourPlayerIndex ? deck[order] : { suitIndex: -1, rank: -1 };
				newGame = newGame.handle_action({ type: 'draw', playerIndex, order, ...identity });
			}
		}
		return newGame;
	});

	let currentPlayerIndex = 0;
	let turn = 0;
	const actions = [];

	while (games[0].state.endgameTurns !== 0 && games[0].state.strikes !== 3 && games[0].state.score !== games[0].state.maxScore) {
		if (turn !== 0) {
			games = games.map((game) => game.handle_action({
				type: 'turn',
				num: turn,
				currentPlayerIndex
			}));
		}

		const performAction = await games[currentPlayerIndex].take_action();
		const actionForLog = normalizePerformAction(performAction);
		actions.push(actionForLog);

		games = games.map((game) => {
			const state = game.state;
			const order = state.cardOrder + 1;
			const action = Utils.performToAction(state, performAction, currentPlayerIndex, deck);
			let newGame = game.handle_action(action);

			if (newGame.state.strikes === 3 || newGame.state.score === state.variant.suits.length * 5)
				return newGame;

			if ((action.type === 'play' || action.type === 'discard') && order < deck.length) {
				const identity = currentPlayerIndex !== state.ourPlayerIndex ? deck[order] : { suitIndex: -1, rank: -1 };
				newGame = newGame.handle_action({ type: 'draw', playerIndex: currentPlayerIndex, order, ...identity });
			}
			return newGame;
		});

		currentPlayerIndex = (currentPlayerIndex + 1) % players.length;
		turn++;
	}

	actions.push({
		type: ACTION.END_GAME,
		target: (currentPlayerIndex + players.length - 1) % players.length,
		value: games[0].state.endgameTurns === 0 ? END_CONDITION.NORMAL : END_CONDITION.STRIKEOUT
	});

	return {
		score: games[0].state.score,
		actions,
		deck,
		players,
		configuration: { variant, convention, level }
	};
}

function normalizePerformAction(action) {
	return {
		type: Number(action.type),
		target: Number(action.target ?? 0),
		value: Number(action.value ?? 0)
	};
}

function parseArgs(argv) {
	const args = { host: '127.0.0.1', port: 0, nativeSelfPlay: false };
	for (let i = 0; i < argv.length; i++) {
		const arg = argv[i];
		if (arg === '--native-self-play') {
			args.nativeSelfPlay = true;
		}
		else if (arg === '--host') {
			args.host = argv[++i];
		}
		else if (arg === '--port') {
			args.port = Number(argv[++i]);
		}
	}
	return args;
}

async function readStdin() {
	return new Promise((resolve, reject) => {
		let data = '';
		process.stdin.setEncoding('utf8');
		process.stdin.on('data', (chunk) => data += chunk);
		process.stdin.on('end', () => resolve(data));
		process.stdin.on('error', reject);
	});
}

async function main() {
	const args = parseArgs(process.argv.slice(2));
	if (args.nativeSelfPlay) {
		const request = JSON.parse(await readStdin());
		const result = await simulateNativeSelfPlay(request);
		process.stdout.write(`${JSON.stringify(result)}\n`);
		return;
	}

	const server = http.createServer();
	server.on('upgrade', (request, socket) => {
		try {
			if (activeSocket) {
				socket.write('HTTP/1.1 409 Conflict\r\nConnection: close\r\n\r\n');
				socket.destroy();
				return;
			}
			acceptWebSocket(request, socket);
		}
		catch (error) {
			socket.destroy(error);
		}
	});
	server.listen(args.port, args.host, () => {
		const address = server.address();
		console.log(`WillFlame adapter listening on ${address.address}:${address.port}`);
	});
}

function handleMessageFactory() {
	let botGame;
	return async function handleMessage(message, send) {
		try {
			const request = JSON.parse(message);
			if (request.type === 'game-start' || request.type === 'game_start') {
				botGame = new BotSeatGame({
					deck: request.deck,
					players: request.players,
					botSeat: Number(request.botSeat),
					convention: request.convention,
					level: Number(request.level)
				}, await loadBotModules());
				send({ type: 'game-started', botSeat: botGame.botSeat, level: Number(request.level) });
			}
			else if (request.type === 'action-request' || request.type === 'action_request') {
				if (!botGame)
					throw new Error('Call game-start before action-request.');
				send({ type: 'action', action: await botGame.takeAction() });
			}
			else if (request.type === 'action-notify' || request.type === 'action_notify') {
				if (!botGame)
					throw new Error('Call game-start before action-notify.');
				send(botGame.notifyAction(Number(request.actor), request.action));
			}
			else {
				throw new Error(`Unknown message type ${request.type}.`);
			}
		}
		catch (error) {
			send({ type: 'error', error: error instanceof Error ? error.message : String(error) });
		}
	};
}

function acceptWebSocket(request, socket) {
	const key = request.headers['sec-websocket-key'];
	if (typeof key !== 'string')
		throw new Error('Missing Sec-WebSocket-Key header.');

	const accept = crypto
		.createHash('sha1')
		.update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`)
		.digest('base64');

	socket.write([
		'HTTP/1.1 101 Switching Protocols',
		'Upgrade: websocket',
		'Connection: Upgrade',
		`Sec-WebSocket-Accept: ${accept}`,
		'\r\n'
	].join('\r\n'));
	activeSocket = socket;

	const handleMessage = handleMessageFactory();
	let buffer = Buffer.alloc(0);

	const send = (payload) => socket.write(encodeFrame(JSON.stringify(payload)));
	socket.on('data', (chunk) => {
		buffer = Buffer.concat([buffer, chunk]);
		while (true) {
			const decoded = decodeFrame(buffer);
			if (!decoded)
				break;
			buffer = buffer.subarray(decoded.consumed);
			if (decoded.opcode === 0x8) {
				socket.end(encodeCloseFrame());
				return;
			}
			if (decoded.opcode === 0x1)
				void handleMessage(decoded.payload.toString('utf8'), send);
		}
	});
	const clearActiveSocket = () => {
		if (activeSocket === socket)
			activeSocket = undefined;
	};
	socket.on('close', clearActiveSocket);
	socket.on('end', clearActiveSocket);
	socket.on('error', clearActiveSocket);
}

function decodeFrame(buffer) {
	if (buffer.length < 2)
		return undefined;
	const first = buffer[0];
	const second = buffer[1];
	const opcode = first & 0x0f;
	const masked = (second & 0x80) !== 0;
	let length = second & 0x7f;
	let offset = 2;

	if (length === 126) {
		if (buffer.length < offset + 2)
			return undefined;
		length = buffer.readUInt16BE(offset);
		offset += 2;
	}
	else if (length === 127) {
		if (buffer.length < offset + 8)
			return undefined;
		const bigLength = buffer.readBigUInt64BE(offset);
		if (bigLength > BigInt(Number.MAX_SAFE_INTEGER))
			throw new Error('WebSocket frame is too large.');
		length = Number(bigLength);
		offset += 8;
	}

	let mask;
	if (masked) {
		if (buffer.length < offset + 4)
			return undefined;
		mask = buffer.subarray(offset, offset + 4);
		offset += 4;
	}

	if (buffer.length < offset + length)
		return undefined;

	const payload = Buffer.from(buffer.subarray(offset, offset + length));
	if (masked) {
		for (let i = 0; i < payload.length; i++)
			payload[i] ^= mask[i % 4];
	}
	return { opcode, payload, consumed: offset + length };
}

function encodeFrame(message) {
	const payload = Buffer.from(message);
	let header;
	if (payload.length < 126) {
		header = Buffer.from([0x81, payload.length]);
	}
	else if (payload.length < 65536) {
		header = Buffer.alloc(4);
		header[0] = 0x81;
		header[1] = 126;
		header.writeUInt16BE(payload.length, 2);
	}
	else {
		header = Buffer.alloc(10);
		header[0] = 0x81;
		header[1] = 127;
		header.writeBigUInt64BE(BigInt(payload.length), 2);
	}
	return Buffer.concat([header, payload]);
}

function encodeCloseFrame() {
	return Buffer.from([0x88, 0x00]);
}

main().catch((error) => {
	console.error(error);
	process.exit(1);
});
