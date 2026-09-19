import assert from 'node:assert/strict';
import https from 'node:https';
import { syncBuiltinESMExports } from 'node:module';
import { test } from 'node:test';

test('Willflame initializes the local game variant without internet requests', async () => {
  const originalGet = https.get;
  https.get = () => {
    throw new Error('Willflame initialization attempted an internet request');
  };
  syncBuiltinESMExports();
  try {
    const { getVariant } = await import('../../../third_party/willflame-bot/src/variants.js');
    const variant = await getVariant('No Variant');
    assert.deepEqual(variant.suits, ['Red', 'Yellow', 'Green', 'Blue', 'Purple']);
    assert.deepEqual(variant.shortForms, ['r', 'y', 'g', 'b', 'p']);
    const { Bot } = await import('../../../third_party/willflame-bot/src/command-handler.ts');
    const bot = new Bot({}, false);
    const commands = [];
    bot.sendCmd = (command, payload) => commands.push({ command, payload });
    await bot.handle_msg('init', {
      tableID: 1,
      playerNames: ['Ravi', 'Willflame 1', 'Willflame 2', 'Willflame 3'],
      ourPlayerIndex: 1,
      options: { variantName: 'No Variant' },
    });
    assert.equal(bot.game.state.numPlayers, 4);
    assert.deepEqual(commands, [{ command: 'getGameInfo2', payload: { tableID: 1 } }]);
  } finally {
    https.get = originalGet;
    syncBuiltinESMExports();
  }
});
