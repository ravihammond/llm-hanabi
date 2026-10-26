/** Verify automatic seed-zero reports using a captured real launcher URL. */
import assert from "node:assert/strict";
import { readFile, mkdir } from "node:fs/promises";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const launchURL = (await readFile(process.argv[2], "utf8")).trim();
const evidence = process.argv[3];
assert(evidence, "Pass a screenshot directory after the captured launcher URL file.");
await mkdir(evidence, { recursive: true });

/** Send one ordinary controller action with the current authority guards. */
async function act(page, action) {
  await page.evaluate((selected) => {
    const controller = globalThis.state.unifiedController;
    globalThis.globals2.conn.send("action", {
      ...selected,
      tableID: globalThis.globals2.tableID,
      expectedActorSeat: controller.currentTurnSeat,
      expectedLiveBoundary: controller.liveBoundary,
      expectedProjectionRevision: controller.projectionRevision,
    });
  }, action);
}

/** Read Bob's visible notebook entries and rendered rank candidates. */
async function bobCards(page) {
  return page.evaluate(() => globalThis.state.ongoingGame.hands[1].map((order) => ({
    order,
    note: globalThis.state.notes.ourNotes[order].text,
    ranks: [...globalThis.globals.deck[order].rankPipsMap]
      .filter(([, pip]) => pip.isVisible()).map(([rank]) => rank),
    trashVisible: globalThis.globals.deck[order].trashcan.isVisible(),
  })).sort((left, right) => left.order - right.order));
}

/** Wait for the real cached worker report to reach the viewed notebook. */
async function waitForBelief(page, seat, order, note) {
  await page.waitForFunction((expected) => (
    globalThis.state.unifiedController.viewedSeat === expected.seat
    && globalThis.state.notes.ourNotes[expected.order]?.text === expected.note
  ), { seat, order, note }, { timeout: 600_000 });
}

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
page.on("console", (message) => {
  if (message.type() === "error") errors.push(message.text());
});
try {
  await page.goto(launchURL);
  await page.waitForFunction(() => (
    globalThis.state?.unifiedController?.projectionInstalled
    && globalThis.state.unifiedController.liveBoundary === 0
  ));
  assert.equal(await page.title(), "Hanabi");
  assert.match(new URL(page.url()).pathname, /^\/unified-game\/\d+$/);
  await act(page, { type: 3, target: 1, value: 1 });
  console.log("Waiting for Bob's automatic turn-1 report.");
  await waitForBelief(page, 1, 7, "r1,y1,g1,p1,b1");
  const turnOne = await bobCards(page);
  assert.deepEqual(turnOne.map((card) => card.note), ["", "", "r1,y1,g1,p1,b1", "r1,y1,g1,p1,b1"]);
  assert.deepEqual(turnOne.slice(2).map((card) => card.ranks), [[1], [1]]);
  await page.screenshot({ path: `${evidence}/bob-turn-1.png` });
  await act(page, { type: 0, target: 7 });
  console.log("Waiting for Cathy's automatic turn-2 report.");
  await waitForBelief(page, 2, 6, "r1,y1,p1,b1");
  const turnTwo = await bobCards(page);
  assert.deepEqual(turnTwo.map((card) => card.order), [4, 5, 6, 20]);
  assert.deepEqual(turnTwo.map((card) => card.note), ["", "", "r1,y1,p1,b1", ""]);
  assert(turnTwo.every((card) => !card.trashVisible));
  await page.screenshot({ path: `${evidence}/cathy-turn-2.png` });
  await page.evaluate(() => globalThis.globals.elements.nameFrames[1].playerName.fire(
    "click", { evt: { button: 0 } },
  ));
  await waitForBelief(page, 1, 6, "r1,y1,g1,p1,b1");
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ turnOne, turnTwo, savedBobPerspective: true, errors }));
} finally {
  await browser.close();
}
