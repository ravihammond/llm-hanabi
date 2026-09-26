/**
 * Verify ordinary note rendering through the research batch endpoint.
 *
 * Run against a newly created unified session with no profiler process writing
 * competing notes. The runner deliberately makes one clue in that fixture.
 * Required environment: HANABI_LIVE_UNIFIED_JOIN_URL,
 * HANABI_LIVE_NOTES_CONTROL_BASE_URL, HANABI_LIVE_NOTES_SESSION_ID, and
 * HANABI_LIVE_ADMIN_TOKEN. Screenshots go to HANABI_LIVE_NOTES_SCREENSHOT_DIR
 * or a temporary directory. Browser plugin not available; use Playwright.
 */
import assert from "node:assert/strict";
import { mkdir, mkdtemp } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";

const { chromium } = createRequire(import.meta.url)("playwright");
const establishedFinesse = "[f][p1]";

/** Return a required setting without exposing its value in diagnostics. */
function requiredEnvironment(name) {
  const value = process.env[name];
  assert(value, `${name} is required.`);
  return value;
}

const joinURL = requiredEnvironment("HANABI_LIVE_UNIFIED_JOIN_URL");
const controlBaseURL = requiredEnvironment("HANABI_LIVE_NOTES_CONTROL_BASE_URL");
const sessionID = requiredEnvironment("HANABI_LIVE_NOTES_SESSION_ID");
const adminToken = requiredEnvironment("HANABI_LIVE_ADMIN_TOKEN");
const sessionURL = `${controlBaseURL.replace(/\/$/, "")}/research/sessions/${encodeURIComponent(sessionID)}`;
const screenshotDirectory = process.env.HANABI_LIVE_NOTES_SCREENSHOT_DIR
  ?? await mkdtemp(join(tmpdir(), "hanabi-profiler-notes-"));
await mkdir(screenshotDirectory, { recursive: true });

/** Read or update the real research API, retaining admin credentials in Node. */
async function controlRequest(suffix, payload) {
  const response = await fetch(`${sessionURL}/${suffix}`, {
    method: payload === undefined ? "GET" : "POST",
    headers: {
      Authorization: `Bearer ${adminToken}`,
      "Content-Type": "application/json",
    },
    body: payload === undefined ? undefined : JSON.stringify(payload),
    signal: AbortSignal.timeout(10_000),
  });
  const body = await response.text();
  assert(response.ok, `Research ${suffix} returned ${response.status}: ${body}`);
  return JSON.parse(body);
}

/** Read the browser's installed controller and hand orders without mutating it. */
async function controllerState(page) {
  return page.evaluate(() => ({
    tableID: globalThis.globals2.tableID,
    attemptID: globalThis.globals.researchAttemptID,
    controller: globalThis.state.unifiedController,
    hands: globalThis.state.ongoingGame.hands,
    path: globalThis.location.pathname,
  }));
}

/** Wait for server-delivered note strings to reach the current projection. */
async function waitForNotes(page, entries) {
  await page.waitForFunction(
    (expected) => expected.every(({ order, note }) => (
      globalThis.state.notes.ourNotes[order]?.text === note
    )),
    entries,
    { timeout: 10_000 },
  );
}

/** Inspect actual canvas nodes, including their effective visible state. */
async function cardMarkings(page, order) {
  return page.evaluate((cardOrder) => {
    const card = globalThis.globals.deck[cardOrder];
    const note = globalThis.state.notes.ourNotes[cardOrder];
    return {
      text: note.text,
      possibilities: note.possibilities,
      candidateSuits: note.possibilities.map(([suit]) => (
        globalThis.globals.variant.suits[suit].name
      )),
      finesseVisible: card.finesseBorder.isVisible(),
      trashVisible: card.trashcan.isVisible(),
      noteIndicatorVisible: card.noteIndicator.isVisible(),
      suitPipsVisible: [...card.suitPipsMap].filter(([, pip]) => (
        pip.isVisible()
      )).map(([suit]) => globalThis.globals.variant.suits[suit].name),
      rankPipsVisible: [...card.rankPipsMap].filter(([, pip]) => (
        pip.isVisible()
      )).map(([rank]) => rank),
    };
  }, order);
}

/** Select a seat using its existing interactive name frame. */
async function selectPerspective(page, seat) {
  const before = await controllerState(page);
  if (before.controller.viewedSeat === seat) {
    return;
  }
  await page.evaluate((selectedSeat) => {
    globalThis.globals.elements.nameFrames[selectedSeat].playerName.fire(
      "click", { evt: { button: 0 } },
    );
  }, seat);
  await page.waitForFunction(
    ({ selectedSeat, revision }) => (
      globalThis.state.unifiedController.viewedSeat === selectedSeat
      && globalThis.state.unifiedController.projectionRevision > revision
    ),
    { selectedSeat: seat, revision: before.controller.projectionRevision },
    { timeout: 10_000 },
  );
}

/** Deliver one actual batch and measure its browser-observed latency. */
async function updateNotes(page, fixture, observer, entries, viewed = true) {
  const started = performance.now();
  await controlRequest("notes", {
    expected_table_id: fixture.tableID,
    expected_attempt_id: fixture.attemptID,
    observer_seat: observer,
    notes: entries,
  });
  if (viewed) {
    await waitForNotes(page, entries);
  }
  return Math.round((performance.now() - started) * 100) / 100;
}

/** Assert the check was explicitly pointed at a fresh matching fixture. */
async function validateFixture(page) {
  const status = await controlRequest("status");
  const fixture = await controllerState(page);
  assert.equal(status.table_id, fixture.tableID, "Session and browser disagree.");
  assert.equal(status.attempt_id, fixture.attemptID, "Attempt identity differs.");
  assert.equal(status.actions.length, 0, "Use a fresh fixture without actions.");
  assert.equal(fixture.controller.liveBoundary, 0, "Fixture already advanced.");
  assert(fixture.hands.length >= 2 && fixture.hands.length <= 5);
  assert.equal(fixture.controller.finished, false);
  assert.equal(fixture.controller.viewedSeat, fixture.controller.currentTurnSeat);
  const existingNotes = await page.evaluate(() => (
    globalThis.state.notes.ourNotes.some((note) => note.text !== "")
  ));
  assert.equal(existingNotes, false, "Use a fixture without existing notes.");
  return fixture;
}

/** Verify candidates, purple mapping, established finesse, and the trash icon. */
async function verifyInitialMarkings(page, orders) {
  const candidates = await cardMarkings(page, orders.candidates);
  assert.deepEqual(candidates.possibilities, [[0, 1], [1, 2]]);
  assert.deepEqual(candidates.suitPipsVisible, ["Red", "Yellow"]);
  assert.deepEqual(candidates.rankPipsVisible, [1, 2]);
  assert(candidates.noteIndicatorVisible, "Candidate note indicator is hidden.");
  // The established finesse supplies the purple-one candidate and border.
  const finesse = await cardMarkings(page, orders.finesse);
  assert.equal(finesse.text, establishedFinesse);
  assert.deepEqual(finesse.possibilities, [[3, 1]]);
  assert.deepEqual(finesse.candidateSuits, ["Purple"]);
  assert.deepEqual(finesse.rankPipsVisible, [1]);
  assert(finesse.finesseVisible, "Finesse border did not render.");
  assert(finesse.noteIndicatorVisible, "Finesse note indicator is hidden.");
  const trash = await cardMarkings(page, orders.trash);
  assert(trash.trashVisible, "Known-trash icon did not render.");
  const purple = await cardMarkings(page, orders.otherHand);
  assert.deepEqual(purple.candidateSuits, ["Purple"]);
  assert(purple.noteIndicatorVisible, "Other-hand note did not render.");
  return { candidates, finesse, trash, purple };
}

/** Prove the same physical card uses separate ordinary observer notebooks. */
async function verifyPerspectives(page, fixture, observer, nextSeat, orders) {
  await selectPerspective(page, nextSeat);
  const hidden = await cardMarkings(page, orders.finesse);
  assert.equal(hidden.text, "");
  assert.equal(hidden.finesseVisible, false);
  assert.equal(hidden.noteIndicatorVisible, false);
  const entries = [{ order: orders.otherHand, note: "[f] [r1,y1,g1,p1,b1]" }];
  await updateNotes(page, fixture, nextSeat, entries);
  assert((await cardMarkings(page, orders.otherHand)).finesseVisible);
  await selectPerspective(page, observer);
  await waitForNotes(page, [{ order: orders.otherHand, note: "p1" }]);
  assert((await cardMarkings(page, orders.finesse)).finesseVisible);
}

/** Clear included cards while retaining the ordinary note on an omitted card. */
async function verifyClearing(page, fixture, observer, orders) {
  const entries = [orders.candidates, orders.finesse, orders.trash].map(
    (order) => ({ order, note: "" }),
  );
  const latency = await updateNotes(page, fixture, observer, entries);
  for (const entry of entries) {
    const markings = await cardMarkings(page, entry.order);
    assert.equal(markings.finesseVisible, false, "A stale finesse border remains.");
    assert.equal(markings.trashVisible, false, "A stale trash icon remains.");
    assert.equal(markings.noteIndicatorVisible, false, "A stale note remains.");
  }
  const candidates = await cardMarkings(page, orders.candidates);
  assert.equal(candidates.suitPipsVisible.length, 5, "Suit pips stayed narrowed.");
  assert.deepEqual(candidates.rankPipsVisible, [1, 2, 3, 4, 5]);
  assert.equal((await cardMarkings(page, orders.otherHand)).text, "p1");
  return latency;
}

/** Make a normal legal rank clue through the controller's existing connection. */
async function giveRankClue(page) {
  await page.evaluate(() => {
    const state = globalThis.state;
    const controller = state.unifiedController;
    const actor = controller.currentTurnSeat;
    const target = (actor + 1) % state.metadata.playerNames.length;
    const card = state.ongoingGame.deck[state.ongoingGame.hands[target][0]];
    globalThis.globals2.conn.send("action", {
      tableID: globalThis.globals2.tableID,
      type: 3,
      target,
      value: card.rank,
      expectedActorSeat: actor,
      expectedLiveBoundary: controller.liveBoundary,
      expectedProjectionRevision: controller.projectionRevision,
    });
  });
}

/** Deliver during the real follow delay and retain the next seat's own notes. */
async function verifyRotation(page, fixture, observer, nextSeat, orders) {
  await giveRankClue(page);
  await page.waitForFunction(() => (
    globalThis.state.unifiedController.liveBoundary === 1
    && globalThis.state.unifiedController.pendingFollowToken > 0
  ), null, { timeout: 10_000 });
  const entries = [{ order: orders.candidates, note: "g1,p2" }];
  const latency = await updateNotes(page, fixture, observer, entries);
  const duringDelay = await controllerState(page);
  assert.equal(duringDelay.controller.viewedSeat, observer,
    "Notes did not arrive independently of the 1.5-second rotation delay.");
  assert.deepEqual((await cardMarkings(page, orders.candidates)).rankPipsVisible,
    [1, 2]);
  await page.screenshot({ path: join(screenshotDirectory, "during-rotation.png") });
  await page.waitForFunction((seat) => (
    globalThis.state.unifiedController.viewedSeat === seat
    && globalThis.state.unifiedController.currentTurnSeat === seat
  ), nextSeat, { timeout: 10_000 });
  await waitForNotes(page, [{ order: orders.otherHand, note: "[f] [r1,y1,g1,p1,b1]" }]);
  assert.equal((await cardMarkings(page, orders.candidates)).text, "");
  await selectPerspective(page, observer);
  await waitForNotes(page, entries);
  return latency;
}

const launchOptions = { headless: true };
if (process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL) {
  launchOptions.channel = process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL;
}
if (process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH) {
  launchOptions.executablePath = process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH;
}
const browser = await chromium.launch(launchOptions);
const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
const page = await context.newPage();
const errors = [];
const warnings = [];
page.on("pageerror", (error) => errors.push(error.message));
page.on("console", (message) => {
  if (message.type() === "error") errors.push(message.text());
  if (message.type() === "warning") warnings.push(message.text());
});

try {
  await page.goto(joinURL, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => (
    globalThis.globals2?.currentScreen === 3
    && globalThis.state?.unifiedController?.projectionInstalled
    && document.querySelectorAll("#game canvas").length > 0
  ), null, { timeout: 30_000 });
  const title = await page.title();
  assert.match(title, /hanab/i);
  assert.match(new URL(page.url()).pathname, /^\/unified-game\/\d+$/);
  assert.equal(await page.locator("vite-error-overlay, nextjs-portal").count(), 0);
  const fixture = await validateFixture(page);
  const observer = fixture.controller.viewedSeat;
  const nextSeat = (observer + 1) % fixture.hands.length;
  const orders = {
    candidates: fixture.hands[observer][0],
    finesse: fixture.hands[observer][1],
    trash: fixture.hands[observer][2],
    otherHand: fixture.hands[nextSeat][0],
  };
  const entries = [
    { order: orders.candidates, note: "r1,y2" },
    { order: orders.finesse, note: establishedFinesse },
    { order: orders.trash, note: "trash" },
    { order: orders.otherHand, note: "p1" },
  ];
  const updateMilliseconds = await updateNotes(page, fixture, observer, entries);
  const markings = await verifyInitialMarkings(page, orders);
  await page.screenshot({ path: join(screenshotDirectory, "annotated.png") });
  await verifyPerspectives(page, fixture, observer, nextSeat, orders);
  const clearMilliseconds = await verifyClearing(page, fixture, observer, orders);
  await page.screenshot({ path: join(screenshotDirectory, "cleared.png") });
  const rotationMilliseconds = await verifyRotation(page, fixture, observer, nextSeat, orders);
  assert.deepEqual(errors, [], "Browser reported application errors.");
  console.log(JSON.stringify({
    title,
    path: new URL(page.url()).pathname,
    playerCount: fixture.hands.length,
    markings,
    updateMilliseconds,
    clearMilliseconds,
    rotationMilliseconds,
    warnings,
    screenshotDirectory,
  }, null, 2));
} catch (error) {
  await page.screenshot({ path: join(screenshotDirectory, "failure.png") });
  console.error(`Browser evidence: ${screenshotDirectory}`);
  throw error;
} finally {
  await browser.close();
}
