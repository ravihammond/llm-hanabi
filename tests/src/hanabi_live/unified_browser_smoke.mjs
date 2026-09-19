import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const joinURL = process.env.HANABI_LIVE_UNIFIED_JOIN_URL;
if (!joinURL) {
  throw new Error("HANABI_LIVE_UNIFIED_JOIN_URL is required.");
}

const launchOptions = { headless: true };
if (process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL) {
  launchOptions.channel = process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL;
}
if (process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH) {
  launchOptions.executablePath = process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH;
}

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

async function controllerState(page) {
  return page.evaluate(() => {
    const state = globalThis.state;
    return {
      url: globalThis.location.href,
      path: globalThis.location.pathname,
      tableID: globalThis.globals2?.tableID,
      currentScreen: globalThis.globals2?.currentScreen,
      playerNames: state?.metadata?.playerNames,
      ourPlayerIndex: state?.metadata?.ourPlayerIndex,
      playing: state?.playing,
      shadowing: state?.shadowing,
      controller: state?.unifiedController,
      replayActive: state?.replay?.active,
      displayedBoundary: state?.replay?.active
        ? state.replay.segment : state?.unifiedController?.liveBoundary,
      retainedBoundary: state?.ongoingGame?.turn?.segment,
      canvasCount: document.querySelectorAll("#game canvas").length,
    };
  });
}

async function giveRankClue(page) {
  const request = await page.evaluate(() => {
    const state = globalThis.state;
    const controller = state.unifiedController;
    const actor = controller.currentTurnSeat;
    const target = (actor + 1) % state.metadata.playerNames.length;
    const card = state.ongoingGame.deck[state.ongoingGame.hands[target][0]];
    const elements = globalThis.globals.elements;
    elements.clueTargetButtonGroup.list
      .find((button) => button.targetPlayerIndex === target).fire("click");
    elements.rankClueButtons
      .find((button) => button.clue.value === card.rank).fire("click");
    return {
      tableID: globalThis.globals2.tableID,
      type: 3,
      target,
      value: card.rank,
      expectedActorSeat: actor,
      expectedLiveBoundary: controller.liveBoundary,
      expectedProjectionRevision: controller.projectionRevision,
    };
  });
  await page.waitForFunction(() => Date.now() - globalThis.globals.UIClickTime >= 1000);
  await page.evaluate(() => globalThis.globals.elements.giveClueButton.fire("click"));
  await page.waitForFunction(
    ({ expectedLiveBoundary }) => (
      globalThis.state.unifiedController.liveBoundary === expectedLiveBoundary + 1
      && globalThis.state.unifiedController.viewedSeat
        === globalThis.state.unifiedController.currentTurnSeat
    ),
    request,
    { timeout: 15_000 },
  );
  return request;
}

async function selectPerspective(page, viewedSeat) {
  const before = await controllerState(page);
  await page.evaluate((seat) => {
    const frame = globalThis.globals.elements.nameFrames[seat];
    if (!frame) {
      throw new Error(`No name frame exists for seat ${seat}.`);
    }
    frame.playerName.fire("click", { evt: { button: 0 } });
  }, viewedSeat);
  await page.waitForFunction(
    ({ seat, revision }) => (
      globalThis.state.unifiedController?.viewedSeat === seat
      && globalThis.state.unifiedController.projectionRevision > revision
    ),
    {
      seat: viewedSeat,
      revision: before.controller.projectionRevision,
    },
    { timeout: 15_000 },
  );
  return controllerState(page);
}

const browser = await chromium.launch(launchOptions);
const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
const page = await context.newPage();
const sockets = [];
const pageErrors = [];
const mainFrameNavigationEvents = [];
let mainDocumentRequests = 0;

page.on("websocket", (socket) => sockets.push(socket));
page.on("pageerror", (error) => pageErrors.push(error.message));
page.on("console", (message) => {
  if (message.type() === "error") {
    console.log(`[browser:console:error] ${message.text()}`);
  }
});
page.on("framenavigated", (frame) => {
  if (frame === page.mainFrame()) {
    mainFrameNavigationEvents.push(frame.url());
  }
});
page.on("request", (request) => {
  if (request.isNavigationRequest() && request.frame() === page.mainFrame()) {
    mainDocumentRequests += 1;
  }
});

try {
  await page.goto(joinURL, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(
    () => (
      globalThis.globals2?.currentScreen === 3
      && globalThis.state?.unifiedController?.projectionInstalled === true
      && globalThis.state.metadata.playerNames.length === 5
      && document.querySelectorAll("#game canvas").length > 0
    ),
    null,
    { timeout: 30_000 },
  );

  const initial = await controllerState(page);
  const initialPath = initial.path;
  const initialDocumentRequestCount = mainDocumentRequests;
  const documentIdentity = await page.evaluate(() => {
    globalThis.__unifiedSmokeDocumentIdentity = crypto.randomUUID();
    return globalThis.__unifiedSmokeDocumentIdentity;
  });
  assert(context.pages().length === 1, "Unified mode opened more than one page.");
  assert(sockets.length === 1, `Expected one WebSocket, observed ${sockets.length}.`);
  assert(
    /^\/unified-game\/\d+$/.test(initial.path),
    `Unified bearer did not land on its distinct route: ${initial.url}`,
  );
  assert(
    JSON.stringify(initial.playerNames) === JSON.stringify([
      "Alice",
      "Bob",
      "Cathy",
      "Donald",
      "Emily",
    ]),
    `Unexpected unified player names: ${JSON.stringify(initial.playerNames)}`,
  );
  assert(initial.playing === false && initial.shadowing === true, "Unified session was disguised as a player.");
  assert(initial.controller.protocolCapability === "unified_manual_v1", "Unified capability was not negotiated.");
  assert(initial.controller.capabilities.canAct === true, "Initial current-turn projection could not act.");
  await page.evaluate(() => globalThis.globals.elements.replayButton.fire("click"));
  assert((await controllerState(page)).replayActive === true, "Replay did not open before the first move.");

  const hover = await page.evaluate(() => {
    const frame = globalThis.globals.elements.nameFrames[2];
    frame.playerName.fire("mouseenter");
    const hovered = {
      pointerCursor: document.querySelector("#game").classList.contains("game-cursor-pointer"),
      cursor: getComputedStyle(document.querySelector("#game")).cursor,
      fill: frame.playerName.fill(),
    };
    frame.playerName.fire("mouseleave");
    return hovered;
  });
  // Selectable names point; draggable cards use the distinct grab cursor.
  assert(
    hover.pointerCursor && hover.cursor === "pointer" && hover.fill === "#ffdf00",
    `Cathy hover was not interactive: ${JSON.stringify(hover)}`,
  );

  const cathy = await selectPerspective(page, 2);
  assert(cathy.replayActive === true, "A projection refresh closed Replay at the live boundary.");
  await page.evaluate(() => globalThis.globals.elements.replayExitButton.fire("click"));
  assert(cathy.displayedBoundary === cathy.controller.liveBoundary, "Perspective selection moved the history boundary.");
  assert(cathy.controller.capabilities.canAct === false, "Off-turn Cathy projection could act.");
  const privacy = await page.evaluate(() => {
    const state = globalThis.state;
    const viewedSeat = state.unifiedController.viewedSeat;
    const hidden = state.ongoingGame.hands[viewedSeat].map((order) => state.ongoingGame.deck[order]);
    const visibleSeat = viewedSeat === 0 ? 1 : 0;
    const visible = state.ongoingGame.hands[visibleSeat].map((order) => state.ongoingGame.deck[order]);
    return {
      hidden: hidden.every((card) => (card.suitIndex === null || card.suitIndex < 0) && (card.rank === null || card.rank < 0)),
      visible: visible.every((card) => card.suitIndex >= 0 && card.rank >= 1),
    };
  });
  assert(privacy.hidden && privacy.visible, `Server projection leaked or over-scrubbed cards: ${JSON.stringify(privacy)}`);

  const activeSeat = cathy.controller.currentTurnSeat;
  await selectPerspective(page, activeSeat);
  const action = await giveRankClue(page);
  await giveRankClue(page);
  await giveRankClue(page);
  const followed = await controllerState(page);
  assert(followed.controller.liveBoundary === 3, `Accepted actions did not advance the live boundary: ${JSON.stringify(followed)}`);
  assert(followed.controller.capabilities.canAct === true, "Automatic turn following did not restore action capability.");

  await page.keyboard.down("ArrowLeft");
  await page.keyboard.down("ArrowLeft");
  await page.keyboard.up("ArrowLeft");
  const repeated = await controllerState(page);
  assert(repeated.displayedBoundary === 1, "Repeated Left did not move 3 → 2 → 1 locally.");
  assert(repeated.controller.projectionRevision === followed.controller.projectionRevision, "Local navigation requested a projection.");
  assert(repeated.retainedBoundary === 3, "Moving backward discarded retained history.");
  await page.keyboard.press("ArrowLeft");
  await page.waitForFunction(
    () => globalThis.state.replay.segment === 0,
    null,
    { timeout: 15_000 },
  );
  const rewound = await controllerState(page);
  assert(rewound.replayActive === true, "Unified replay navigation did not enter history mode.");
  const historicalCathy = await selectPerspective(page, 2);
  assert(historicalCathy.displayedBoundary === 0, "Cathy selection lost the shared history boundary.");
  assert(historicalCathy.controller.liveBoundary === 3, "Perspective selection changed the authoritative game boundary.");
  assert(historicalCathy.retainedBoundary === 3, "Seat selection did not retain history through live.");

  const noteRequest = await page.evaluate(() => {
    const state = globalThis.state;
    const controller = state.unifiedController;
    return {
      tableID: globalThis.globals2.tableID,
      order: state.ongoingGame.hands[controller.viewedSeat][0],
      note: "Cathy-only note",
      expectedViewedSeat: controller.viewedSeat,
      expectedProjectionRevision: controller.projectionRevision,
    };
  });
  await page.evaluate((request) => globalThis.globals2.conn.send("note", request), noteRequest);
  await page.waitForFunction(
    ({ revision, order }) => (
      globalThis.state.unifiedController.projectionRevision > revision
      && globalThis.state.notes.ourNotes[order]?.text === "Cathy-only note"
    ),
    {
      revision: historicalCathy.controller.projectionRevision,
      order: noteRequest.order,
    },
    { timeout: 15_000 },
  );
  assert((await controllerState(page)).displayedBoundary === 0, "Background note update moved the local cursor.");
  const aliceNotes = await selectPerspective(page, 0);
  const aliceNote = await page.evaluate((order) => globalThis.state.notes.ourNotes[order]?.text ?? "", noteRequest.order);
  assert(aliceNote === "", `Cathy note leaked into Alice's projection: ${aliceNote}`);
  const cathyNotes = await selectPerspective(page, 2);
  const restoredNote = await page.evaluate((order) => globalThis.state.notes.ourNotes[order]?.text ?? "", noteRequest.order);
  assert(restoredNote === "Cathy-only note", `Cathy note was not persistent: ${restoredNote}`);
  assert(cathyNotes.displayedBoundary === aliceNotes.displayedBoundary, "Note projection switching moved history.");

  await page.keyboard.press("End");
  await page.waitForFunction(
    () => !globalThis.state.replay.active,
    null,
    { timeout: 15_000 },
  );
  const liveAgain = await controllerState(page);
  assert(liveAgain.displayedBoundary === 3 && liveAgain.controller.viewedSeat === 2, "Returning live changed seats or lost retained history.");
  const turnOwner = await selectPerspective(page, liveAgain.controller.currentTurnSeat);
  assert(turnOwner.controller.capabilities.canAct === true, "Returning to the turn owner did not enable actions.");

  const beforeDuplicate = await controllerState(page);
  await page.evaluate((request) => globalThis.globals2.conn.send("action", request), action);
  await page.waitForTimeout(500);
  const afterDuplicate = await controllerState(page);
  assert(
    afterDuplicate.controller.liveBoundary === beforeDuplicate.controller.liveBoundary
      && afterDuplicate.controller.projectionRevision === beforeDuplicate.controller.projectionRevision,
    "A delayed duplicate action mutated the next turn.",
  );

  await page.evaluate(() => globalThis.globals2.conn.send("tableTerminate", {
    tableID: globalThis.globals2.tableID,
  }));
  await page.waitForFunction(
    () => globalThis.state.unifiedController?.finished === true,
    null,
    { timeout: 15_000 },
  );
  const terminal = await controllerState(page);
  assert(terminal.controller.currentTurnSeat === -1, "Terminal projection retained a turn owner.");
  assert(terminal.controller.capabilities.canTerminate === false, "Terminal projection retained termination authority.");
  assert(terminal.path === initialPath, "Termination navigated away from the unified surface.");

  await page.evaluate(() => globalThis.globals2.conn.send("researchRestart", {
    tableID: globalThis.globals2.tableID,
    restartKind: "same_seed",
  }));
  await page.waitForFunction(
    (terminalRevision) => (
      globalThis.state.unifiedController?.finished === false
      && globalThis.state.unifiedController.projectionRevision > terminalRevision
      && globalThis.state.unifiedController.liveBoundary === 0
      && globalThis.state.unifiedController.viewedSeat
        === globalThis.state.unifiedController.currentTurnSeat
    ),
    terminal.controller.projectionRevision,
    { timeout: 30_000 },
  );

  const restarted = await controllerState(page);
  const finalDocumentIdentity = await page.evaluate(
    () => globalThis.__unifiedSmokeDocumentIdentity,
  );
  assert(restarted.controller.capabilities.canRestart === true, "Restarted unified controller lost restart authority.");
  assert(restarted.path === initialPath, "Restart navigated away from the unified surface.");
  assert(
    mainDocumentRequests === initialDocumentRequestCount
      && finalDocumentIdentity === documentIdentity,
    `A unified operation replaced the document: ${JSON.stringify(mainFrameNavigationEvents)}`,
  );
  assert(sockets.length === 1 && !sockets[0].isClosed(), `Unified operations replaced the WebSocket: ${sockets.length}.`);
  assert(context.pages().length === 1, "Unified operations opened another browser tab.");
  assert(pageErrors.length === 0, `Browser page errors: ${JSON.stringify(pageErrors)}`);

  if (process.env.HANABI_LIVE_UNIFIED_SCREENSHOT) {
    await page.screenshot({
      path: process.env.HANABI_LIVE_UNIFIED_SCREENSHOT,
      fullPage: true,
    });
  }
  console.log(JSON.stringify({ initial, followed, rewound, terminal, restarted }, null, 2));
} finally {
  await browser.close();
}
