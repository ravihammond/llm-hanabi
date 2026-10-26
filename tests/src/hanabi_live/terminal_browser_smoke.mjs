import fs from "node:fs";
import { pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const launchURL = process.argv[2];
const repositoryRoot = process.env.HANABI_LIVE_TERMINAL_REPO_ROOT;
const resultPath = process.env.HANABI_LIVE_TERMINAL_RESULT;
const screenshotPath = process.env.HANABI_LIVE_TERMINAL_SCREENSHOT;
const RESIZE_CASES = [
  {
    direction: "top",
    cursor: "ns-resize",
    drag: { x: 0, y: 12 },
    expected: { x: 0, y: 12, width: 0, height: -12 },
  },
  {
    direction: "top-right",
    cursor: "nesw-resize",
    drag: { x: -12, y: 12 },
    expected: { x: 0, y: 12, width: -12, height: -12 },
  },
  {
    direction: "right",
    cursor: "ew-resize",
    drag: { x: -12, y: 0 },
    expected: { x: 0, y: 0, width: -12, height: 0 },
  },
  {
    direction: "bottom-right",
    cursor: "nwse-resize",
    drag: { x: -12, y: -12 },
    expected: { x: 0, y: 0, width: -12, height: -12 },
  },
  {
    direction: "bottom",
    cursor: "ns-resize",
    drag: { x: 0, y: -12 },
    expected: { x: 0, y: 0, width: 0, height: -12 },
  },
  {
    direction: "bottom-left",
    cursor: "nesw-resize",
    drag: { x: 12, y: -12 },
    expected: { x: 12, y: 0, width: -12, height: -12 },
  },
  {
    direction: "left",
    cursor: "ew-resize",
    drag: { x: 12, y: 0 },
    expected: { x: 12, y: 0, width: -12, height: 0 },
  },
  {
    direction: "top-left",
    cursor: "nwse-resize",
    drag: { x: 12, y: 12 },
    expected: { x: 12, y: 12, width: -12, height: -12 },
  },
];
/** Fail the browser check with a readable behavioral assertion. */
export function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

/** Configure an owned headless browser using optional smoke-test overrides. */
function browserLaunchOptions() {
  const options = { headless: true };
  if (process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL) {
    options.channel = process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL;
  }
  if (process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH) {
    options.executablePath = process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH;
  }
  return options;
}

/** Read the rows actually rendered in the production terminal. */
export async function terminalText(page) {
  return page.locator("#local-terminal-panel .xterm-rows").textContent();
}

/** Wait until production xterm renders the requested report text. */
export async function waitForTerminalText(page, expected) {
  await page.waitForFunction(
    (text) => document.querySelector("#local-terminal-panel .xterm-rows")
      ?.textContent?.includes(text) === true,
    expected,
    { timeout: 15_000 },
  );
}

/** Type through the real terminal input and submit one command. */
export async function sendCommand(page, command) {
  const input = page.locator("#local-terminal-panel .xterm-helper-textarea");
  await input.focus();
  await page.keyboard.type(command);
  await page.keyboard.press("Enter");
}

/** Submit a shell command and return its rendered output after the marker appears. */
async function runCommand(page, command, expected) {
  await sendCommand(page, command);
  await waitForTerminalText(page, expected);
  return terminalText(page);
}

/** Drag the terminal header left and verify the panel follows the pointer. */
async function dragPanel(page) {
  const before = await page.locator("#local-terminal-panel").boundingBox();
  const header = await page.locator(".local-terminal-header").boundingBox();
  assert(before && header, "terminal geometry was unavailable before dragging");
  await page.mouse.move(header.x + 80, header.y + header.height / 2);
  await page.mouse.down();
  await page.mouse.move(header.x - 20, header.y + header.height / 2 + 20, { steps: 5 });
  await page.mouse.up();
  const after = await page.locator("#local-terminal-panel").boundingBox();
  assert(
    after && after.x < before.x - 50,
    `terminal panel did not drag left: ${JSON.stringify({ before, header, after })}`,
  );
  return after;
}

/** Exercise all eight resize handles and verify their expected geometry changes. */
async function resizePanel(page, before) {
  let current = before;
  for (const resizeCase of RESIZE_CASES) {
    const locator = page.locator(`[data-direction="${resizeCase.direction}"]`);
    const handle = await locator.boundingBox();
    assert(handle, `${resizeCase.direction} resize handle was unavailable`);
    const startX = handle.x + handle.width / 2;
    const startY = handle.y + handle.height / 2;
    await page.mouse.move(startX, startY);
    const cursor = await locator.evaluate((element) => getComputedStyle(element).cursor);
    assert(cursor === resizeCase.cursor, `${resizeCase.direction} cursor was ${cursor}`);
    await page.mouse.down();
    await page.mouse.move(
      startX + resizeCase.drag.x,
      startY + resizeCase.drag.y,
      { steps: 5 },
    );
    await page.mouse.up();
    const after = await page.locator("#local-terminal-panel").boundingBox();
    assert(after, `terminal geometry was unavailable after ${resizeCase.direction} resize`);
    const actual = {
      x: after.x - current.x,
      y: after.y - current.y,
      width: after.width - current.width,
      height: after.height - current.height,
    };
    for (const [property, expected] of Object.entries(resizeCase.expected)) {
      assert(
        Math.abs(actual[property] - expected) < 2,
        `${resizeCase.direction} ${property} delta was ${actual[property]}, expected ${expected}`,
      );
    }
    current = after;
  }
  return current;
}

/** Verify the terminal overlays the game without exposing its bridge capability. */
async function assertInitialOverlay(page, capability) {
  await page.waitForFunction(
    () => document.querySelectorAll("#game canvas").length > 0,
    null,
    { timeout: 30_000 },
  );
  await page.locator("#local-terminal-panel").waitFor({ state: "visible" });
  const box = await page.locator("#local-terminal-panel").boundingBox();
  assert(box, "terminal panel has no visible rectangle");
  assert(Math.abs(box.height - 864) < 12, `terminal was not 90vh high: ${box.height}`);
  assert(box.x + box.width > 1410, "terminal did not start on the right side");
  const zIndex = await page.locator("#local-terminal-panel").evaluate(
    (element) => Number(getComputedStyle(element).zIndex),
  );
  assert(zIndex > 99999, `terminal did not overlay game UI: ${zIndex}`);
  assert(!page.url().includes(capability), "terminal capability leaked into Hanabi URL");
}

/** Verify ANSI true-color output uses the requested rendered foreground color. */
async function assertTrueColor(page) {
  const color = await page.waitForFunction(() => {
    const spans = [...document.querySelectorAll("#local-terminal-panel .xterm-rows span")];
    const marker = spans.find((span) => span.textContent?.includes("__COLOR__"));
    return marker === undefined ? false : getComputedStyle(marker).color;
  });
  assert(await color.jsonValue() === "rgb(1, 2, 3)", "xterm did not render true color");
}

/** Verify terminal input does not reach document handlers or game shortcuts. */
async function assertShortcutIsolation(page) {
  await page.evaluate(() => {
    globalThis.__terminalSmokeDocumentKeys = 0;
    document.addEventListener("keydown", () => {
      globalThis.__terminalSmokeDocumentKeys += 1;
    });
  });
  await page.locator(".xterm-helper-textarea").focus();
  await page.keyboard.down("Space");
  const shortcutState = await page.evaluate(() => ({
    documentKeys: globalThis.__terminalSmokeDocumentKeys,
    globalEmpathy: globalThis.globals.globalEmpathyEnabled,
  }));
  await page.keyboard.up("Space");
  assert(shortcutState.documentKeys === 0, "terminal key reached document handlers");
  assert(shortcutState.globalEmpathy === false, "terminal key fired a game shortcut");
}

/** Verify shell identity, output, keyboard isolation, dragging, and PTY resizing. */
async function exerciseTerminal(page, capability) {
  await assertInitialOverlay(page, capability);
  await runCommand(page, "printf '__PWD__%s\\n' \"$PWD\"", `__PWD__${repositoryRoot}`);
  const pidOutput = await runCommand(
    page,
    "printf '__PI%s__%s\\n' D \"$$\"",
    "__PID__",
  );
  const pidMatch = pidOutput.match(/__PID__(\d+)/);
  assert(pidMatch, `shell PID was not printed: ${pidOutput}`);
  await sendCommand(
    page,
    "printf '\\033[38;2;1;2;3m__COL%s__\\033[0m\\n' OR",
  );
  await assertTrueColor(page);
  const initialSize = await runCommand(
    page,
    "printf '__SIZE%s__' 1; stty size",
    "__SIZE1__",
  );
  const sizeMatch = initialSize.match(/__SIZE1__(\d+\s+\d+)/);
  assert(sizeMatch, "initial PTY size was not reported");
  await assertShortcutIsolation(page);
  const dragged = await dragPanel(page);
  const resized = await resizePanel(page, dragged);
  const resizedOutput = await runCommand(
    page,
    "printf '__SIZE%s__' 2; stty size",
    "__SIZE2__",
  );
  const resizedMatch = resizedOutput.match(/__SIZE2__(\d+\s+\d+)/);
  assert(resizedMatch && resizedMatch[1] !== sizeMatch[1], "PTY size did not follow panel");
  return { shellPid: Number(pidMatch[1]), resized };
}

/** Verify reload retains the minimized layout, transcript, and original shell. */
async function assertReload(page, expected) {
  await sendCommand(page, "sleep 0.3; printf '__MINIMIZED_%s__\\n' DONE");
  await page.locator("#local-terminal-minimize").click();
  await page.locator("#local-terminal-launcher").waitFor({ state: "visible" });
  const stored = await page.evaluate(
    () => localStorage.getItem("hanabi-live.local-terminal.layout.v1"),
  );
  assert(stored, "terminal layout was not persisted");
  await page.waitForTimeout(600);
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.locator("#local-terminal-launcher").waitFor({ state: "visible" });
  assert(await page.locator("#local-terminal-panel").isHidden(), "minimized state was lost");
  const restoredStored = await page.evaluate(
    () => localStorage.getItem("hanabi-live.local-terminal.layout.v1"),
  );
  assert(restoredStored === stored, "saved terminal geometry changed during reload");
  assert(await page.locator("#local-terminal-launcher [class*='badge']").count() === 0,
    "minimized terminal unexpectedly showed a badge");
  await page.locator("#local-terminal-launcher").click();
  await waitForTerminalText(page, "__MINIMIZED_DONE__");
  const box = await page.locator("#local-terminal-panel").boundingBox();
  assert(box && Math.abs(box.width - expected.resized.width) < 2, "terminal width was lost");
  assert(box && Math.abs(box.height - expected.resized.height) < 2, "terminal height was lost");
  assert(box && Math.abs(box.x - expected.resized.x) < 2, "terminal x position was lost");
  assert(box && Math.abs(box.y - expected.resized.y) < 2, "terminal y position was lost");
  const pidOutput = await runCommand(
    page,
    "printf '__PID%s__%s\\n' 2 \"$$\"",
    "__PID2__",
  );
  const pidMatch = pidOutput.match(/__PID2__(\d+)/);
  assert(pidMatch && Number(pidMatch[1]) === expected.shellPid, "reload replaced the shell");
}

/** Run the terminal smoke flow in a fresh browser context and save its evidence. */
async function main() {
  const capability = new URL(launchURL).pathname.split("/").at(-1);
  assert(capability, "terminal launch URL had no capability");
  const browser = await chromium.launch(browserLaunchOptions());
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
  const page = await context.newPage();
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  try {
    await page.goto(launchURL, { waitUntil: "domcontentloaded" });
    const expected = await exerciseTerminal(page, capability);
    await assertReload(page, expected);
    await page.screenshot({ path: screenshotPath });
    const descriptor = await page.evaluate(() => JSON.parse(
      sessionStorage.getItem("hanabi-live.local-terminal.v1"),
    ));
    const endpoint = new URL(descriptor.endpoint);
    assert(pageErrors.length === 0, `browser errors: ${JSON.stringify(pageErrors)}`);
    fs.writeFileSync(resultPath, JSON.stringify({
      shellPid: expected.shellPid,
      port: Number(endpoint.port),
    }));
  } finally {
    await browser.close();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (!launchURL || !repositoryRoot || !resultPath || !screenshotPath) {
    throw new Error("terminal smoke URL, repository root, result, and screenshot are required");
  }
  await main();
}
