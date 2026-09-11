import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { assert, waitForTerminalText } from "./terminal_browser_smoke.mjs";
import { checkWrapping } from "./terminal_browser_wrapping.mjs";

const { chromium } = createRequire(import.meta.url)("playwright");
const PANEL = "#local-terminal-panel";

/** Read rendered geometry without accessing private xterm state. */
export async function geometry(page) {
  return page.evaluate(() => {
    const host = document.querySelector(".local-terminal-screen");
    const style = getComputedStyle(host);
    const box = host.getBoundingClientRect();
    const screen = document.querySelector(".xterm-screen").getBoundingClientRect();
    const scrollbar = document.querySelector(".xterm .scrollbar.vertical").getBoundingClientRect();
    const rows = [...document.querySelectorAll(".xterm-rows > div")];
    const last = rows.at(-1).getBoundingClientRect();
    return {
      boxSizing: style.boxSizing, padding: style.padding,
      host: box.toJSON(), screen: screen.toJSON(), last: last.toJSON(),
      contentRight: box.right - parseFloat(style.paddingRight),
      drawableRight: box.right - parseFloat(style.paddingRight) - scrollbar.width,
      contentBottom: box.bottom - parseFloat(style.paddingBottom),
      rows: rows.length, firstText: rows[0].textContent,
      lastText: rows.at(-1).textContent,
      continuationRows: rows.filter((row) => /^[─│]/u.test(row.textContent)).length,
    };
  });
}

/** Emit deterministic output through a dedicated real PTY producer. */
export async function output(page, session, start, count) {
  const response = await page.request.post(new URL("/control", page.url()).href, {
    data: { session, type: "output", start, count },
  });
  assert(response.ok(), "fixture output request failed");
  await page.waitForTimeout(150);
  return response.json();
}

/** Measure the current PTY dimensions through its real operating-system API. */
export async function ptySize(page, session = "A") {
  const response = await page.request.post(new URL("/control", page.url()).href, {
    data: { session, type: "size" },
  });
  assert(response.ok(), "fixture PTY size request failed");
  return response.json();
}

/** Scroll through xterm's user input path and allow its animation to finish. */
export async function scroll(page, delta) {
  await page.locator(".xterm-screen").hover();
  if (delta > 10000) {
    const slider = await page.locator(".xterm .scrollbar.vertical .slider").boundingBox();
    const track = await page.locator(".xterm .scrollbar.vertical").boundingBox();
    assert(slider && track, "terminal scrollbar is unavailable");
    await page.mouse.move(slider.x + slider.width / 2, slider.y + slider.height / 2);
    await page.mouse.down();
    await page.mouse.move(slider.x + slider.width / 2, track.y + track.height, { steps: 12 });
    await page.mouse.up();
  } else {
    await page.mouse.wheel(0, delta);
  }
  await page.waitForTimeout(350);
}

/** Restore a saved layout through the production reload path. */
export async function layout(page, width, height = 480, left = 100, top = 70) {
  await page.evaluate((value) => {
    localStorage.setItem("hanabi-live.local-terminal.layout.v1", JSON.stringify(value));
  }, { width, height, left, top, minimized: false });
  await page.reload();
  await waitForTerminalText(page, "A ROW");
  await page.waitForTimeout(150);
}

/** Assert drawable bounds and ordinary wrap/reflow at three panel sizes. */
async function checkGeometry(page, artifacts, evidence) {
  for (const [label, width] of [["narrow", 320], ["normal", 520], ["wide", 1000]]) {
    await layout(page, width);
    await scroll(page, 100000);
    const measured = await geometry(page);
    measured.pty = await ptySize(page);
    evidence[label] = measured;
    await page.screenshot({ path: path.join(artifacts, `${label}.png`) });
    fs.writeFileSync(path.join(artifacts, "geometry.json"), JSON.stringify(evidence, null, 2));
    assert(measured.last.bottom <= measured.contentBottom + 1,
      `${label}: last row clips by ${measured.last.bottom - measured.contentBottom}px`);
    assert(measured.screen.right <= measured.drawableRight + 1,
      `${label}: right edge overlaps scrollbar by ${measured.screen.right - measured.drawableRight}px`);
    assert(measured.lastText.includes("PROMPT>"), `${label}: final prompt not visible`);
    assert(measured.rows === measured.pty[1], `${label}: PTY rows disagree with rendered rows`);
  }
  assert(evidence.narrow.pty[0] < 80 && evidence.wide.pty[0] > 80,
    "narrow and wide cases did not straddle report wrapping width");
  assert(evidence.narrow.continuationRows > 0 && evidence.wide.continuationRows === 0,
    "report did not wrap at narrow width and reflow to whole rows at wide width");
}

/** Assert fresh replay, manual reading, bottom reading, typing, and turn replay. */
async function checkViewport(page, artifacts, evidence) {
  await layout(page, 520);
  const initial = await geometry(page);
  assert(initial.firstText.includes("A ROW 0000"), `fresh replay followed output: ${initial.firstText}`);
  await output(page, "A", 160, 40);
  assert((await geometry(page)).firstText === initial.firstText, "chunked output moved fresh viewport");
  await scroll(page, 180);
  const reading = (await geometry(page)).firstText;
  assert(reading !== initial.firstText, "manual scrolling did not move the viewport");
  await output(page, "A", 200, 40);
  assert((await geometry(page)).firstText === reading, "output moved manual reading position");
  await page.getByRole("button", { name: "Select B", exact: true }).click();
  await waitForTerminalText(page, "B ROW 0000");
  await scroll(page, 240);
  const readingB = (await geometry(page)).firstText;
  await page.getByRole("button", { name: "Select A", exact: true }).click();
  await waitForTerminalText(page, reading);
  await page.getByRole("button", { name: "Select B", exact: true }).click();
  await waitForTerminalText(page, readingB);
  await scroll(page, 100000);
  assert((await geometry(page)).lastText.includes("PROMPT>"), "manual scrolling did not reach the prompt");
  const bottom = (await geometry(page)).firstText;
  await output(page, "B", 160, 60);
  assert((await geometry(page)).firstText === bottom, "output followed a previously bottom viewport");
  await page.locator(".xterm-helper-textarea").focus();
  await page.keyboard.type("x");
  await waitForTerminalText(page, "PROMPT> x");
  const typed = (await geometry(page)).firstText;
  await output(page, "B", 220, 60);
  assert((await geometry(page)).firstText === typed, "output followed after typing");
  evidence.viewport = { initial: initial.firstText, reading, readingB, bottom, typed };
  await page.screenshot({ path: path.join(artifacts, "viewport.png") });
  await checkWorkerAndReset(page, typed);
}

/** Verify worker output still follows and a replaced attempt forgets turn positions. */
async function checkWorkerAndReset(page, reading) {
  await page.getByRole("tab", { name: "Worker", exact: true }).click();
  await waitForTerminalText(page, "WORKER ROW");
  await scroll(page, 100000);
  const before = (await geometry(page)).firstText;
  await output(page, "WORKER", 160, 80);
  assert((await geometry(page)).firstText !== before, "worker output stopped following");
  await page.getByRole("tab", { name: "Turn 2", exact: true }).click();
  await waitForTerminalText(page, reading);
  const reset = await page.request.post(new URL("/control", page.url()).href, {
    data: { type: "reset" },
  });
  assert(reset.ok(), "fixture reset failed");
  await waitForTerminalText(page, "A ROW 0000");
  assert((await geometry(page)).firstText.includes("A ROW 0000"), "reset restored an old attempt position");
}

/** Drag a header's visible empty area while avoiding its tab buttons. */
export async function drag(page, dx, dy) {
  const box = await page.locator(".local-terminal-header").boundingBox();
  const x = Math.max(5, Math.min(1420, box.x + box.width - 65));
  const y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + dx, y + dy, { steps: 15 });
  await page.mouse.up();
  return page.locator(PANEL).boundingBox();
}

/** Verify relaxed offscreen movement, recovery, and persisted geometry. */
async function checkMovement(page, artifacts, evidence) {
  await layout(page, 520);
  const left = await drag(page, -1000, 0);
  assert(Math.abs(left.x + left.width / 2) < 2, "left edge rejected halfway offscreen placement");
  const recovered = await drag(page, 500, 0);
  assert(recovered.x > 100, "visible header did not recover the panel");
  const right = await drag(page, 1600, 0);
  assert(Math.abs(right.x - (1440 - right.width / 2)) < 2, "right edge rejected halfway offscreen placement");
  await page.screenshot({ path: path.join(artifacts, "offscreen-right.png") });
  await drag(page, -700, 0);
  const below = await drag(page, 0, 1200);
  assert(Math.abs(below.y - 928) < 2, "bottom placement did not leave the header reachable");
  await page.screenshot({ path: path.join(artifacts, "offscreen-bottom.png") });
  await page.reload();
  await waitForTerminalText(page, "A ROW");
  const restored = await page.locator(PANEL).boundingBox();
  assert(Math.abs(restored.y - below.y) < 2, "reload lost offscreen placement");
  await page.setViewportSize({ width: 1200, height: 800 });
  const shrunk = await page.locator(PANEL).boundingBox();
  assert(Math.abs(shrunk.y - 768) < 2, "browser resize used different movement bounds");
  await drag(page, 0, -650);
  await page.screenshot({ path: path.join(artifacts, "recovered.png") });
  evidence.movement = { left, recovered, right, below, restored, shrunk };
  await page.setViewportSize({ width: 1440, height: 960 });
}

/** Verify panel and PTY dimensions update before releasing a resize handle. */
async function checkContinuousResize(page, evidence) {
  await layout(page, 700);
  const before = await ptySize(page);
  const beforeRows = (await geometry(page)).continuationRows;
  assert(beforeRows === 0, "initial report rows unexpectedly wrapped");
  const handle = await page.locator('[data-direction="right"]').boundingBox();
  await page.mouse.move(handle.x + handle.width / 2, handle.y + 100);
  await page.mouse.down();
  try {
    await page.mouse.move(handle.x - 100, handle.y + 100, { steps: 10 });
    const middle = await ptySize(page);
    assert(middle[0] < before[0], "PTY columns did not change during held resize");
    await page.waitForTimeout(50);
    const middleRows = (await geometry(page)).continuationRows;
    assert(middleRows > 0, "report did not wrap during held narrowing");
    await page.mouse.move(handle.x - 200, handle.y + 100, { steps: 10 });
    const end = await ptySize(page);
    assert(end[0] < middle[0], "PTY columns stopped changing during held resize");
    await page.mouse.move(handle.x + handle.width / 2, handle.y + 100, { steps: 10 });
    const widened = await ptySize(page);
    assert(widened[0] === before[0], "PTY columns did not recover during held widening");
    await page.waitForTimeout(50);
    const widenedRows = (await geometry(page)).continuationRows;
    assert(widenedRows === 0, "wrapped report did not reflow during held widening");
    evidence.continuousResize = { before, middle, end, widened, beforeRows, middleRows, widenedRows };
  } finally {
    await page.mouse.up();
  }
}

/** Launch fresh background Chrome and run only the requested isolated checks. */
export async function runChecks(launchURL, artifacts, selected = "all") {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
  const page = await context.newPage();
  const errors = [];
  const evidence = { browser: "isolated Chrome; Browser plugin not available" };
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (["error", "warning"].includes(message.type())) errors.push(message.text());
  });
  try {
    await page.goto(launchURL);
    assert(await page.title() === "Isolated terminal fixture", "wrong browser page");
    if (selected === "startup") {
      await checkStartup(page, artifacts, evidence);
    } else {
      await waitForTerminalText(page, "A ROW");
    }
    if (["all", "geometry"].includes(selected)) {
      await checkGeometry(page, artifacts, evidence);
      await checkContinuousResize(page, evidence);
    }
    if (["all", "viewport"].includes(selected)) await checkViewport(page, artifacts, evidence);
    if (["all", "movement"].includes(selected)) await checkMovement(page, artifacts, evidence);
    if (["all", "wrapping"].includes(selected)) await checkWrapping(page, artifacts, evidence);
    if (["all", "hover"].includes(selected)) await checkButtonHover(page, artifacts, evidence);
    assert(errors.length === 0, `browser errors: ${errors.join("; ")}`);
    console.log(JSON.stringify(evidence, null, 2));
  } catch (error) {
    await page.screenshot({ path: path.join(artifacts, "failure.png") });
    throw error;
  } finally {
    fs.writeFileSync(path.join(artifacts, "result.json"), JSON.stringify({ ...evidence, errors }, null, 2));
    await browser.close();
  }
}

/** Read the button colours that provide visible interaction feedback. */
async function buttonColours(button) {
  return button.evaluate((element) => {
    const style = getComputedStyle(element);
    return { background: style.backgroundColor, border: style.borderColor, text: style.color };
  });
}

/** Check consistent hover feedback and restoration across all terminal controls. */
async function checkButtonHover(page, artifacts, evidence) {
  await layout(page, 520);
  const buttons = [
    page.getByRole("tab", { name: "Turn 1", exact: true }),
    page.getByRole("tab", { name: "Worker", exact: true }),
    page.locator("#local-terminal-minimize"),
    page.locator("#local-terminal-launcher"),
  ];
  evidence.hover = [];
  for (const [index, button] of buttons.entries()) {
    if (index === 3) await page.locator("#local-terminal-minimize").click();
    await page.mouse.move(0, 0);
    await page.waitForTimeout(180);
    const resting = await buttonColours(button);
    await button.hover();
    await page.waitForTimeout(180);
    const hovered = await buttonColours(button);
    await page.screenshot({ path: path.join(artifacts, `hover-${index}.png`) });
    assert(hovered.background !== resting.background, `button ${index} has no hover background`);
    assert(hovered.border !== resting.border, `button ${index} has no hover border`);
    evidence.hover.push(hovered);
    assert(JSON.stringify(hovered) === JSON.stringify(evidence.hover[0]),
      `button ${index} uses a different hover treatment`);
    await page.mouse.move(0, 0);
    await page.waitForTimeout(180);
    assert(JSON.stringify(await buttonColours(button)) === JSON.stringify(resting),
      `button ${index} did not return to its resting state`);
  }
  await page.locator("#local-terminal-launcher").click();
  assert(await page.locator(PANEL).isVisible(), "reopen button did not restore the terminal");
}

/** Require a real zsh transcript to begin directly with its prompt and command. */
async function checkStartup(page, artifacts, evidence) {
  evidence.startup = {};
  for (const [tab, name] of [["Turn 1", "A"], ["Worker", "WORKER"]]) {
    await page.getByRole("tab", { name: tab, exact: true }).click();
    await waitForTerminalText(page, `${name}-ready`);
    const measured = await geometry(page);
    evidence.startup[name] = measured.firstText;
    await page.screenshot({ path: path.join(artifacts, `startup-${name}.png`) });
    assert(measured.firstText.startsWith("fixture> printf "),
      `${tab}: unexpected output before initial command: ${JSON.stringify(measured.firstText)}`);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await runChecks(process.argv[2], process.argv[3], process.argv[4]);
}
