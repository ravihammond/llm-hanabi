import fs from "node:fs";
import path from "node:path";
import { assert, waitForTerminalText } from "./terminal_browser_smoke.mjs";

/** Measure actual glyph extents, including text beyond a renderer span's box. */
async function measureCharacters(page) {
  return page.evaluate(() => {
    const screen = document.querySelector(".xterm-screen").getBoundingClientRect();
    const rows = [...document.querySelectorAll(".xterm-rows > div")];
    const clipped = [];
    for (const row of rows) {
      const walker = document.createTreeWalker(row, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        const node = walker.currentNode;
        for (let index = 0; index < node.length; index++) {
          if (node.textContent[index].trim() === "") continue;
          const range = document.createRange();
          range.setStart(node, index);
          range.setEnd(node, index + 1);
          const glyph = range.getBoundingClientRect();
          if (glyph.right > screen.right + 1) {
            clipped.push({ character: node.textContent[index], excess: glyph.right - screen.right });
          }
        }
      }
    }
    return { clipped, text: rows.map((row) => row.textContent).join("") };
  });
}

/** Check visible glyphs and unchanged text at one live resize position. */
async function assertReportVisible(page, artifacts, width, lines) {
  await page.waitForTimeout(150);
  const measured = await measureCharacters(page);
  fs.writeFileSync(path.join(artifacts, `wrapping-${width}.json`), JSON.stringify(measured, null, 2));
  await page.screenshot({ path: path.join(artifacts, `wrapping-${width}.png`) });
  for (const line of lines) {
    assert(measured.text.includes(line), `resizing to ${width}px discarded report text: ${line}`);
  }
  assert(measured.clipped.length === 0, `report glyphs clipped: ${JSON.stringify(measured.clipped)}`);
  return measured;
}

/** Preserve every coloured report character while narrowing and widening. */
export async function checkWrapping(page, artifacts, evidence) {
  // Let the previous browser resize finish before replacing its saved layout.
  await page.waitForTimeout(150);
  await page.evaluate(() => {
    localStorage.setItem("hanabi-live.local-terminal.layout.v1", JSON.stringify({
      width: 950, height: 600, left: 100, top: 70, minimized: false,
    }));
  });
  await page.reload();
  await waitForTerminalText(page, "A ROW");
  const panel = await page.locator("#local-terminal-panel").boundingBox();
  assert(panel.width === 950, "report fixture did not start at the requested width");
  const lines = [
    "│   Meaning: Play ✗, 5 Save ✗, 2 Save ✗, Critical Save ✗",
    "│   Play via: Direct ✗, Prompt ✗, Finesse ✗",
    "│   Checks: Good Touch ✓, Save Principle ✗, Minimum Value ✓",
  ];
  const coloured = lines.join("\r\n").replaceAll("✗", "\x1b[31m✗\x1b[0m")
    .replaceAll("✓", "\x1b[32m✓\x1b[0m");
  const response = await page.request.post(new URL("/control", page.url()).href, {
    data: { session: "A", type: "text", text: `\x1b[2J\x1b[3J\x1b[H${coloured}\r\nEND` },
  });
  assert(response.ok(), "fixture text request failed");
  await waitForTerminalText(page, "Critical Save");
  const handle = await page.locator('[data-direction="right"]').boundingBox();
  await page.mouse.move(handle.x + handle.width / 2, handle.y + 100);
  await page.mouse.down();
  try {
    evidence.wrapping = {};
    for (const width of [690, 520, 340, 950]) {
      await page.mouse.move(handle.x + handle.width / 2 + width - 950, handle.y + 100, { steps: 15 });
      evidence.wrapping[width] = await assertReportVisible(page, artifacts, width, lines);
    }
  } finally {
    await page.mouse.up();
  }
}
