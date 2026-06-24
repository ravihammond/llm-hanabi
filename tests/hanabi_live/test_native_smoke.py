from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.hanabi_live_native
def test_native_runner_starts_observable_vanilla_hanabi_live_game(
    tmp_path: Path,
) -> None:
    if os.environ.get("RUN_HANABI_LIVE_NATIVE_SMOKE") != "1":
        pytest.skip("set RUN_HANABI_LIVE_NATIVE_SMOKE=1 to run native browser smoke")

    script = tmp_path / "hanabi-live-smoke.mjs"
    script.write_text(
        textwrap.dedent(
            """
            import { chromium } from "playwright";

            const baseURL = "http://127.0.0.1:1212";
            const runID = Date.now();
            const browser = await chromium.launch({ headless: true });

            async function login(page, username) {
              await page.goto(baseURL, { waitUntil: "networkidle" });
              await page.locator("#login-username").fill(username);
              await page.locator("#login-password").fill(`pw-${runID}`);
              await page.locator("#login-button").click();
              const tutorialNo = page.locator("#tutorial-no");
              if (await tutorialNo.isVisible({ timeout: 5000 }).catch(() => false)) {
                await tutorialNo.click();
              }
              await page.locator("#lobby").waitFor({ state: "visible" });
            }

            async function expectGameVisible(page) {
              await page.locator("#game").waitFor({ state: "visible", timeout: 15000 });
              const bodyText = await page.locator("body").innerText();
              if (!/clue|discard|play/i.test(bodyText)) {
                throw new Error(`started game UI did not render expected controls: ${bodyText}`);
              }
            }

            try {
              const ownerContext = await browser.newContext();
              const joinerContext = await browser.newContext();
              const spectatorContext = await browser.newContext();
              const owner = await ownerContext.newPage();
              const joiner = await joinerContext.newPage();
              const spectator = await spectatorContext.newPage();

              await login(owner, `native-owner-${runID}`);
              await owner.evaluate((name) => {
                globalThis.globals2.conn.send("tableCreate", {
                  name,
                  options: {
                    variantName: "No Variant",
                    timed: false,
                    timeBase: 120,
                    timePerTurn: 20,
                    speedrun: false,
                    cardCycle: false,
                    deckPlays: false,
                    emptyClues: false,
                    oneExtraCard: false,
                    oneLessCard: false,
                    allOrNothing: false,
                    detrimentalCharacters: false,
                  },
                  password: "",
                  maxPlayers: 2,
                });
              }, `native-smoke-${runID}`);
              await owner.locator("#lobby-pregame").waitFor({ state: "visible" });
              const tableID = await owner.evaluate(() => globalThis.globals2.tableID);
              if (!Number.isInteger(tableID) || tableID <= 0) {
                throw new Error(`created table did not expose a valid table ID: ${tableID}`);
              }

              await login(joiner, `native-joiner-${runID}`);
              await joiner.evaluate((tableID) => {
                globalThis.globals2.conn.send("tableJoin", { tableID, password: null });
              }, tableID);
              await joiner.locator("#lobby-pregame").waitFor({ state: "visible" });

              await owner.locator("#nav-buttons-pregame-start:not(.disabled)").waitFor({
                state: "visible",
                timeout: 15000,
              });
              await owner.locator("#nav-buttons-pregame-start").click();
              await expectGameVisible(owner);
              await expectGameVisible(joiner);

              await login(spectator, `native-spectator-${runID}`);
              await spectator.evaluate((tableID) => {
                globalThis.globals2.conn.send("tableSpectate", {
                  tableID,
                  shadowingPlayerIndex: -1,
                });
              }, tableID);
              await expectGameVisible(spectator);
            } finally {
              await browser.close();
            }
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    try:
        subprocess.run(
            ["make", "hanabi-live-native-up"],
            cwd=REPO_ROOT,
            check=True,
            text=True,
        )
        npm_root = subprocess.check_output(
            ["npm", "root", "-g"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        env = os.environ | {"NODE_PATH": npm_root}
        subprocess.run(
            ["node", str(script)],
            cwd=REPO_ROOT,
            check=True,
            env=env,
            text=True,
        )
    finally:
        subprocess.run(
            ["make", "hanabi-live-native-down"],
            cwd=REPO_ROOT,
            check=False,
            text=True,
        )
