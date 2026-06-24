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
            import { createRequire } from "node:module";

            const require = createRequire(import.meta.url);
            const { chromium } = require("playwright");

            const baseURL = "http://localhost:1212";
            const runID = Date.now();
            const suffix = String(runID).slice(-8);
            const browser = await chromium.launch({ headless: true });

            function recordPageDiagnostics(page, label) {
              page.on("console", (message) => {
                console.log(`[${label}:console:${message.type()}] ${message.text()}`);
              });
              page.on("pageerror", (error) => {
                console.log(`[${label}:pageerror] ${error.message}`);
              });
              page.on("requestfailed", (request) => {
                console.log(
                  `[${label}:requestfailed] ${request.method()} ${request.url()} `
                  + `${request.failure()?.errorText ?? "unknown error"}`,
                );
              });
            }

            async function describeLoginState(page, username) {
              const state = await page.evaluate(() => ({
                url: window.location.href,
                title: document.title,
                readyState: document.readyState,
                loadingVisible: $("#loading").is(":visible"),
                signInVisible: $("#sign-in").is(":visible"),
                tutorialVisible: $("#tutorial").is(":visible"),
                lobbyVisible: $("#lobby").is(":visible"),
                loginAlert: $("#login-alert").text().trim(),
                bodyText: document.body.innerText.slice(0, 1200),
              }));
              return `login did not finish for ${username}: ${JSON.stringify(state, null, 2)}`;
            }

            async function login(page, username) {
              await page.goto(`${baseURL}/?login=${username}`, { waitUntil: "domcontentloaded" });
              await page.waitForFunction(
                () => $("#lobby").is(":visible") || $("#tutorial").is(":visible"),
                null,
                { timeout: 30000 },
              ).catch(async (error) => {
                throw new Error(`${error.message}\n${await describeLoginState(page, username)}`);
              });
              const tutorialNo = page.locator("#tutorial-no");
              if (await tutorialNo.isVisible({ timeout: 5000 }).catch(() => false)) {
                await tutorialNo.click();
              }
              await page.locator("#lobby").waitFor({ state: "visible" });
            }

            async function expectGameObservable(page, expectedPlayers, expectedPlaying) {
              await page.locator("#game").waitFor({ state: "visible", timeout: 15000 });
              await page.waitForFunction(
                () => (
                  globalThis.globals2?.currentScreen === 3
                  && globalThis.globals2?.ui !== null
                  && globalThis.globals?.store !== null
                  && globalThis.state?.metadata?.playerNames?.length > 0
                  && document.querySelectorAll("#game canvas").length > 0
                ),
                null,
                { timeout: 15000 },
              );
              const state = await page.evaluate(() => ({
                tableID: globalThis.globals2.tableID,
                playerNames: globalThis.state.metadata.playerNames,
                playing: globalThis.state.playing,
                canvasCount: document.querySelectorAll("#game canvas").length,
              }));
              for (const playerName of expectedPlayers) {
                if (!state.playerNames.includes(playerName)) {
                  throw new Error(`started game did not include ${playerName}: ${JSON.stringify(state)}`);
                }
              }
              if (state.playing !== expectedPlaying) {
                throw new Error(`started game playing flag mismatch: ${JSON.stringify(state)}`);
              }
            }

            try {
              const ownerContext = await browser.newContext();
              const joinerContext = await browser.newContext();
              const spectatorContext = await browser.newContext();
              const owner = await ownerContext.newPage();
              const joiner = await joinerContext.newPage();
              const spectator = await spectatorContext.newPage();
              const ownerName = `own${suffix}`;
              const joinerName = `join${suffix}`;
              const spectatorName = `spec${suffix}`;
              recordPageDiagnostics(owner, "owner");
              recordPageDiagnostics(joiner, "joiner");
              recordPageDiagnostics(spectator, "spectator");

              await login(owner, ownerName);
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

              await login(joiner, joinerName);
              await joiner.evaluate((tableID) => {
                globalThis.globals2.conn.send("tableJoin", { tableID, password: null });
              }, tableID);
              await joiner.locator("#lobby-pregame").waitFor({ state: "visible" });

              await owner.locator("#nav-buttons-pregame-start:not(.disabled)").waitFor({
                state: "visible",
                timeout: 15000,
              });
              await owner.locator("#nav-buttons-pregame-start").click();
              await expectGameObservable(owner, [ownerName, joinerName], true);
              await expectGameObservable(joiner, [ownerName, joinerName], true);

              await login(spectator, spectatorName);
              await spectator.evaluate((tableID) => {
                globalThis.globals2.conn.send("tableSpectate", {
                  tableID,
                  shadowingPlayerIndex: -1,
                });
              }, tableID);
              await expectGameObservable(spectator, [ownerName, joinerName], false);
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
