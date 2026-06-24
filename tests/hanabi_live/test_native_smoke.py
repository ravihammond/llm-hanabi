from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_vanilla_browser_smoke_script(tmp_path: Path) -> Path:
    script = tmp_path / "hanabi-live-smoke.mjs"
    script.write_text(
        textwrap.dedent(
            """
            import { createRequire } from "node:module";

            const require = createRequire(import.meta.url);
            const { chromium } = require("playwright");

            const baseURL = process.env.HANABI_LIVE_SMOKE_BASE_URL ?? "http://localhost:1212";
            const runID = Date.now();
            const suffix = String(runID).slice(-8);
            const launchOptions = { headless: true };
            if (process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL) {
              launchOptions.channel = process.env.HANABI_LIVE_SMOKE_BROWSER_CHANNEL;
            }
            if (process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH) {
              launchOptions.executablePath = process.env.HANABI_LIVE_SMOKE_EXECUTABLE_PATH;
            }
            const browser = await chromium.launch(launchOptions);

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
                throw new Error(`${error.message}\\n${await describeLoginState(page, username)}`);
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

            async function performRankClueFromActivePlayer(pages) {
              const playerStates = await Promise.all(pages.map((page) => page.evaluate(() => ({
                ourPlayerIndex: globalThis.state.metadata.ourPlayerIndex,
                currentPlayerIndex: globalThis.state.ongoingGame.turn.currentPlayerIndex,
                playerNames: globalThis.state.metadata.playerNames,
              }))));
              const actorIndex = playerStates.findIndex(
                (state) => state.ourPlayerIndex === state.currentPlayerIndex,
              );
              if (actorIndex === -1) {
                throw new Error(`could not identify active player page: ${JSON.stringify(playerStates)}`);
              }
              const actor = pages[actorIndex];
              const action = await actor.evaluate(() => {
                const currentPlayerIndex = globalThis.state.ongoingGame.turn.currentPlayerIndex;
                if (currentPlayerIndex === null) {
                  throw new Error("game has no current player");
                }
                const targetPlayerIndex = globalThis.state.metadata.playerNames.findIndex(
                  (_name, index) => index !== currentPlayerIndex,
                );
                const targetHand = globalThis.state.ongoingGame.hands[targetPlayerIndex];
                const targetCard = targetHand
                  .map((order) => globalThis.state.ongoingGame.deck[order])
                  .find((card) => Number.isInteger(card?.rank));
                if (targetCard === undefined) {
                  throw new Error(`target hand has no visible ranked card: ${JSON.stringify(targetHand)}`);
                }
                const segmentBefore = globalThis.state.ongoingGame.turn.segment;
                globalThis.globals2.conn.send("action", {
                  tableID: globalThis.globals2.tableID,
                  type: 3,
                  target: targetPlayerIndex,
                  value: targetCard.rank,
                });
                return {
                  actorName: globalThis.state.metadata.ourUsername,
                  targetName: globalThis.state.metadata.playerNames[targetPlayerIndex],
                  rank: targetCard.rank,
                  segmentBefore,
                };
              });
              await Promise.all(pages.map((page) => page.waitForFunction(
                ({ segmentBefore }) => globalThis.state.ongoingGame.turn.segment !== segmentBefore,
                { segmentBefore: action.segmentBefore },
                { timeout: 15000 },
              )));
              const observed = await pages[0].evaluate(() => ({
                clueCount: globalThis.state.ongoingGame.clues.length,
                lastLogEntry: globalThis.state.ongoingGame.log.at(-1),
              }));
              if (observed.clueCount < 1) {
                throw new Error(`rank clue was not observed after ${JSON.stringify(action)}: ${JSON.stringify(observed)}`);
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
              }, `vanilla-smoke-${runID}`);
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
              await performRankClueFromActivePlayer([owner, joiner]);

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
    return script


def _run_vanilla_browser_smoke(script: Path) -> None:
    npm_root = subprocess.check_output(
        ["npm", "root", "-g"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    node_paths = [str(REPO_ROOT / "node_modules"), npm_root]
    if os.environ.get("NODE_PATH"):
        node_paths.append(os.environ["NODE_PATH"])
    env = os.environ | {"NODE_PATH": os.pathsep.join(node_paths)}
    subprocess.run(
        ["node", str(script)],
        cwd=REPO_ROOT,
        check=True,
        env=env,
        text=True,
    )


@pytest.mark.hanabi_live_native
def test_native_runner_starts_observable_vanilla_hanabi_live_game(
    tmp_path: Path,
) -> None:
    if os.environ.get("RUN_HANABI_LIVE_NATIVE_SMOKE") != "1":
        pytest.skip("set RUN_HANABI_LIVE_NATIVE_SMOKE=1 to run native browser smoke")

    script = _write_vanilla_browser_smoke_script(tmp_path)

    try:
        subprocess.run(
            ["make", "hanabi-live-native-up"],
            cwd=REPO_ROOT,
            check=True,
            text=True,
        )
        _run_vanilla_browser_smoke(script)
    finally:
        subprocess.run(
            ["make", "hanabi-live-native-down"],
            cwd=REPO_ROOT,
            check=False,
            text=True,
        )


def test_compose_stack_starts_observable_vanilla_hanabi_live_game(
    tmp_path: Path,
) -> None:
    if os.environ.get("RUN_HANABI_LIVE_COMPOSE_SMOKE") != "1":
        pytest.skip("set RUN_HANABI_LIVE_COMPOSE_SMOKE=1 to run Compose browser smoke")

    script = _write_vanilla_browser_smoke_script(tmp_path)

    try:
        subprocess.run(
            ["make", "hanabi-live-compose-up"],
            cwd=REPO_ROOT,
            check=True,
            text=True,
        )
        _run_vanilla_browser_smoke(script)
    finally:
        subprocess.run(
            ["make", "hanabi-live-compose-down"],
            cwd=REPO_ROOT,
            check=False,
            text=True,
        )
