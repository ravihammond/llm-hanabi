from __future__ import annotations

import os
import subprocess
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.hanabi_live_native
def test_native_runner_loads_vanilla_hanabi_live_page_with_playwright(
    tmp_path: Path,
) -> None:
    if os.environ.get("RUN_HANABI_LIVE_NATIVE_SMOKE") != "1":
        pytest.skip("set RUN_HANABI_LIVE_NATIVE_SMOKE=1 to run native browser smoke")

    script = tmp_path / "hanabi-live-smoke.mjs"
    script.write_text(
        textwrap.dedent(
            """
            import { chromium } from "playwright";

            const browser = await chromium.launch({ headless: true });
            const page = await browser.newPage();
            await page.goto("http://127.0.0.1:1212", { waitUntil: "networkidle" });
            const bodyText = await page.locator("body").innerText();
            if (!/Hanabi/i.test(bodyText)) {
              throw new Error(`vanilla Hanabi.live page did not render: ${bodyText}`);
            }
            await browser.close();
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
