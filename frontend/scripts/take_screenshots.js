// Generates the screenshots referenced in the root CASE_STUDY.md portfolio
// page. Requires the frontend dev server already running at BASE (npm run
// dev in frontend/) -- this script only drives a browser against it, it
// doesn't start/stop the server itself.
//
// Run: npm run screenshots (from frontend/)

const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");

const BASE = process.env.SCREENSHOT_BASE_URL || "http://localhost:3000";
// frontend/scripts/ -> frontend/ -> repo root -> docs/screenshots, matching
// the paths CASE_STUDY.md actually links to (not frontend/docs/).
const OUT = path.join(__dirname, "..", "..", "docs", "screenshots");

async function takeScreenshots() {
  fs.mkdirSync(OUT, { recursive: true });

  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.setViewportSize({ width: 1280, height: 800 });

  try {
    // 01 — Landing page
    await page.goto(BASE);
    await page.waitForLoadState("networkidle");
    await page.screenshot({ path: path.join(OUT, "01-landing.png"), fullPage: false });

    // 02 — Demo mode, phrase index 1 ("YESTERDAY I GO STORE BUY FOOD")
    // playing. /demo defaults straight into Demo Mode (see
    // TranslateExperience's initialAppMode prop) -- no extra click needed
    // to get there.
    await page.goto(`${BASE}/demo`);
    await page.click('[data-phrase="1"]');
    // Fast speed keeps this script's own runtime short and deterministic;
    // it's still real playback through the same state machine as every
    // other speed setting, just faster to wait out.
    await page.click('[data-speed="fast"]');
    await page.click('[data-testid="demo-play"]');
    await page.waitForTimeout(1500); // let it play a bit, mid-animation
    await page.screenshot({ path: path.join(OUT, "02-demo-mode.png") });

    // 03 — Demo mode after polish (click polish, wait for the real response)
    // run-polish is disabled until the phrase finishes playing --
    // Playwright's click() already retries until the element is
    // actionable (visible + enabled), so this waits out the rest of
    // playback on its own rather than needing a second fixed timeout.
    await page.click('[data-testid="run-polish"]', { timeout: 30_000 });
    await page.waitForSelector('[data-testid="polish-result"]', { timeout: 15_000 });
    await page.screenshot({ path: path.join(OUT, "03-ai-polish.png") });

    console.log(`Screenshots saved to ${OUT}`);
  } finally {
    await browser.close();
  }
}

takeScreenshots().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
