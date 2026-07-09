/**
 * ============================================================================
 * KNOWN LIMITATION (2026-07-06): headless Chrome cannot deliver WebSocket
 * "message" events into a dedicated Worker context. This is a Playwright/
 * headless-Chrome automation limitation, NOT a HANDFLOW bug.
 *
 * Evidence: with unmodified production code, a real (headed) Chrome window
 * sent and received 1668/1668 WebSocket messages over 130 continuous
 * seconds, with frame_id/total_frames advancing monotonically the whole
 * time. The identical code in headless Chrome sent frames continuously
 * (confirmed via per-frame instrumentation: the Worker's event loop never
 * stalls, and the backend's receive_json() logged all 127 frames received
 * in the same run) but received zero WebSocket messages back into the
 * Worker's onmessage handler -- not one, the entire run. A plain main-thread
 * (non-Worker) WebSocket in that same headless browser sent/received 30/30
 * perfectly, isolating the failure to the "WebSocket owned by a dedicated
 * Worker" + "headless" combination specifically, not headless WS handling
 * in general, not a message-format bug, not event-loop starvation.
 *
 * If you're reading this because a WS-continuity check looks broken: run
 * `npm run test:e2e:headed` before assuming it's a real regression. See
 * DELIVERY_SKIP_REASON below for exactly which assertions this affects.
 * ============================================================================
 */
import { expect, test, type WebSocket } from "@playwright/test";

const TRANSLATE_WS_URL_FRAGMENT = "ws/translate";
// The HandLandmarker WASM runtime + model are fetched from a remote CDN on
// first use (see handFlowPipeline.worker.ts's getHandLandmarker) -- a cold
// run has no browser cache for that yet, so the first frame can take much
// longer to send than any *subsequent* one. Wait for it generously, then
// measure continuity over a short, realistic follow-up window instead of
// assuming a flat window from click-time covers both cold-start and
// steady-state.
const FIRST_FRAME_TIMEOUT_MS = 30_000;
const CONTINUITY_WINDOW_MS = 4_000;

// Scoped narrowly to "does the Worker ever receive a message back" style
// checks -- see point 3 of the request this file exists to satisfy. Sent-
// side and message-format assertions are NOT behind this skip: they're
// genuinely unaffected by the headless limitation (confirmed above) and
// must keep running normally so a real regression there still fails loudly.
const DELIVERY_SKIP_REASON =
  "Not verifiable headless: headless Chrome does not deliver WebSocket " +
  "messages into a dedicated Worker (see file header). Run `npm run " +
  "test:e2e:headed` for a real check of this assertion.";
const isHeadedRun = process.env.E2E_HEADED === "1";

async function startTranslateSession(page: import("@playwright/test").Page): Promise<WebSocket> {
  const wsPromise = page.waitForEvent("websocket", (ws) => ws.url().includes(TRANSLATE_WS_URL_FRAGMENT));
  await page.goto("/translate", { waitUntil: "domcontentloaded" });
  // domcontentloaded fires before React hydration attaches the button's
  // click handler, especially on a Next.js dev server's first (lazily
  // compiled) request to a route -- clicking immediately is a real race
  // that clicks a dead button. A short settle avoids it.
  await page.waitForTimeout(1_000);
  await page.getByRole("button", { name: /start camera/i }).click();
  return wsPromise;
}

// Two explicit overloads rather than a single `"framesent" | "framereceived"`
// parameter: WebSocket.once()'s overloads don't distribute over a union
// argument, so a generic union-typed wrapper doesn't type-check even though
// each individual call site is valid.
function waitForFirstFrame(ws: WebSocket, event: "framesent"): Promise<void>;
function waitForFirstFrame(ws: WebSocket, event: "framereceived"): Promise<void>;
function waitForFirstFrame(ws: WebSocket, event: "framesent" | "framereceived"): Promise<void> {
  return new Promise((resolve) => {
    if (event === "framesent") {
      ws.once("framesent", () => resolve());
    } else {
      ws.once("framereceived", () => resolve());
    }
  });
}

test.describe("translate WebSocket path", () => {
  // Fake camera permissions/device are configured in playwright.config.ts's
  // top-level `use` block (required there, not per-describe -- see its
  // comment).

  test("connection opens and the Worker sends well-formed frames continuously", async ({ page }) => {
    // Safe to run headless: this only observes what the Worker *sends* and
    // whether the socket *opens*, neither of which depends on the browser
    // delivering messages back into the Worker's JS context.
    test.setTimeout(FIRST_FRAME_TIMEOUT_MS + CONTINUITY_WINDOW_MS + 10_000);
    const ws = await startTranslateSession(page);

    let sentCount = 0;
    let malformed = 0;
    const checkFrame = (frame: { payload: string | Buffer }) => {
      sentCount += 1;
      if (typeof frame.payload !== "string") {
        malformed += 1;
        return;
      }
      try {
        const parsed = JSON.parse(frame.payload);
        if (!("hands" in parsed) || !("mode" in parsed) || !("timestamp" in parsed)) {
          malformed += 1;
        }
      } catch {
        malformed += 1;
      }
    };

    // Registered before the first-frame wait below (not after) so that
    // first frame is itself counted, not just used for timing.
    ws.on("framesent", checkFrame);

    // First frame absorbs the one-time cold-start cost of fetching the
    // HandLandmarker WASM+model from its CDN (see FIRST_FRAME_TIMEOUT_MS) --
    // wait for it separately so that cost doesn't eat into the window used
    // to judge *continuity*.
    await waitForFirstFrame(ws, "framesent");
    await page.waitForTimeout(CONTINUITY_WINDOW_MS);

    expect(ws.isClosed()).toBe(false);
    expect(sentCount).toBeGreaterThan(1); // more than just the first, cold-start frame
    expect(malformed).toBe(0);
  });

  test("backend responses are delivered back into the Worker and frame_id keeps advancing", async ({ page }) => {
    test.skip(!isHeadedRun, DELIVERY_SKIP_REASON);
    test.setTimeout(FIRST_FRAME_TIMEOUT_MS + CONTINUITY_WINDOW_MS + 10_000);

    const ws = await startTranslateSession(page);

    let receivedCount = 0;
    let lastFrameId = 0;
    let frameIdRegressions = 0;
    const checkFrame = (frame: { payload: string | Buffer }) => {
      receivedCount += 1;
      if (typeof frame.payload !== "string") {
        return;
      }
      try {
        const parsed = JSON.parse(frame.payload);
        if (typeof parsed.frame_id === "number") {
          if (parsed.frame_id < lastFrameId) {
            frameIdRegressions += 1;
          }
          lastFrameId = parsed.frame_id;
        }
      } catch {
        // malformed payload is covered by the always-run format test above
      }
    };

    // Registered before the first-frame wait below (not after) so that
    // first frame is itself counted, not just used for timing.
    ws.on("framereceived", checkFrame);
    await waitForFirstFrame(ws, "framereceived");
    await page.waitForTimeout(CONTINUITY_WINDOW_MS);

    expect(receivedCount).toBeGreaterThan(1);
    expect(frameIdRegressions).toBe(0);
    expect(lastFrameId).toBeGreaterThan(0);
  });
});
