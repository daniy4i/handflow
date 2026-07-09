/**
 * ============================================================================
 * WHY THIS FILE EXISTS (2026-07-07): the SIGNIFY -> HANDFLOW rebrand was
 * signed off as "GO" based on a repo-wide grep for "signify" (found zero
 * hits) plus the normal test suites (pytest/vitest/tsc/lint/build) -- none of
 * which read actual rendered text. The real rendered output showed
 * "SHANDFLOWLABS(TM)" in the /labs boot screen and "POWERED
 * BYMEDIAPIPE * PYTORCH * GROQ" right next to it. Root cause: a decorative
 * logo glyph ("H") sat as a sibling JSX element immediately before the
 * wordmark, and a "POWERED BY" label sat immediately before a bare text
 * list -- both separated only by a *visual* CSS flex gap, with zero actual
 * space character in the text content. Grep can't catch this (every node's
 * own text is individually correct -- there is no old string left to find).
 * A screenshot glanced at can't either, if the CSS gap happens to look like
 * a plausible visual gap.
 *
 * The only way to catch it is to read the actual rendered text -- and it
 * has to be `textContent`, not `innerText`. `innerText` is CSS-rendering
 * aware and inserts a newline between flex-item siblings (verified
 * empirically: two adjacent spans with no space character, inside a
 * `display:flex` parent, read as "H\nHANDFLOW" via innerText -- readable,
 * bug-masking). `textContent` is what a screen reader's flat buffer, a raw
 * DOM dump, or `document.body.textContent` actually produces, and it is
 * completely blind to CSS -- adjacent text nodes glue together with zero
 * separator regardless of flex/gap/stacking, which is the only extraction
 * method that reproduces the exact "SHANDFLOWLABS" bug byte-for-byte. Note
 * also: `aria-hidden="true"` on a decorative glyph fixes screen-reader
 * *announcement* but does NOT remove the glyph from `textContent` (verified
 * empirically) -- the real fix is a literal space (JSX `{" "}`) between
 * adjacent sibling text nodes.
 *
 * Checks are scoped to the specific lockup/header element, not the whole
 * page body: an earlier draft of this file diffed whole-page textContent
 * and got a false alarm from two *unrelated* components (a banner and the
 * header below it) whose text happens to sit adjacent in DOM order with no
 * incidental whitespace between them -- that's not the bug (a real user
 * perceives a full section break there), and whole-body diffing can't tell
 * the difference. Scoping to the actual logo/header container is what
 * makes these assertions precise instead of noisy.
 *
 * Keep this file passing -- and add a case to it -- after any future brand
 * or copy rename. Do not sign off a rename on grep + test suites alone.
 * ============================================================================
 */
import { expect, test, type Locator, type Page } from "@playwright/test";

// Raw `textContent`, not `innerText` -- see file header for why the
// distinction matters. Whitespace is collapsed to single spaces so
// assertions can match on words rather than exact original formatting; a
// direct glyph-to-word glue produces zero whitespace of any kind between
// the two, so collapsing incidental whitespace never hides that class of
// bug.
async function rawText(locator: Locator): Promise<string> {
  const raw = await locator.evaluate((el) => el.textContent ?? "");
  return raw.replace(/\s+/g, " ").trim();
}

async function headerText(page: Page): Promise<string> {
  return rawText(page.locator("header").first());
}

test.describe("rendered brand text (scoped textContent, not innerText or grep)", () => {
  test("/labs boot screen logo lockup + powered-by row read correctly on a fresh visit", async ({
    page,
  }) => {
    // Fresh context per Playwright test => empty sessionStorage => boot
    // screen is guaranteed to mount (see HandFlowLabs.tsx's boot useEffect:
    // it's skipped entirely if "handflow.labs.booted" is already set). Read
    // immediately -- the boot->grid transition fires at 2700ms.
    await page.goto("/labs");
    const lockup = await rawText(page.getByTestId("boot-logo-lockup"));
    expect(lockup).toBe("H HANDFLOW LABS™");

    const poweredBy = await rawText(page.getByTestId("boot-powered-by"));
    expect(poweredBy).toBe("POWERED BY MEDIAPIPE · PYTORCH · GROQ");
  });

  test("/labs grid + persistent header logo reads correctly after boot", async ({ page }) => {
    await page.goto("/labs");
    // Past the 2700ms boot->grid transition; wait on a grid-only element
    // rather than a fixed timeout so this isn't racy.
    await page.getByRole("button", { name: "Recognition", exact: false }).first().waitFor({ timeout: 10_000 });
    const text = await headerText(page);
    expect(text).toContain("H HANDFLOW LABS");
  });

  test("every /labs act keeps the header logo correct (header persists across all tabs)", async ({
    page,
  }) => {
    await page.goto("/labs");
    await page.getByRole("button", { name: "Recognition", exact: false }).first().waitFor({ timeout: 10_000 });

    const actLabels = ["Recognition", "Grammar", "Gestures", "Stack", "About"];
    // Open the first act from the grid card (its accessible name also
    // includes the file code + tagline), then use the in-act tab bar
    // (exact-label buttons) to reach the rest.
    await page.getByRole("button", { name: actLabels[0], exact: false }).first().click();

    for (const label of actLabels) {
      await page.getByRole("button", { name: label, exact: true }).click();
      const text = await headerText(page);
      expect(text).toContain("H HANDFLOW LABS");
    }
  });

  test("/translate header logo reads correctly", async ({ page }) => {
    await page.goto("/translate");
    const text = await headerText(page);
    expect(text).toContain("H HANDFLOW");
  });

  test("/demo header logo reads correctly", async ({ page }) => {
    await page.goto("/demo");
    const text = await headerText(page);
    expect(text).toContain("H HANDFLOW");
  });

  test("/t/[token] shared-transcript header logo reads correctly (unknown token)", async ({ page }) => {
    // The header renders unconditionally, outside the transcript-found
    // ternary -- an invalid token still exercises the exact header markup
    // that was previously buggy, without needing a real saved session.
    await page.goto("/t/does-not-exist");
    const text = await headerText(page);
    expect(text).toContain("H HANDFLOW");
  });

  test("/privacy has no stray glued brand text", async ({ page }) => {
    await page.goto("/privacy");
    const text = await rawText(page.locator("body"));
    expect(text).not.toMatch(/SHANDFLOW/i);
    expect(text).not.toMatch(/POWERED BY[A-Z]/);
  });
});
