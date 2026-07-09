import { describe, expect, it } from "vitest";

import { estimateQuality } from "./qualityEstimate";

describe("estimateQuality", () => {
  it("returns low when the provider call errored", () => {
    const result = estimateQuality("I NOT UNDERSTAND", "I don't understand.", true);

    expect(result.label).toBe("low");
    expect(result.basis).toBe("heuristic");
  });

  it("returns low for empty output", () => {
    const result = estimateQuality("HELLO", "   ", false);

    expect(result.label).toBe("low");
  });

  it("returns medium when the output is an unchanged passthrough", () => {
    const result = estimateQuality("hello there", "hello there", false);

    expect(result.label).toBe("medium");
  });

  it("returns medium for suspiciously truncated output", () => {
    const result = estimateQuality("YESTERDAY I GO STORE BUY FOOD", "Yes.", false);

    expect(result.label).toBe("medium");
  });

  it("returns high for a real reconstruction", () => {
    const result = estimateQuality(
      "YESTERDAY I GO STORE BUY FOOD",
      "Yesterday I went to the store to buy food.",
      false,
    );

    expect(result.label).toBe("high");
  });
});
