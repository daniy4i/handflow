import { describe, expect, it } from "vitest";

import { signalLevelFor } from "./signalQuality";

describe("signalLevelFor", () => {
  it("returns Calibrating with zero blocks when there is no score yet", () => {
    expect(signalLevelFor(null)).toEqual({ label: "Calibrating", blocks: 0, color: "#666666" });
  });

  it("returns Excellent (5 blocks) above 0.85", () => {
    expect(signalLevelFor(0.9)).toMatchObject({ label: "Excellent", blocks: 5 });
  });

  it("treats exactly 0.85 as Good, not Excellent", () => {
    expect(signalLevelFor(0.85)).toMatchObject({ label: "Good", blocks: 4 });
  });

  it("returns Good (4 blocks, green) for 0.70-0.85", () => {
    expect(signalLevelFor(0.7)).toMatchObject({ label: "Good", blocks: 4, color: "#22C55E" });
    expect(signalLevelFor(0.84)).toMatchObject({ label: "Good", blocks: 4 });
  });

  it("returns Fair (3 blocks, yellow) for 0.50-0.70", () => {
    expect(signalLevelFor(0.5)).toMatchObject({ label: "Fair", blocks: 3, color: "#EAB308" });
    expect(signalLevelFor(0.69)).toMatchObject({ label: "Fair", blocks: 3 });
  });

  it("returns Poor (2 blocks, orange) for 0.30-0.50", () => {
    expect(signalLevelFor(0.3)).toMatchObject({ label: "Poor", blocks: 2, color: "#F97316" });
    expect(signalLevelFor(0.49)).toMatchObject({ label: "Poor", blocks: 2 });
  });

  it("returns Weak (1 block, red) below 0.30", () => {
    expect(signalLevelFor(0.29)).toMatchObject({ label: "Weak", blocks: 1, color: "#EF4444" });
    expect(signalLevelFor(0)).toMatchObject({ label: "Weak", blocks: 1 });
  });
});
