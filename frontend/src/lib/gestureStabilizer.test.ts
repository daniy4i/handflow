import { describe, expect, it } from "vitest";

import { GestureStabilizer } from "./gestureStabilizer";
import type { GestureStabilizerConfig } from "./recognitionConstants";

const CONFIG: GestureStabilizerConfig = {
  minHoldMs: 700,
  minConfidence: 0.8,
  cooldownMs: 1500,
  windowSize: 10,
};

function feed(
  stabilizer: GestureStabilizer,
  label: string,
  confidence: number,
  startMs: number,
  stepMs: number,
  count: number,
) {
  let last;
  for (let i = 0; i < count; i += 1) {
    last = stabilizer.update(label, confidence, startMs + i * stepMs);
  }
  return last!;
}

describe("GestureStabilizer", () => {
  it("confirms a gesture held stably above the confidence threshold", () => {
    const stabilizer = new GestureStabilizer(CONFIG);

    // 8 frames * 100ms = 800ms, past minHoldMs (700ms).
    const snapshot = feed(stabilizer, "GOOD", 0.9, 0, 100, 8);

    expect(snapshot.confirmedGesture).toBe("GOOD");
    expect(snapshot.holdProgress).toBe(1);
  });

  it("does not confirm a gesture below the confidence threshold even if held", () => {
    const stabilizer = new GestureStabilizer(CONFIG);

    const snapshot = feed(stabilizer, "STOP", 0.6, 0, 100, 10);

    expect(snapshot.confirmedGesture).toBeNull();
    expect(snapshot.candidateGesture).toBe("");
  });

  it("does not confirm a gesture that flickers between labels", () => {
    const stabilizer = new GestureStabilizer(CONFIG);
    const labels = ["GOOD", "BAD", "GOOD", "BAD", "GOOD", "BAD"];

    let confirmed: string | null = null;
    labels.forEach((label, index) => {
      const snapshot = stabilizer.update(label, 0.9, index * 100);
      confirmed = confirmed ?? snapshot.confirmedGesture;
    });

    expect(confirmed).toBeNull();
  });

  it("does not confirm a gesture on the first detection frame even at high confidence", () => {
    const stabilizer = new GestureStabilizer(CONFIG);

    const snapshot = stabilizer.update("GOOD", 0.99, 1000);

    expect(snapshot.candidateGesture).toBe("GOOD");
    expect(snapshot.confirmedGesture).toBeNull();
    expect(snapshot.holdProgress).toBe(0);
  });

  it("blocks a duplicate confirmation of the same gesture during its cooldown", () => {
    const stabilizer = new GestureStabilizer(CONFIG);

    const first = feed(stabilizer, "HELLO", 0.9, 0, 100, 8);
    expect(first.confirmedGesture).toBe("HELLO");

    // Still well within the 1500ms cooldown.
    const second = stabilizer.update("HELLO", 0.9, 700 + 1000);
    expect(second.confirmedGesture).toBeNull();
    expect(second.isCoolingDown).toBe(true);

    // Cooldown fully elapsed — the still-held streak is eligible again.
    const third = stabilizer.update("HELLO", 0.9, 700 + 1500 + 10);
    expect(third.confirmedGesture).toBe("HELLO");
  });

  it("does not let one gesture's cooldown block a different gesture", () => {
    const stabilizer = new GestureStabilizer(CONFIG);

    const good = feed(stabilizer, "GOOD", 0.9, 0, 100, 8);
    expect(good.confirmedGesture).toBe("GOOD");

    // BAD starts a fresh streak immediately after GOOD confirms — GOOD's
    // cooldown must not apply to it.
    const bad = feed(stabilizer, "BAD", 0.9, 800, 100, 8);
    expect(bad.confirmedGesture).toBe("BAD");
  });

  it("clears candidate and cooldown state on reset", () => {
    const stabilizer = new GestureStabilizer(CONFIG);

    feed(stabilizer, "OKAY", 0.9, 0, 100, 8); // confirms and starts a cooldown
    stabilizer.reset();

    const snapshot = stabilizer.update("OKAY", 0.9, 100);

    expect(snapshot.confirmedGesture).toBeNull();
    expect(snapshot.holdProgress).toBe(0);
    expect(snapshot.isCoolingDown).toBe(false);
  });
});
