import { describe, expect, it } from "vitest";

import { LetterStabilizer } from "./letterStabilizer";
import type { LetterStabilizerConfig } from "./recognitionConstants";

const CONFIG: LetterStabilizerConfig = {
  minHoldMs: 500,
  minConfidence: 0.78,
  cooldownMs: 700,
  windowSize: 10,
};

function feed(
  stabilizer: LetterStabilizer,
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

describe("LetterStabilizer", () => {
  it("confirms a letter held consistently above the confidence threshold", () => {
    const stabilizer = new LetterStabilizer(CONFIG);

    // 6 frames * 100ms = 500ms, matching minHoldMs.
    const snapshot = feed(stabilizer, "A", 0.9, 0, 100, 6);

    expect(snapshot.confirmedLetter).toBe("A");
    expect(snapshot.holdProgress).toBe(1);
  });

  it("does not confirm a prediction that flickers between letters", () => {
    const stabilizer = new LetterStabilizer(CONFIG);
    const labels = ["A", "B", "A", "B", "A", "B", "A", "B"];

    let confirmed: string | null = null;
    labels.forEach((label, index) => {
      const snapshot = stabilizer.update(label, 0.9, index * 100);
      confirmed = confirmed ?? snapshot.confirmedLetter;
    });

    expect(confirmed).toBeNull();
  });

  it("does not confirm a low-confidence prediction even if held", () => {
    const stabilizer = new LetterStabilizer(CONFIG);

    const snapshot = feed(stabilizer, "A", 0.5, 0, 100, 10);

    expect(snapshot.confirmedLetter).toBeNull();
    expect(snapshot.candidateLetter).toBe("");
  });

  it("does not reset an in-progress hold on a momentary confidence dip for the same letter", () => {
    const stabilizer = new LetterStabilizer(CONFIG);

    stabilizer.update("A", 0.9, 0);
    stabilizer.update("A", 0.9, 200);
    const dipped = stabilizer.update("A", 0.72, 300);
    const confirmed = stabilizer.update("A", 0.9, 500);

    expect(dipped.candidateLetter).toBe("A");
    expect(dipped.confirmedLetter).toBeNull();
    expect(confirmed.confirmedLetter).toBe("A");
  });

  it("does reset an in-progress hold when a different low-confidence label appears", () => {
    const stabilizer = new LetterStabilizer(CONFIG);

    stabilizer.update("A", 0.9, 0);
    stabilizer.update("A", 0.9, 200);
    const flicker = stabilizer.update("B", 0.72, 300);
    const notConfirmedYet = stabilizer.update("A", 0.9, 500);

    expect(flicker.candidateLetter).toBe("");
    expect(notConfirmedYet.confirmedLetter).toBeNull();
    expect(notConfirmedYet.holdProgress).toBe(0);
  });

  it("blocks a duplicate confirmation while the cooldown is active", () => {
    const stabilizer = new LetterStabilizer(CONFIG);

    const first = feed(stabilizer, "L", 0.9, 0, 100, 6);
    expect(first.confirmedLetter).toBe("L");

    // Keep holding "L" well past minHoldMs again, but still inside cooldownMs (700ms).
    const second = stabilizer.update("L", 0.9, 500 + 600);
    expect(second.confirmedLetter).toBeNull();
    expect(second.isCoolingDown).toBe(true);

    // Once the cooldown has fully elapsed, the still-held streak (whose start
    // time never moved while blocked) is immediately eligible again.
    const third = stabilizer.update("L", 0.9, 500 + 700 + 10);
    expect(third.confirmedLetter).toBe("L");
  });

  it("clears candidate state on reset", () => {
    const stabilizer = new LetterStabilizer(CONFIG);

    feed(stabilizer, "A", 0.9, 0, 100, 3);
    stabilizer.reset();

    const snapshot = stabilizer.update("A", 0.9, 1000);

    // A fresh streak of one frame cannot have accumulated any hold time.
    expect(snapshot.confirmedLetter).toBeNull();
    expect(snapshot.holdProgress).toBe(0);
    expect(snapshot.isCoolingDown).toBe(false);
  });
});
