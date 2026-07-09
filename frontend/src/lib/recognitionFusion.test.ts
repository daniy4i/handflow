/**
 * Tests for the normalized recognition fusion layer. Covers every
 * rejection reason (wrong_mode, low_confidence, unstable, cooldown,
 * duplicate_hold, no_hand, engine_disabled, frame_inference_disabled,
 * stale_prediction), the full status walk
 * (idle -> candidate -> holding -> confirmed -> cooldown ->
 * reset_required -> no_hand), the exact result shape, and the
 * deliberately-preserved letter behavior (double letters do NOT require
 * a neutral reset -- that rule is gestures-only, per spec).
 */
import { describe, expect, it } from "vitest";

import {
  IDLE_RESULT,
  RecognitionFusion,
  toFusionInput,
  type FusionContext,
  type FusionInput,
} from "./recognitionFusion";

// Small, round numbers so test timelines stay readable.
const LETTER_CONFIG = { minHoldMs: 200, minConfidence: 0.7, cooldownMs: 300, windowSize: 10 };
const GESTURE_CONFIG = { minHoldMs: 300, minConfidence: 0.8, cooldownMs: 500, windowSize: 10 };

const GESTURE_LIVE: FusionContext = {
  recognitionMode: "gesture",
  appMode: "live",
  detrEnabled: false,
  frameInferenceEnabled: false,
};
const SPELLING_LIVE: FusionContext = { ...GESTURE_LIVE, recognitionMode: "spelling" };

function makeFusion() {
  const fusion = new RecognitionFusion({ letter: LETTER_CONFIG, gesture: GESTURE_CONFIG });
  let frameId = 0;
  const feed = (
    partial: Partial<FusionInput> & { label: string; timestampMs: number },
    context: FusionContext = GESTURE_LIVE,
  ) =>
    fusion.process(
      {
        engine: "rule_gesture",
        type: "gesture",
        confidence: 0.9,
        frameId: ++frameId,
        bbox: null,
        ...partial,
      },
      context,
    );
  return { fusion, feed };
}

describe("result shape + idle", () => {
  it("a fresh fusion reports idle until something is processed", () => {
    const { fusion } = makeFusion();
    expect(fusion.getLastResult()).toEqual(IDLE_RESULT);
    expect(IDLE_RESULT.status).toBe("idle");
  });

  it("every result carries the exact normalized shape", () => {
    const { feed } = makeFusion();
    const result = feed({ label: "STOP", timestampMs: 1_000 });
    expect(Object.keys(result).sort()).toEqual(
      ["bbox", "confidence", "confirmedAt", "engine", "holdProgress", "label", "reason", "status", "type"].sort(),
    );
  });

  it("DETR detections carry their bbox through; other engines stay null", () => {
    const { feed } = makeFusion();
    const detrContext: FusionContext = {
      ...GESTURE_LIVE,
      detrEnabled: true,
      frameInferenceEnabled: true,
    };
    const withBox = feed(
      { engine: "detr", label: "HELLO", timestampMs: 1_000, bbox: [0.5, 0.5, 0.2, 0.2] },
      detrContext,
    );
    expect(withBox.bbox).toEqual([0.5, 0.5, 0.2, 0.2]);
    expect(withBox.engine).toBe("detr");
    const without = feed({ label: "HELLO", timestampMs: 1_100 });
    expect(without.bbox).toBeNull();
  });
});

describe("status walk: candidate -> holding -> confirmed -> cooldown -> reset_required", () => {
  it("walks the full gesture lifecycle with confirmedAt set exactly once", () => {
    const { feed } = makeFusion();
    let t = 10_000;

    const first = feed({ label: "STOP", timestampMs: t });
    expect(first.status).toBe("candidate");
    expect(first.holdProgress).toBe(0);
    expect(first.confirmedAt).toBeNull();

    const mid = feed({ label: "STOP", timestampMs: (t += 150) });
    expect(mid.status).toBe("holding");
    expect(mid.holdProgress).toBeGreaterThan(0);
    expect(mid.holdProgress).toBeLessThan(1);

    const confirmed = feed({ label: "STOP", timestampMs: (t += 200) }); // 350ms held > 300
    expect(confirmed.status).toBe("confirmed");
    expect(confirmed.label).toBe("STOP");
    expect(confirmed.confirmedAt).toBe(t);
    expect(confirmed.holdProgress).toBe(1);

    // still inside the 500ms cooldown window
    const cooling = feed({ label: "STOP", timestampMs: (t += 200) });
    expect(cooling.status).toBe("cooldown");
    expect(cooling.reason).toBe("cooldown");

    // cooldown expired but the hand never left STOP: neutral required
    const stuck = feed({ label: "STOP", timestampMs: (t += 400) }); // 600ms past confirm
    expect(stuck.status).toBe("reset_required");
    expect(stuck.reason).toBe("duplicate_hold");

    // neutral (no hand) clears the requirement...
    const neutral = feed({ label: "", timestampMs: (t += 100) });
    expect(neutral.status).toBe("no_hand");

    // ...and the same gesture may start a fresh hold and confirm again
    const again = feed({ label: "STOP", timestampMs: (t += 100) });
    expect(again.status).toBe("candidate");
    const reconfirmed = feed({ label: "STOP", timestampMs: (t += 350) });
    expect(reconfirmed.status).toBe("confirmed");
  });

  it("a DIFFERENT gesture also clears the neutral requirement", () => {
    const { feed } = makeFusion();
    let t = 20_000;
    feed({ label: "STOP", timestampMs: t });
    feed({ label: "STOP", timestampMs: (t += 350) }); // confirmed
    // switch to another gesture past the cooldown window
    const other = feed({ label: "HELLO", timestampMs: (t += 600) });
    expect(other.status).toBe("candidate");
    // back to STOP: neutral was satisfied by the label change
    const back = feed({ label: "STOP", timestampMs: (t += 350) });
    expect(["candidate", "rejected"]).toContain(back.status); // fresh start, never reset_required
    expect(back.reason === "duplicate_hold").toBe(false);
  });
});

describe("rejection reason: wrong_mode", () => {
  it("gesture input in Spelling Mode", () => {
    const { feed } = makeFusion();
    const result = feed({ label: "STOP", timestampMs: 1_000 }, SPELLING_LIVE);
    expect(result.status).toBe("rejected");
    expect(result.reason).toBe("wrong_mode");
  });

  it("letter input in Gesture Mode (covers the letter_in_gesture_mode hint)", () => {
    const { feed } = makeFusion();
    const result = feed(
      { engine: "landmark", type: "letter", label: "A", timestampMs: 1_000 },
      GESTURE_LIVE,
    );
    expect(result.reason).toBe("wrong_mode");
  });

  it("anything in Demo Mode -- live engines are isolated from it", () => {
    const { feed } = makeFusion();
    const result = feed(
      { label: "STOP", timestampMs: 1_000 },
      { ...GESTURE_LIVE, appMode: "demo" },
    );
    expect(result.reason).toBe("wrong_mode");
  });

  it("scripted demo input never enters live recognition", () => {
    const { feed } = makeFusion();
    const result = feed({ engine: "demo", label: "STOP", timestampMs: 1_000 });
    expect(result.reason).toBe("wrong_mode");
  });

  it("DETR outside Gesture Mode, even fully enabled", () => {
    const { feed } = makeFusion();
    const result = feed(
      { engine: "detr", label: "HELLO", timestampMs: 1_000 },
      { ...SPELLING_LIVE, detrEnabled: true, frameInferenceEnabled: true },
    );
    expect(result.reason).toBe("wrong_mode");
  });
});

describe("rejection reason: engine gates", () => {
  it("engine_disabled: DETR input while the user has not enabled it", () => {
    const { feed } = makeFusion();
    const result = feed(
      { engine: "detr", label: "HELLO", timestampMs: 1_000 },
      { ...GESTURE_LIVE, detrEnabled: false, frameInferenceEnabled: true },
    );
    expect(result.status).toBe("rejected");
    expect(result.reason).toBe("engine_disabled");
  });

  it("frame_inference_disabled: DETR enabled by the user but backend flag off", () => {
    const { feed } = makeFusion();
    const result = feed(
      { engine: "detr", label: "HELLO", timestampMs: 1_000 },
      { ...GESTURE_LIVE, detrEnabled: true, frameInferenceEnabled: false },
    );
    expect(result.reason).toBe("frame_inference_disabled");
  });
});

describe("rejection reason: low_confidence", () => {
  it("below the per-type floor never reaches the stabilizer", () => {
    const { feed } = makeFusion();
    const gesture = feed({ label: "STOP", confidence: 0.79, timestampMs: 1_000 });
    expect(gesture.reason).toBe("low_confidence");
    const letter = feed(
      { engine: "landmark", type: "letter", label: "A", confidence: 0.69, timestampMs: 1_100 },
      SPELLING_LIVE,
    );
    expect(letter.reason).toBe("low_confidence");
    // a dip does not destroy an in-progress hold
    const { feed: feed2 } = makeFusion();
    feed2({ label: "STOP", timestampMs: 2_000 });
    feed2({ label: "STOP", confidence: 0.5, timestampMs: 2_100 }); // dip -> rejected
    const resumed = feed2({ label: "STOP", timestampMs: 2_200 });
    expect(resumed.status).toBe("holding"); // streak survived the dip
  });
});

describe("rejection reason: unstable", () => {
  it("a label change that breaks an in-progress hold is surfaced once", () => {
    const { feed } = makeFusion();
    feed({ label: "STOP", timestampMs: 1_000 });
    const holding = feed({ label: "STOP", timestampMs: 1_150 });
    expect(holding.status).toBe("holding");

    const broken = feed({ label: "HELLO", timestampMs: 1_250 });
    expect(broken.status).toBe("rejected");
    expect(broken.reason).toBe("unstable");

    // the new label proceeds normally afterwards
    const next = feed({ label: "HELLO", timestampMs: 1_350 });
    expect(next.status).toBe("holding");
    expect(next.label).toBe("HELLO");
  });
});

describe("rejection reason: no_hand", () => {
  it("an empty frame reports no_hand and resets running holds", () => {
    const { feed } = makeFusion();
    feed({ label: "STOP", timestampMs: 1_000 });
    feed({ label: "STOP", timestampMs: 1_200 }); // holding
    const gone = feed({ label: "", timestampMs: 1_300 });
    expect(gone.status).toBe("no_hand");
    expect(gone.reason).toBe("no_hand");
    // reappearing starts from zero, not from the interrupted hold
    const back = feed({ label: "STOP", timestampMs: 1_400 });
    expect(back.status).toBe("candidate");
    expect(back.holdProgress).toBe(0);
  });
});

describe("rejection reason: stale_prediction", () => {
  it("a repeated frameId is stale and does not advance state", () => {
    const { fusion } = makeFusion();
    const input: FusionInput = {
      engine: "rule_gesture",
      type: "gesture",
      label: "STOP",
      confidence: 0.9,
      frameId: 42,
      timestampMs: 1_000,
      bbox: null,
    };
    expect(fusion.process(input, GESTURE_LIVE).status).toBe("candidate");
    const replay = fusion.process({ ...input, timestampMs: 1_100 }, GESTURE_LIVE);
    expect(replay.status).toBe("rejected");
    expect(replay.reason).toBe("stale_prediction");
  });

  it("an out-of-order older frame is stale; a cross-source jump re-bases", () => {
    const { fusion } = makeFusion();
    const at = (frameId: number, timestampMs: number): FusionInput => ({
      engine: "rule_gesture",
      type: "gesture",
      label: "STOP",
      confidence: 0.9,
      frameId,
      timestampMs,
      bbox: null,
    });
    fusion.process(at(1_000_000_100, 1_000), GESTURE_LIVE); // DETR-range id
    const older = fusion.process(at(1_000_000_050, 1_100), GESTURE_LIVE);
    expect(older.reason).toBe("stale_prediction");
    // switching back to WebSocket ids (a huge backward jump) is accepted
    const wsAgain = fusion.process(at(1_234, 1_200), GESTURE_LIVE);
    expect(wsAgain.reason).not.toBe("stale_prediction");
  });
});

describe("letters keep double-letter behavior (no gesture-style neutral rule)", () => {
  it("a continuously held letter re-confirms after its cooldown, without a neutral", () => {
    const fusion = new RecognitionFusion({ letter: LETTER_CONFIG, gesture: GESTURE_CONFIG });
    let frameId = 0;
    let t = 50_000;
    const feedLetter = (timestampMs: number) =>
      fusion.process(
        {
          engine: "landmark",
          type: "letter",
          label: "L",
          confidence: 0.9,
          frameId: ++frameId,
          timestampMs,
          bbox: null,
        },
        SPELLING_LIVE,
      );

    feedLetter(t);
    const first = feedLetter((t += 250)); // 250ms > 200ms hold
    expect(first.status).toBe("confirmed");

    const during = feedLetter((t += 200)); // inside 300ms cooldown
    expect(during.status).toBe("cooldown");

    // hold straight through cooldown + a fresh hold window: second "L"
    const second = feedLetter((t += 300));
    expect(second.status).toBe("confirmed");
    expect(second.reason).toBeNull();
  });
});

describe("toFusionInput adapter", () => {
  it("maps pipeline prediction types onto normalized fusion types", () => {
    const shared = { engine: "rule_gesture" as const, prediction: "STOP", confidence: 0.9, frameId: 1, timestampMs: 1 };
    expect(toFusionInput({ ...shared, predictionType: "word" }).type).toBe("gesture");
    expect(toFusionInput({ ...shared, predictionType: "letter" }).type).toBe("letter");
    expect(toFusionInput({ ...shared, predictionType: "letter_in_gesture_mode" }).type).toBe("letter");
    const none = toFusionInput({ ...shared, predictionType: "none" });
    expect(none.label).toBe(""); // forces the no-hand path
  });
});
