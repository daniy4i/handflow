/**
 * Tests for the DETR Enhanced Gesture Engine policy module, covering the
 * six required scenarios: option hidden in Spelling Mode, hidden in Demo
 * Mode, privacy notice before enabling, backend-unavailable state, bbox
 * overlay rect math, and DETR predictions flowing through the SAME
 * GestureStabilizer fusion layer as rule-based gestures (never straight
 * into sentenceBuilder).
 */
import { describe, expect, it } from "vitest";

import {
  DETR_ENABLE_BUTTON_LABEL,
  DETR_PRIVACY_NOTICE,
  DETR_SHIPPED_GESTURE_WORDS,
  activeEngineBadge,
  computeBboxRects,
  detrReducer,
  evaluatedGestureWords,
  filterShippedDetections,
  isDetrOptionVisible,
  mapDetrLabel,
  recommendedConfidenceLabel,
  shouldDeactivateDetr,
  toGesturePrediction,
  type DetrCapability,
  type DetrDetection,
  type DetrUiState,
} from "./detrEngine";
import { GestureStabilizer } from "./gestureStabilizer";
import { GESTURE_STABILIZER } from "./recognitionConstants";

function detection(
  label: string,
  confidence: number,
  bbox: [number, number, number, number] = [0.5, 0.5, 0.2, 0.2],
): DetrDetection {
  return { label, type: "gesture", confidence, bbox, engine: "detr", inference_ms: 12 };
}

const availableCapability: DetrCapability = {
  engine: "detr",
  available: true,
  reason: null,
  evaluation: {
    model_version: "fixture",
    trained_classes: ["hello", "thank_you", "i_love_you", "stop", "good", "okay"],
    shippable_classes: ["hello", "thank_you", "i_love_you", "stop"],
    recommended_threshold: 0.6,
    evaluation_date: "2026-07-09T00:00:00+00:00",
    negative_false_positive_rate: 0.02,
    limitations: ["fixture"],
  },
};

describe("DETR option visibility", () => {
  it("is hidden in Spelling Mode", () => {
    expect(isDetrOptionVisible("spelling", "live")).toBe(false);
    expect(shouldDeactivateDetr("spelling", "live")).toBe(true);
  });

  it("is hidden in Demo Mode", () => {
    expect(isDetrOptionVisible("gesture", "demo")).toBe(false);
    expect(isDetrOptionVisible("spelling", "demo")).toBe(false);
    expect(shouldDeactivateDetr("gesture", "demo")).toBe(true);
  });

  it("is visible only in Gesture Mode + Live Mode", () => {
    expect(isDetrOptionVisible("gesture", "live")).toBe(true);
  });
});

describe("consent flow (DETR is never default)", () => {
  const available: DetrUiState = { phase: "available" };

  it("shows the privacy notice step before enabling -- never enables directly", () => {
    const afterRequest = detrReducer(available, { type: "request-enable" });
    expect(afterRequest.phase).toBe("consent");

    // the notice text itself is the spec'd wording, verbatim
    expect(DETR_PRIVACY_NOTICE).toBe(
      "This mode processes camera frames for gesture detection. " +
        "Standard Spelling Mode sends only hand landmarks.",
    );
    expect(DETR_ENABLE_BUTTON_LABEL).toBe("Enable Enhanced Gesture Engine");

    // only an explicit confirm from the consent step enables
    expect(detrReducer(afterRequest, { type: "confirm-enable" }).phase).toBe("enabled");
    // confirm from any other state is a no-op (cannot skip the notice)
    expect(detrReducer(available, { type: "confirm-enable" })).toEqual(available);
    // cancel returns to available, still disabled
    expect(detrReducer(afterRequest, { type: "cancel-consent" }).phase).toBe("available");
  });

  it("switching to Spelling Mode disables the DETR path", () => {
    const enabled: DetrUiState = { phase: "enabled" };
    const next = detrReducer(enabled, {
      type: "context-changed",
      recognitionMode: "spelling",
      appMode: "live",
    });
    expect(next.phase).toBe("available");
  });

  it("switching to Demo Mode tears down live inference and pending consent", () => {
    const enabled: DetrUiState = { phase: "enabled" };
    expect(
      detrReducer(enabled, { type: "context-changed", recognitionMode: "gesture", appMode: "demo" })
        .phase,
    ).toBe("available");
    const consent: DetrUiState = { phase: "consent" };
    expect(
      detrReducer(consent, { type: "context-changed", recognitionMode: "gesture", appMode: "demo" })
        .phase,
    ).toBe("available");
  });
});

describe("backend unavailable state", () => {
  it("capability with available=false lands in the disabled state with the reason", () => {
    const state = detrReducer(
      { phase: "checking" },
      {
        type: "capability",
        capability: {
          engine: "detr",
          available: false,
          reason: "DETR unavailable: ENABLE_DETR_GESTURE_ENGINE is off",
        },
      },
    );
    expect(state).toEqual({
      phase: "unavailable",
      reason: "DETR unavailable: ENABLE_DETR_GESTURE_ENGINE is off",
    });
    // request-enable is a no-op while unavailable
    expect(detrReducer(state, { type: "request-enable" })).toEqual(state);
  });

  it("an enabled engine that becomes unavailable shuts off", () => {
    const state = detrReducer(
      { phase: "enabled" },
      { type: "capability", capability: { engine: "detr", available: false, reason: null } },
    );
    expect(state.phase).toBe("unavailable");
  });

  it("a capability update never silently enables", () => {
    const state = detrReducer(
      { phase: "checking" },
      { type: "capability", capability: { engine: "detr", available: true, reason: null } },
    );
    expect(state.phase).toBe("available"); // available, NOT enabled
  });
});

describe("evaluated gesture display", () => {
  it("renders evaluated safe gestures from backend metadata while hiding experimental labels", () => {
    // `stop` appears in this capability on purpose: it is mapped but not
    // in DETR_SHIPPED_GESTURE_WORDS, so the UI helper must not expose it.
    expect(evaluatedGestureWords(availableCapability)).toEqual([
      "HELLO",
      "THANK YOU",
      "I LOVE YOU",
    ]);
  });

  it("falls back to the pinned safe list if an older backend lacks evaluation metadata", () => {
    expect(evaluatedGestureWords({ engine: "detr", available: true, reason: null })).toEqual([
      "HELLO",
      "THANK YOU",
      "I LOVE YOU",
    ]);
  });

  it("formats the model confidence threshold for the consent panel", () => {
    expect(recommendedConfidenceLabel(availableCapability)).toBe("≥ 60%");
    expect(recommendedConfidenceLabel(null)).toBe("evaluation threshold");
  });
});

describe("active engine badge", () => {
  it("names the running engine for every combination", () => {
    expect(activeEngineBadge("spelling", false)).toBe("Landmark Engine");
    expect(activeEngineBadge("gesture", false)).toBe("Rule Gesture Engine");
    expect(activeEngineBadge("gesture", true)).toBe("DETR Enhanced Engine");
  });
});

describe("bbox overlay rects", () => {
  it("converts normalized cxcywh to pixel rects", () => {
    const [rect] = computeBboxRects([detection("hello", 0.9, [0.5, 0.5, 0.2, 0.4])], 640, 480);
    expect(rect.x).toBeCloseTo((0.5 - 0.1) * 640);
    expect(rect.y).toBeCloseTo((0.5 - 0.2) * 480);
    expect(rect.width).toBeCloseTo(0.2 * 640);
    expect(rect.height).toBeCloseTo(0.4 * 480);
    expect(rect.label).toBe("HELLO"); // mapped for display
    expect(rect.confidence).toBe(0.9);
  });

  it("clamps rects that spill past the canvas edges", () => {
    const [rect] = computeBboxRects([detection("stop", 0.8, [0.02, 0.02, 0.2, 0.2])], 100, 100);
    expect(rect.x).toBe(0);
    expect(rect.y).toBe(0);
    expect(rect.width).toBeCloseTo(12); // (0.02 + 0.1) * 100
    expect(rect.height).toBeCloseTo(12);
  });

  it("supports a mirrored preview", () => {
    const [rect] = computeBboxRects([detection("okay", 0.8, [0.2, 0.5, 0.1, 0.1])], 100, 100, true);
    expect(rect.x).toBeCloseTo((1 - 0.2 - 0.05) * 100);
  });
});

describe("fusion: DETR predictions go through the gesture stabilizer", () => {
  it("maps DETR classes onto the exact rule-gesture vocabulary", () => {
    expect(mapDetrLabel("hello")).toBe("HELLO");
    expect(mapDetrLabel("thank_you")).toBe("THANK YOU");
    expect(mapDetrLabel("i_love_you")).toBe("I LOVE YOU");
    expect(mapDetrLabel("not_a_class")).toBeNull();
  });

  it("picks the highest-confidence SHIPPED detection as the prediction", () => {
    const prediction = toGesturePrediction([
      detection("hello", 0.6),
      detection("thank_you", 0.9),
      detection("unknown_class", 0.99), // unmappable -- ignored defensively
      detection("stop", 0.99), // experimental (unmeasured) -- ignored too
    ]);
    expect(prediction).toEqual({ label: "THANK YOU", confidence: 0.9 });
    expect(toGesturePrediction([])).toBeNull();
  });

  it("only evaluation-passed gestures are shipped; experimental ones are filtered out entirely", () => {
    // Pinned to the 2026-07-08 evaluation: these three passed the per-class
    // gates; stop/good/okay had zero labeled data and must stay invisible.
    expect(DETR_SHIPPED_GESTURE_WORDS).toEqual(["HELLO", "THANK YOU", "I LOVE YOU"]);
    const kept = filterShippedDetections([
      detection("hello", 0.9),
      detection("stop", 0.95),      // experimental: untrained head could emit it
      detection("good", 0.9),       // experimental
      detection("okay", 0.9),       // experimental
      detection("i_love_you", 0.8),
      detection("garbage", 0.99),   // unknown label
    ]);
    expect(kept.map((d) => d.label)).toEqual(["hello", "i_love_you"]);
  });

  it("confirms through the REAL GestureStabilizer hold window, never instantly", () => {
    // Exactly how TranslateExperience routes it: the mapped prediction is
    // fed frame-by-frame into the same stabilizer instance the rule
    // engine uses. A single detection must NOT confirm a word.
    const stabilizer = new GestureStabilizer(GESTURE_STABILIZER);
    const prediction = toGesturePrediction([detection("thank_you", 0.95)]);
    expect(prediction).not.toBeNull();

    let confirmed: string | null = null;
    let now = 100_000;
    const first = stabilizer.update(prediction!.label, prediction!.confidence, now);
    expect(first.confirmedGesture).toBeNull(); // no instant insertion

    for (let i = 0; i < 60 && !confirmed; i += 1) {
      now += 100; // steady 10fps DETR-style feed
      confirmed = stabilizer.update(prediction!.label, prediction!.confidence, now).confirmedGesture;
    }
    expect(confirmed).toBe("THANK YOU");
  });

  it("an empty DETR frame resets the hold instead of accumulating it", () => {
    const stabilizer = new GestureStabilizer(GESTURE_STABILIZER);
    let now = 200_000;
    for (let i = 0; i < 3; i += 1) {
      now += 100;
      stabilizer.update("STOP", 0.9, now);
    }
    stabilizer.reset(); // what the pipeline does when toGesturePrediction() is null
    now += 100;
    const snapshot = stabilizer.update("STOP", 0.9, now);
    expect(snapshot.confirmedGesture).toBeNull();
    expect(snapshot.holdProgress).toBeLessThan(0.2);
  });
});
