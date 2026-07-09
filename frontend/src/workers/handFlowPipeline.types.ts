// Shared message-protocol types between the main thread and
// handFlowPipeline.worker.ts. Kept dependency-free (no "use client", no
// component imports) so both the worker and any DOM-side consumer can
// import from here without pulling in React.

export type Handedness = "Left" | "Right";

export type NormalizedPoint = { x: number; y: number; z: number };

/** One detected hand's landmarks, tagged by MediaPipe's own handedness
 * label rather than array index -- that index isn't stable across frames
 * when a hand drops out and re-enters. */
export type TrackedHand = {
  handedness: Handedness;
  landmarks: NormalizedPoint[];
  /** MediaPipe's handedness classification confidence for this hand. */
  score: number;
};

export type RecognitionMode = "spelling" | "gesture";
export type PredictionType = "letter" | "word" | "none" | "letter_in_gesture_mode";

export type TopPrediction = {
  prediction: string;
  confidence: number;
};

export type EnsembleInfo = {
  nn_prediction: string | null;
  nn_confidence: number | null;
  gesture_prediction: string | null;
  gesture_confidence: number | null;
  override_applied: boolean;
};

export type SessionAccuracy = {
  stability_score: number | null;
  dominant_letter: string | null;
  frame_count: number;
  recommendation: string | null;
};

/** One hand's recognition state, distilled from the backend's WS response. */
export type HandPrediction = {
  prediction: string;
  predictionType: PredictionType;
  confidence: number;
  top3: TopPrediction[];
  ensemble: EnsembleInfo | null;
  gestureWarning: string | null;
  gestureConf: number | null;
  sessionAccuracy: SessionAccuracy | null;
};

/** Messages the main thread sends into the worker. */
export type MainToWorkerMessage =
  | { type: "mode"; mode: RecognitionMode }
  | { type: "frame"; frameId: number; bitmap: ImageBitmap; timestampMs: number };

/**
 * Messages the worker sends back to the main thread. Split into two
 * independent streams that fire at very different rates:
 *  - "landmarks" fires once per processed camera frame (~capture rate) --
 *    purely local MediaPipe output, for drawing the overlay. Never waits on
 *    the network.
 *  - "prediction" fires once per backend WS response (rate-limited,
 *    network-dependent) -- for the word/sentence-building pipeline.
 * Keeping them separate means the high-frequency overlay data never has to
 * flow through the same state used for word-building, and vice versa.
 */
export type WorkerToMainMessage =
  | { type: "landmarks"; frameId: number; hands: TrackedHand[] }
  | {
      type: "prediction";
      hands: Partial<Record<Handedness, HandPrediction>>;
      handCount: number;
      activeHand: Handedness | null;
      inferenceMs: number;
      frameId: number;
      totalFrames: number;
      wsLatencyMs: number;
    }
  | { type: "connection"; isConnected: boolean };
