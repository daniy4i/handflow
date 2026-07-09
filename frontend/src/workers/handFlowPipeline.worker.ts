/// <reference lib="webworker" />

// The per-frame HANDFLOW pipeline: MediaPipe hand-landmark extraction (WASM,
// via @mediapipe/tasks-vision) and the WebSocket connection to the backend
// both live here, off the main thread, so neither can contend with React/
// DOM rendering. HandFlowNet inference and the gesture-rules check still run
// server-side exactly as before (see backend/model/predictor.py) -- this
// worker only relocates the *client-side* half of the pipeline: turning
// camera frames into landmarks, and owning the round trip to the backend
// that classifies them. Model logic is unchanged.
//
// Two independent message streams go back to the main thread (see
// handFlowPipeline.types.ts): "landmarks" (fast, local, for drawing the
// overlay) and "prediction" (network-dependent, for the word/sentence
// builder). The main thread only ever draws and updates UI state -- no
// inference work happens there.

import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

import { WS_URL } from "@/src/lib/env";
import type {
  Handedness,
  HandPrediction,
  MainToWorkerMessage,
  RecognitionMode,
  SessionAccuracy,
  TrackedHand,
  WorkerToMainMessage,
} from "./handFlowPipeline.types";

declare const self: DedicatedWorkerGlobalScope;

const WASM_FILESET_PATH = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";
const MODEL_ASSET_PATH =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

// Mirrors HandTracker.tsx's previous hands.setOptions() call: maxNumHands ->
// numHands, minDetectionConfidence -> minHandDetectionConfidence,
// minTrackingConfidence -> minTrackingConfidence. minHandPresenceConfidence
// has no equivalent in the old config, so it's left at the library default
// rather than guessed.
//
// Tuned down (0.75 -> 0.65) from the original 0.75/0.75 pair: detection
// only has to clear this bar once, at hand entry, to start tracking at
// all -- lowering it should cut missed-detection frames (a hand present
// but reported as "no hands detected") at the cost of slightly more
// false-positive detections on ambiguous shapes, which the temporal
// stabilizer and LandmarkFilter's smoothing are both already positioned to
// absorb.
//
// Tuned up (0.75 -> 0.85) from the original: once tracking, this is the bar
// for *continuing* to trust the tracked hand frame-to-frame rather than
// falling back to full re-detection -- raising it makes MediaPipe abandon
// a degrading/drifting track sooner, feeding LandmarkFilter cleaner
// landmarks with less accumulated drift for it to smooth away.
//
// Named, colocated, and easy to flip independently for a same-night A/B —
// see model/landmark_filter.py's MIN_CUTOFF_HZ/BETA for the smoothing side
// of this same tuning pass.
const NUM_HANDS = 2;
const MIN_HAND_DETECTION_CONFIDENCE = 0.65;
const MIN_TRACKING_CONFIDENCE = 0.85;

const SEND_FPS = 20;
const SEND_FRAME_INTERVAL_MS = 1000 / SEND_FPS;
const MAX_RECONNECT_DELAY_MS = 8000;

function post(message: WorkerToMainMessage, transfer: Transferable[] = []): void {
  self.postMessage(message, transfer);
}

// ---------------------------------------------------------------------------
// WebSocket connection (ported from the previous useHandFlowWebSocket.ts --
// same reconnect-with-backoff behavior, just living here instead of a hook).
// ---------------------------------------------------------------------------

// No "stop reconnecting" flag is needed here: when useHandFlowPipeline
// unmounts, it calls worker.terminate() directly, which halts this whole
// worker (including any pending reconnect timer) immediately -- there's no
// graceful in-worker shutdown message to react to.
let socket: WebSocket | null = null;
let connecting = false;
let reconnectDelayMs = 1000;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let connectionId = 0;
let currentMode: RecognitionMode = "spelling";
let lastSentAt = 0;
const lastSessionAccuracyByHand: Partial<Record<Handedness, SessionAccuracy>> = {};

type WireHandPrediction = {
  prediction?: string;
  type?: HandPrediction["predictionType"];
  confidence?: number;
  top3?: HandPrediction["top3"];
  ensemble?: HandPrediction["ensemble"];
  gesture_warning?: string;
  gesture_conf?: number;
  session_accuracy?: SessionAccuracy | null;
};

type WireMessage = {
  hands?: Partial<Record<Handedness, WireHandPrediction>>;
  hand_count?: number;
  active_hand?: Handedness | null;
  inference_ms?: number;
  frame_id?: number;
  total_frames?: number;
  ws_latency_ms?: number;
};

function clearReconnectTimer(): void {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

function connect(wsUrl: string): void {
  if (connecting) {
    return;
  }

  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
    return;
  }

  connecting = true;
  const thisConnectionId = connectionId + 1;
  connectionId = thisConnectionId;

  const ws = new WebSocket(wsUrl);
  socket = ws;

  ws.onopen = () => {
    if (connectionId !== thisConnectionId) {
      return;
    }
    connecting = false;
    reconnectDelayMs = 1000;
    post({ type: "connection", isConnected: true });
  };

  ws.onmessage = (event) => {
    if (connectionId !== thisConnectionId) {
      return;
    }

    try {
      const message = JSON.parse(event.data as string) as WireMessage;
      const wireHands = message.hands ?? {};
      const hands: Partial<Record<Handedness, HandPrediction>> = {};

      (Object.keys(wireHands) as Handedness[]).forEach((label) => {
        const wireHand = wireHands[label];
        if (!wireHand) {
          return;
        }

        const sessionAccuracy = wireHand.session_accuracy ?? lastSessionAccuracyByHand[label] ?? null;
        if (sessionAccuracy) {
          lastSessionAccuracyByHand[label] = sessionAccuracy;
        }

        hands[label] = {
          prediction: wireHand.prediction ?? "",
          predictionType: wireHand.type ?? "none",
          confidence: wireHand.confidence ?? 0,
          top3: wireHand.top3 ?? [],
          ensemble: wireHand.ensemble ?? null,
          gestureWarning: wireHand.gesture_warning ?? null,
          gestureConf: wireHand.gesture_conf ?? null,
          // session_accuracy only arrives non-null every 10th frame per hand
          // (see routers/translate.py) -- fall back to that hand's previous
          // value on the other 9 frames instead of flickering the signal
          // meter to blank ~90% of the time.
          sessionAccuracy,
        };
      });

      post({
        type: "prediction",
        hands,
        handCount: message.hand_count ?? 0,
        activeHand: message.active_hand ?? null,
        inferenceMs: message.inference_ms ?? 0,
        frameId: message.frame_id ?? 0,
        totalFrames: message.total_frames ?? message.frame_id ?? 0,
        wsLatencyMs: message.ws_latency_ms ?? 0,
      });
    } catch (error) {
      console.error("Failed to parse HANDFLOW websocket message", error);
    }
  };

  ws.onerror = (error) => {
    console.error("HANDFLOW websocket error", error);
  };

  ws.onclose = () => {
    if (connectionId !== thisConnectionId) {
      return;
    }

    connecting = false;
    if (socket === ws) {
      socket = null;
    }

    post({ type: "connection", isConnected: false });

    const delay = reconnectDelayMs;
    reconnectDelayMs = Math.min(reconnectDelayMs * 2, MAX_RECONNECT_DELAY_MS);
    clearReconnectTimer();
    reconnectTimer = setTimeout(() => connect(wsUrl), delay);
  };
}

function sendHands(hands: TrackedHand[], mode: RecognitionMode): void {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }

  socket.send(
    JSON.stringify({
      hands: hands.map((hand) => ({
        handedness: hand.handedness,
        landmarks: hand.landmarks.map(({ x, y, z }) => ({ x, y, z })),
      })),
      mode,
      timestamp: Date.now(),
    }),
  );
}

// ---------------------------------------------------------------------------
// MediaPipe HandLandmarker setup + per-frame processing.
// ---------------------------------------------------------------------------

let handLandmarkerPromise: Promise<HandLandmarker> | null = null;
let lastDetectTimestampMs = -1;

function getHandLandmarker(): Promise<HandLandmarker> {
  if (!handLandmarkerPromise) {
    handLandmarkerPromise = FilesetResolver.forVisionTasks(WASM_FILESET_PATH).then((vision) =>
      HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_ASSET_PATH, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: NUM_HANDS,
        minHandDetectionConfidence: MIN_HAND_DETECTION_CONFIDENCE,
        minTrackingConfidence: MIN_TRACKING_CONFIDENCE,
      }),
    );
  }
  return handLandmarkerPromise;
}

async function processFrame(frameId: number, bitmap: ImageBitmap, timestampMs: number): Promise<void> {
  try {
    const handLandmarker = await getHandLandmarker();

    // detectForVideo requires strictly increasing timestamps; rVFC-provided
    // timestamps are already monotonic, but guard against a repeat value
    // arriving (e.g. two frames stamped identically) rather than throwing.
    const effectiveTimestamp =
      timestampMs > lastDetectTimestampMs ? timestampMs : lastDetectTimestampMs + 1;
    lastDetectTimestampMs = effectiveTimestamp;

    const result = handLandmarker.detectForVideo(bitmap, effectiveTimestamp);

    // Tag each detected hand with MediaPipe's own handedness label rather
    // than trusting array index -- that index isn't stable across frames
    // when a hand drops out and re-enters. MediaPipe can occasionally report
    // the same label for both detected hands (partial occlusion, a hand
    // mid-exit) -- keep only the higher-confidence one rather than sending
    // an ambiguous duplicate pair.
    const trackedHands: TrackedHand[] = [];
    for (let index = 0; index < result.landmarks.length; index += 1) {
      const label = result.handedness[index]?.[0]?.categoryName;
      if (label !== "Left" && label !== "Right") {
        continue;
      }

      const score = result.handedness[index]?.[0]?.score ?? 0;
      const existingIndex = trackedHands.findIndex((hand) => hand.handedness === label);

      if (existingIndex !== -1) {
        if (trackedHands[existingIndex].score >= score) {
          continue;
        }
        trackedHands.splice(existingIndex, 1);
      }

      trackedHands.push({
        handedness: label,
        landmarks: result.landmarks[index].map(({ x, y, z }) => ({ x, y, z })),
        score,
      });
    }

    post({ type: "landmarks", frameId, hands: trackedHands });

    const now = performance.now();
    if (now - lastSentAt >= SEND_FRAME_INTERVAL_MS) {
      lastSentAt = now;
      sendHands(trackedHands, currentMode);
    }
  } finally {
    bitmap.close();
  }
}

self.onmessage = (event: MessageEvent<MainToWorkerMessage>) => {
  const message = event.data;

  if (message.type === "mode") {
    currentMode = message.mode;
    return;
  }

  if (message.type === "frame") {
    void processFrame(message.frameId, message.bitmap, message.timestampMs);
  }
};

// Connect immediately on worker startup rather than waiting for the first
// frame -- by the time the user has granted camera permission and the first
// frame actually arrives, the socket has a head start on being ready.
connect(WS_URL);
