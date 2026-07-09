"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { drawConnectors, drawLandmarks } from "@mediapipe/drawing_utils";
import { CameraOff, RotateCcw, ShieldCheck, Video } from "lucide-react";

import type {
  Handedness,
  TrackedHand,
  WorkerToMainMessage,
} from "@/src/workers/handFlowPipeline.types";
import { selectVideoCaptureMethod } from "@/src/lib/videoCaptureMethod";
import {
  MODEL_CONFIDENCE_LABEL,
  computeBboxRects,
  type DetrDetection,
} from "@/src/lib/detrEngine";

export type { Handedness, TrackedHand };

type HandTrackerProps = {
  /** Owned by useHandFlowPipeline (see TranslateExperience.tsx) -- this
   * component only submits frames to it and listens for "landmarks"
   * messages to draw. It never touches the WebSocket or MediaPipe directly
   * anymore; both live in the worker. */
  worker: Worker | null;
  isActive: boolean;
  onFps?: (fps: number) => void;
  /** Optional DETR Enhanced Gesture Engine overlay: normalized detections
   * drawn as labeled boxes over the feed. Empty/undefined draws nothing. */
  detrBoxes?: DetrDetection[];
  /** When provided, HandTracker publishes a frame-capture function that
   * snapshots the RAW video element (never the annotated canvas), so
   * landmark/FPS overlays can't pollute frames sent to the DETR engine. */
  captureFrameRef?: React.MutableRefObject<(() => Promise<Blob | null>) | null>;
};

type CameraError = {
  type: "permission-denied" | "no-camera" | "unknown";
  message: string;
};

const VIDEO_WIDTH = 1280;
const VIDEO_HEIGHT = 720;
const HAVE_CURRENT_DATA = 2;
const RAF_FALLBACK_MAX_FPS = 30;
const RAF_FALLBACK_MIN_FRAME_MS = 1000 / RAF_FALLBACK_MAX_FPS;

const HAND_COLOR: Record<Handedness, string> = {
  Left: "#38BDF8",
  Right: "#FB923C",
};

declare global {
  interface Window {
    /**
     * Dev/test escape hatch:
     *   window.__HANDFLOW_FORCE_RAF_CAPTURE__ = true
     *
     * Forces HandTracker onto the requestAnimationFrame fallback even in
     * browsers that support requestVideoFrameCallback, so fallback behavior can
     * be smoke-tested without patching native browser prototypes.
     */
    __HANDFLOW_FORCE_RAF_CAPTURE__?: boolean;
  }
}

// Standard 21-point MediaPipe hand topology (wrist/thumb/index/middle/ring/
// pinky chains, plus the cross-links between finger bases) -- verified
// against HandLandmarker.HAND_CONNECTIONS's actual runtime value rather than
// recreated from memory.
const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

function classifyCameraError(error: unknown): CameraError {
  const name = error instanceof DOMException ? error.name : "";

  if (name === "NotAllowedError" || name === "SecurityError") {
    return {
      type: "permission-denied",
      message:
        "Camera access was denied. Allow camera access for this site in your browser's settings, then try again.",
    };
  }

  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return { type: "no-camera", message: "No camera was found. Connect a webcam and try again." };
  }

  return {
    type: "unknown",
    message: error instanceof Error ? error.message : "Could not access the camera.",
  };
}

export default function HandTracker({
  worker,
  isActive,
  onFps,
  detrBoxes,
  captureFrameRef,
}: HandTrackerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const onFpsRef = useRef(onFps);
  const frameTimesRef = useRef<number[]>([]);
  const isActiveRef = useRef(isActive);
  const frameIdRef = useRef(0);
  const detrBoxesRef = useRef<DetrDetection[]>([]);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hasHands, setHasHands] = useState(false);
  const [cameraError, setCameraError] = useState<CameraError | null>(null);
  const [retryToken, setRetryToken] = useState(0);
  // The browser's native permission prompt gives no context on its own —
  // this gate makes HANDFLOW explain what it needs and why *before* that
  // prompt appears, instead of silently requesting camera access on mount.
  const [hasStartedCamera, setHasStartedCamera] = useState(false);

  useEffect(() => {
    onFpsRef.current = onFps;
  }, [onFps]);

  useEffect(() => {
    isActiveRef.current = isActive;
  }, [isActive]);

  useEffect(() => {
    detrBoxesRef.current = detrBoxes ?? [];
  }, [detrBoxes]);

  // Publishes the clean-frame snapshot function for the optional DETR
  // engine. Draws from the raw <video>, never the annotated canvas, and
  // downscales to <=640px wide (the model input is 224px; nothing is lost).
  useEffect(() => {
    if (!captureFrameRef) {
      return;
    }
    captureFrameRef.current = async () => {
      const video = videoRef.current;
      if (!video || !isActiveRef.current || video.readyState < HAVE_CURRENT_DATA) {
        return null;
      }
      const sourceWidth = video.videoWidth || VIDEO_WIDTH;
      const sourceHeight = video.videoHeight || VIDEO_HEIGHT;
      const scale = Math.min(1, 640 / sourceWidth);
      const width = Math.max(1, Math.round(sourceWidth * scale));
      const height = Math.max(1, Math.round(sourceHeight * scale));
      const canvas = captureCanvasRef.current ?? document.createElement("canvas");
      captureCanvasRef.current = canvas;
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d");
      if (!context) {
        return null;
      }
      context.drawImage(video, 0, 0, width, height);
      return new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.75));
    };
    return () => {
      captureFrameRef.current = null;
    };
  }, [captureFrameRef]);

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");

    if (!canvas || !context) {
      return;
    }

    context.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const calculateFps = useCallback(() => {
    const now = performance.now();
    const frameTimes = frameTimesRef.current;

    frameTimes.push(now);

    while (frameTimes.length > 0 && now - frameTimes[0] > 1000) {
      frameTimes.shift();
    }

    return frameTimes.length;
  }, []);

  const drawFps = useCallback((context: CanvasRenderingContext2D, fps: number) => {
    context.save();
    context.font = "16px ui-monospace, SFMono-Regular, Menlo, monospace";
    context.fillStyle = "#22C55E";
    context.textAlign = "right";
    context.textBaseline = "top";
    context.fillText(`${fps} FPS`, VIDEO_WIDTH - 18, 16);
    context.restore();
  }, []);

  // DETR Enhanced Gesture Engine overlay: labeled boxes for the most
  // recent detections, redrawn every frame from a ref so the capture loop
  // effect never has to re-subscribe when detections change.
  const drawDetrBoxes = useCallback((context: CanvasRenderingContext2D) => {
    const canvas = canvasRef.current;
    const boxes = detrBoxesRef.current;
    if (!canvas || boxes.length === 0) {
      return;
    }
    const rects = computeBboxRects(boxes, canvas.width, canvas.height);
    context.save();
    context.strokeStyle = "#22C55E";
    context.fillStyle = "#22C55E";
    context.lineWidth = 2;
    context.font = "bold 13px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (const rect of rects) {
      context.strokeRect(rect.x, rect.y, rect.width, rect.height);
      context.fillText(
        `${rect.label} · ${(rect.confidence * 100).toFixed(0)}% ${MODEL_CONFIDENCE_LABEL}`,
        rect.x + 4,
        Math.max(14, rect.y - 6),
      );
    }
    context.restore();
  }, []);

  // Background layer: the current video frame, redrawn every active rVFC
  // tick regardless of when the worker's landmark result for that exact
  // frame comes back.
  const drawBackground = useCallback(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    const context = canvas?.getContext("2d");

    if (!canvas || !video || !context) {
      return;
    }

    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
  }, []);

  // Overlay layer: drawn on top of whatever's currently on the canvas,
  // fed by the worker's "landmarks" messages. These arrive fast (pure local
  // MediaPipe output, no network wait) but a frame or so after the matching
  // background was drawn -- an imperceptible lag in practice, and simpler
  // than pairing exact frame IDs between the two layers.
  const drawOverlay = useCallback((hands: TrackedHand[]) => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");

    if (!canvas || !context) {
      return;
    }

    for (const hand of hands) {
      const color = HAND_COLOR[hand.handedness];
      drawConnectors(context, hand.landmarks, HAND_CONNECTIONS, {
        color: "#FFFFFF",
        lineWidth: 2,
      });
      drawLandmarks(context, hand.landmarks, {
        color,
        fillColor: color,
        lineWidth: 1,
        radius: 4,
      });

      // Small L/R tag near the wrist so two simultaneous hands are
      // visually distinguishable at a glance, not just by dot color.
      const wrist = hand.landmarks[0];
      context.save();
      context.font = "bold 14px ui-monospace, SFMono-Regular, Menlo, monospace";
      context.fillStyle = color;
      context.textAlign = "center";
      context.fillText(
        hand.handedness === "Left" ? "L" : "R",
        wrist.x * canvas.width,
        wrist.y * canvas.height + 28,
      );
      context.restore();
    }
  }, []);

  // Listens for the worker's fast "landmarks" stream (drawing only -- the
  // slower "prediction" stream, used for word-building, is consumed
  // separately by useHandFlowPipeline so this high-frequency data never
  // triggers a React re-render here).
  useEffect(() => {
    if (!worker) {
      return;
    }

    const handleMessage = (event: MessageEvent<WorkerToMainMessage>) => {
      if (event.data.type !== "landmarks") {
        return;
      }

      const { hands } = event.data;
      drawOverlay(hands);
      setHasHands(hands.length > 0);
    };

    worker.addEventListener("message", handleMessage);
    return () => worker.removeEventListener("message", handleMessage);
  }, [worker, drawOverlay]);

  useEffect(() => {
    if (!isActive) {
      clearCanvas();
      setHasHands(false);
    }
  }, [clearCanvas, isActive]);

  // Capture loop: prefer requestVideoFrameCallback so a frame is captured
  // once per actual newly-decoded video frame. Fall back to
  // requestAnimationFrame for browsers/WebViews that don't expose rVFC yet.
  // Both paths call submitFrame(), which keeps the worker protocol identical:
  // { type: "frame", frameId, bitmap, timestampMs }.
  useEffect(() => {
    const video = videoRef.current;

    if (!video) {
      return;
    }

    const captureMethod = selectVideoCaptureMethod(
      video,
      window.__HANDFLOW_FORCE_RAF_CAPTURE__ === true,
    );
    let cancelled = false;
    let videoFrameCallbackHandle: number | null = null;
    let animationFrameHandle: number | null = null;
    let lastRafMediaTime = -1;
    let lastRafCaptureAt = 0;

    const submitFrame = (timestampMs: number) => {
      if (!isActiveRef.current) {
        return;
      }

      if (video.readyState < HAVE_CURRENT_DATA) {
        return;
      }

      drawBackground();
      const fps = calculateFps();
      onFpsRef.current?.(fps);
      const context = canvasRef.current?.getContext("2d");
      if (context) {
        drawFps(context, fps);
        drawDetrBoxes(context);
      }

      if (!worker) {
        return;
      }

      void createImageBitmap(video)
        .then((bitmap) => {
          if (cancelled) {
            bitmap.close();
            return;
          }
          frameIdRef.current += 1;
          worker.postMessage(
            {
              type: "frame",
              frameId: frameIdRef.current,
              bitmap,
              timestampMs,
            },
            [bitmap],
          );
        })
        .catch(() => {
          // createImageBitmap can transiently fail (video not ready yet, tab
          // backgrounded) -- skip this frame, the next capture tick will retry
          // rather than tearing down the whole loop.
        });
    };

    if (captureMethod === "requestVideoFrameCallback") {
      const tick: VideoFrameRequestCallback = (_now, metadata) => {
        if (cancelled) {
          return;
        }

        submitFrame(metadata.mediaTime * 1000);

        if (!cancelled) {
          videoFrameCallbackHandle = video.requestVideoFrameCallback(tick);
        }
      };

      videoFrameCallbackHandle = video.requestVideoFrameCallback(tick);
    } else {
      const tick = () => {
        if (cancelled) {
          return;
        }

        // rAF can run at 60/120Hz while the webcam is usually 30fps. Use
        // HTMLVideoElement.currentTime to avoid repeatedly processing the same
        // decoded camera frame where the browser exposes useful media time.
        const now = performance.now();
        const mediaTime = Number.isFinite(video.currentTime) ? video.currentTime : 0;
        const hasNewMediaFrame = mediaTime !== lastRafMediaTime;
        const fallbackIntervalElapsed = now - lastRafCaptureAt >= RAF_FALLBACK_MIN_FRAME_MS;

        if (hasNewMediaFrame || fallbackIntervalElapsed) {
          lastRafMediaTime = mediaTime;
          lastRafCaptureAt = now;
          submitFrame(mediaTime > 0 ? mediaTime * 1000 : now);
        }

        if (!cancelled) {
          animationFrameHandle = window.requestAnimationFrame(tick);
        }
      };

      animationFrameHandle = window.requestAnimationFrame(tick);
    }

    return () => {
      cancelled = true;
      if (
        videoFrameCallbackHandle !== null &&
        typeof video.cancelVideoFrameCallback === "function"
      ) {
        video.cancelVideoFrameCallback(videoFrameCallbackHandle);
      }
      if (animationFrameHandle !== null) {
        window.cancelAnimationFrame(animationFrameHandle);
      }
    };
  }, [worker, calculateFps, drawBackground, drawFps, drawDetrBoxes]);

  // Camera lifecycle: acquire/release the MediaStream itself. Separate from
  // the capture-loop effect above, which only ever reads from the <video>
  // element rather than owning the stream.
  useEffect(() => {
    const video = videoRef.current;

    if (!video || !hasStartedCamera) {
      return;
    }

    let cancelled = false;
    setCameraError(null);

    void navigator.mediaDevices
      .getUserMedia({ video: { width: VIDEO_WIDTH, height: VIDEO_HEIGHT } })
      .then((stream) => {
        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return undefined;
        }

        streamRef.current = stream;
        video.srcObject = stream;
        return video.play();
      })
      .catch((error) => {
        console.error("Failed to initialize webcam", error);
        if (!cancelled) {
          setCameraError(classifyCameraError(error));
        }
      });

    return () => {
      cancelled = true;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    };
    // retryToken is intentionally in the deps array to force this whole
    // getUserMedia flow to re-run on retry, even though its value is never
    // read inside the effect body.
  }, [hasStartedCamera, retryToken]);

  const startCamera = useCallback(() => {
    setHasStartedCamera(true);
  }, []);

  const retryCamera = useCallback(() => {
    setCameraError(null);
    setRetryToken((token) => token + 1);
  }, []);

  return (
    <div className="relative aspect-video w-full overflow-hidden rounded bg-black shadow-2xl shadow-black/40">
      <video
        ref={videoRef}
        className="hidden"
        playsInline
        muted
      />
      <canvas
        ref={canvasRef}
        width={VIDEO_WIDTH}
        height={VIDEO_HEIGHT}
        aria-label="Live ASL hand tracking camera"
        className="block h-full w-full"
      />
      {!hasStartedCamera ? (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 bg-[#0a0a0a] px-6 text-center">
          <div className="grid h-12 w-12 place-items-center rounded-full bg-white/10">
            <Video className="h-6 w-6 text-white/70" aria-hidden="true" />
          </div>
          <div className="max-w-sm space-y-2">
            <p className="text-base font-semibold text-white">Turn on your camera</p>
            <p className="text-sm leading-6 text-white/65">
              HANDFLOW needs webcam access to track your hand. Your video stays on this device and
              is never uploaded — only hand position coordinates (not images or video) are sent to
              HANDFLOW for recognition.
            </p>
          </div>
          <button
            type="button"
            onClick={startCamera}
            className="inline-flex items-center gap-2 rounded-full bg-white px-5 py-2.5 text-sm font-semibold text-black transition hover:bg-white/88"
          >
            <Video className="h-4 w-4" aria-hidden="true" />
            Start camera
          </button>
          <p className="flex items-center gap-1.5 text-xs text-white/55">
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Your browser will ask to confirm camera access next
          </p>
        </div>
      ) : cameraError ? (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/85 px-6 text-center">
          <CameraOff className="h-8 w-8 text-white/60" aria-hidden="true" />
          <p className="max-w-xs text-sm leading-6 text-white/85">{cameraError.message}</p>
          <button
            type="button"
            onClick={retryCamera}
            className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-[#141414] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#1c1c1c]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Try again
          </button>
        </div>
      ) : (
        !hasHands && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/20 text-center font-mono text-lg text-white/70">
            No hands detected
          </div>
        )
      )}
    </div>
  );
}
