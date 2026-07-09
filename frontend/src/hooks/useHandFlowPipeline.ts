"use client";

import { useEffect, useRef, useState } from "react";

import type {
  Handedness,
  HandPrediction,
  RecognitionMode,
  WorkerToMainMessage,
} from "@/src/workers/handFlowPipeline.types";

export type { RecognitionMode, HandPrediction };

type PipelineState = {
  hands: Partial<Record<Handedness, HandPrediction>>;
  handCount: number;
  /** Which hand (if any) is currently driving the single confirmed
   * letter/word stream — see routers/translate.py's _pick_active_hand.
   * Fingerspelling and the gesture set are both single-hand ASL
   * conventions, so exactly one hand feeds useWordBuilder at a time even
   * when two are tracked. */
  activeHand: Handedness | null;
  inferenceMs: number;
  frameId: number;
  totalFrames: number;
  wsLatencyMs: number;
  isConnected: boolean;
};

const INITIAL_STATE: PipelineState = {
  hands: {},
  handCount: 0,
  activeHand: null,
  inferenceMs: 0,
  frameId: 0,
  totalFrames: 0,
  wsLatencyMs: 0,
  isConnected: false,
};

/**
 * Owns the handFlowPipeline Web Worker (MediaPipe hand-landmark extraction +
 * the WebSocket connection to the backend — see
 * src/workers/handFlowPipeline.worker.ts) and exposes its distilled
 * "prediction" stream as React state for the word/sentence-building
 * pipeline. The worker instance itself is returned too, so HandTracker can
 * attach its own listener for the separate, higher-frequency "landmarks"
 * stream (drawing) without routing that through this hook's state.
 *
 * No inference or network work happens on the main thread: this hook only
 * creates the worker, forwards the current mode to it, and relays already-
 * computed results into state.
 */
export function useHandFlowPipeline(mode: RecognitionMode = "spelling") {
  const [state, setState] = useState<PipelineState>(INITIAL_STATE);
  const [worker, setWorker] = useState<Worker | null>(null);
  const workerRef = useRef<Worker | null>(null);

  useEffect(() => {
    let instance: Worker;

    try {
      instance = new Worker(
        new URL("../workers/handFlowPipeline.worker.ts", import.meta.url),
        { type: "module" },
      );
    } catch (error) {
      console.error("HANDFLOW pipeline worker failed to start", error);
      setState(INITIAL_STATE);
      setWorker(null);
      workerRef.current = null;
      return undefined;
    }

    instance.onmessage = (event: MessageEvent<WorkerToMainMessage>) => {
      const message = event.data;

      if (message.type === "prediction") {
        setState({
          hands: message.hands,
          handCount: message.handCount,
          activeHand: message.activeHand,
          inferenceMs: message.inferenceMs,
          frameId: message.frameId,
          totalFrames: message.totalFrames,
          wsLatencyMs: message.wsLatencyMs,
          isConnected: true,
        });
        return;
      }

      if (message.type === "connection") {
        setState((current) => ({ ...current, isConnected: message.isConnected }));
      }
    };

    instance.onerror = (event) => {
      console.error("HANDFLOW pipeline worker error", event.message);
    };

    workerRef.current = instance;
    setWorker(instance);

    return () => {
      instance.terminate();
      workerRef.current = null;
      setWorker(null);
    };
  }, []);

  useEffect(() => {
    workerRef.current?.postMessage({ type: "mode", mode });
  }, [mode]);

  return {
    ...state,
    worker,
  };
}
