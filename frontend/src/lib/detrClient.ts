/**
 * Network client for the optional DETR Enhanced Gesture Engine.
 *
 * - fetchDetrCapability(): polls GET /api/recognition/capabilities; any
 *   failure (backend down, older backend without the route) degrades to
 *   an unavailable capability rather than throwing -- the UI's disabled
 *   state IS the error handling.
 * - postDetrFrame(): sends ONE JPEG frame as a raw body (no multipart)
 *   and returns typed detections. Only ever called after the user has
 *   explicitly enabled the engine through the consent flow -- see
 *   detrEngine.ts's state machine.
 */
import { API_URL } from "@/src/lib/env";
import { fetchWithTimeout } from "@/src/lib/fetchWithTimeout";
import type { DetrCapability, DetrDetection } from "@/src/lib/detrEngine";

const CAPABILITIES_URL = `${API_URL}/api/recognition/capabilities`;
const FRAME_URL = `${API_URL}/api/recognition/detr/frame`;
const FRAME_TIMEOUT_MS = 8000;

export async function fetchDetrCapability(): Promise<DetrCapability> {
  try {
    const response = await fetchWithTimeout(CAPABILITIES_URL, {}, 6000);
    if (!response.ok) {
      return {
        engine: "detr",
        available: false,
        reason: `DETR unavailable: capabilities check failed (${response.status})`,
      };
    }
    const payload = (await response.json()) as {
      engines?: { detr?: DetrCapability };
    };
    const detr = payload.engines?.detr;
    if (!detr) {
      return {
        engine: "detr",
        available: false,
        reason: "DETR unavailable: backend does not report a DETR engine",
      };
    }
    return detr;
  } catch {
    return {
      engine: "detr",
      available: false,
      reason: "DETR unavailable: could not reach the backend",
    };
  }
}

export async function postDetrFrame(frame: Blob): Promise<DetrDetection[]> {
  const response = await fetchWithTimeout(
    FRAME_URL,
    {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: frame,
    },
    FRAME_TIMEOUT_MS,
  );
  if (!response.ok) {
    let detail = `DETR frame request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {
      // keep the fallback detail
    }
    throw new Error(detail);
  }
  const payload = (await response.json()) as { detections?: DetrDetection[] };
  return payload.detections ?? [];
}
