// Single source of truth for the backend URLs the frontend talks to —
// previously redefined independently (with the same silent localhost
// fallback) in 9+ separate files.
const DEFAULT_API_URL = "http://localhost:8000";
const DEFAULT_WS_URL = "ws://localhost:8000/ws/translate";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? DEFAULT_API_URL;
export const WS_URL = process.env.NEXT_PUBLIC_WS_URL ?? DEFAULT_WS_URL;

let hasWarned = false;

/**
 * Warns (once, to the browser console) if the page is running on a real
 * deployed domain but is still falling back to a localhost backend URL —
 * a browser on someone else's machine can never reach "localhost", so
 * this is always a misconfiguration (a forgotten Vercel environment
 * variable), not a valid deployment. Safe to call from multiple places;
 * only ever logs once per page load. No-ops during local development
 * (localhost/127.0.0.1), where falling back to a local backend is correct.
 */
export function warnIfMisconfigured(): void {
  if (hasWarned || typeof window === "undefined") {
    return;
  }

  const hostname = window.location.hostname;
  const isDeployed = hostname !== "localhost" && hostname !== "127.0.0.1";

  if (!isDeployed) {
    return;
  }

  hasWarned = true;

  const missing: string[] = [];
  if (!process.env.NEXT_PUBLIC_API_URL) {
    missing.push("NEXT_PUBLIC_API_URL");
  }
  if (!process.env.NEXT_PUBLIC_WS_URL) {
    missing.push("NEXT_PUBLIC_WS_URL");
  }

  if (missing.length > 0) {
    console.warn(
      `[HANDFLOW] ${missing.join(" and ")} ${missing.length > 1 ? "are" : "is"} not set. ` +
        "This page is running on a real domain but falling back to a localhost backend URL, " +
        "which your browser cannot reach. Set it in your Vercel project's environment variables.",
    );
  }
}
