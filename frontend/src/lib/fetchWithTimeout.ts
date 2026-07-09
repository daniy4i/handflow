export const DEFAULT_FETCH_TIMEOUT_MS = 15000;

/**
 * fetch() with an AbortController-based timeout. Without this, a hung
 * network request — most likely a local Ollama call that never gets a
 * response — leaves the UI stuck in a loading state indefinitely.
 */
export async function fetchWithTimeout(
  input: string,
  init: RequestInit = {},
  timeoutMs: number = DEFAULT_FETCH_TIMEOUT_MS,
): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("Request timed out");
    }
    throw error;
  } finally {
    window.clearTimeout(timer);
  }
}
