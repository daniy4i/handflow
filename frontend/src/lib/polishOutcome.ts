import type { QualityEstimate } from "./qualityEstimate";

export type PolishOutcome = {
  polishedText: string;
  providerUsed: string;
  modelUsed: string;
  qualityEstimate: QualityEstimate | null;
  error: string;
};

export function getFriendlyPolishError(message: string): string {
  const normalized = message.toLowerCase();

  if (
    normalized.includes("invalid_api_key") ||
    normalized.includes("invalid api key") ||
    normalized.includes("401")
  ) {
    return "Groq API key is invalid. Open AI Settings and add a valid key, or fix GROQ_API_KEY on the backend.";
  }

  if (
    normalized.includes("api key") &&
    (normalized.includes("missing") ||
      normalized.includes("not configured") ||
      normalized.includes("required") ||
      normalized.includes("enter"))
  ) {
    return "AI provider key is missing. Open AI Settings or configure the backend default key.";
  }

  if (normalized.includes("timeout") || normalized.includes("timed out")) {
    return "AI polish timed out. Try again, or switch providers in AI Settings.";
  }

  if (
    normalized.includes("failed to fetch") ||
    normalized.includes("network") ||
    normalized.includes("connection")
  ) {
    return "Could not reach the selected AI provider. Check your connection or choose another provider.";
  }

  if (normalized.includes("ollama")) {
    return "Ollama is not reachable. Make sure Ollama is running locally on port 11434.";
  }

  return "Polish failed. Check AI Settings, then try again.";
}

/**
 * The result of a failed polish attempt. Deliberately never carries a
 * polishedText/providerUsed/modelUsed — those fields imply a successful
 * polish happened. Populating them from the raw text under the attempted
 * provider's name (a bug fixed in useAIPolish.ts) rendered a "✨ Polished"
 * success card over completely unmodified text — a fake success state.
 * Callers should fall back to displaying the raw sentence when
 * polishedText is empty, alongside the separate `error` message.
 */
export function resolvePolishFailure(message: string): PolishOutcome {
  return {
    polishedText: "",
    providerUsed: "",
    modelUsed: "",
    qualityEstimate: null,
    error: getFriendlyPolishError(message),
  };
}

export function resolvePolishSuccess(
  polishedText: string,
  providerUsed: string,
  modelUsed: string,
  qualityEstimate: QualityEstimate,
): PolishOutcome {
  return { polishedText, providerUsed, modelUsed, qualityEstimate, error: "" };
}

/**
 * The backend (routers/polish.py) responds HTTP 200 with BOTH an `error`
 * field and a `polished` field when the real AI provider call fails — the
 * `polished` value in that case is a crude local-heuristic fallback
 * reconstruction, not AI output. `error` is only ever present on that
 * fallback path and never on a genuine success, so its presence alone
 * (regardless of whether `polished` also happens to be populated) means
 * this was not a real success. Treating "polished is non-empty" as proof
 * of success — the bug this function fixes — rendered a "✨ Polished with
 * llama-3.3-70b" card over text the model never touched, most reliably
 * reproduced by leaving GROQ_API_KEY unset on the backend.
 */
export function isFailedBackendPolishResponse(
  responseOk: boolean,
  data: { error?: string; polished?: string },
): boolean {
  return !responseOk || Boolean(data.error);
}
