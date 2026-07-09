import { describe, expect, it } from "vitest";

import {
  getFriendlyPolishError,
  isFailedBackendPolishResponse,
  resolvePolishFailure,
  resolvePolishSuccess,
} from "./polishOutcome";

describe("resolvePolishFailure", () => {
  it("never carries a polishedText, so callers fall back to the raw sentence instead of a fake success card", () => {
    const outcome = resolvePolishFailure("Groq request timed out");

    expect(outcome.polishedText).toBe("");
  });

  it("never carries a providerUsed or modelUsed, so no provider is falsely credited with a result it didn't produce", () => {
    const outcome = resolvePolishFailure("Ollama polish request failed");

    expect(outcome.providerUsed).toBe("");
    expect(outcome.modelUsed).toBe("");
  });

  it("carries no quality estimate — there is nothing to estimate the quality of", () => {
    const outcome = resolvePolishFailure("network error");

    expect(outcome.qualityEstimate).toBeNull();
  });

  it("maps raw provider errors to user-facing messages", () => {
    const outcome = resolvePolishFailure("Enter your Groq API key first");

    expect(outcome.error).toBe(
      "AI provider key is missing. Open AI Settings or configure the backend default key.",
    );
  });

  it("does not leak raw invalid API key payloads into the UI", () => {
    const outcome = resolvePolishFailure(
      'Error code: 401 - {"error":{"message":"Invalid API Key","type":"invalid_request_error","code":"invalid_api_key"}}',
    );

    expect(outcome.error).toBe(
      "Groq API key is invalid. Open AI Settings and add a valid key, or fix GROQ_API_KEY on the backend.",
    );
    expect(outcome.error).not.toContain("invalid_request_error");
  });
});

describe("getFriendlyPolishError", () => {
  it("keeps timeout failures short and actionable", () => {
    expect(getFriendlyPolishError("Groq request timed out after 15s")).toBe(
      "AI polish timed out. Try again, or switch providers in AI Settings.",
    );
  });
});

describe("resolvePolishSuccess", () => {
  it("carries the polished text, provider, model, and quality estimate through unchanged", () => {
    const quality = { score: 0.9, label: "high" as const, basis: "heuristic" as const };
    const outcome = resolvePolishSuccess("I am happy today.", "Groq", "llama-3.3-70b", quality);

    expect(outcome.polishedText).toBe("I am happy today.");
    expect(outcome.providerUsed).toBe("Groq");
    expect(outcome.modelUsed).toBe("llama-3.3-70b");
    expect(outcome.qualityEstimate).toEqual(quality);
    expect(outcome.error).toBe("");
  });
});

describe("isFailedBackendPolishResponse", () => {
  it("is a failure when the HTTP response itself was not ok, even with no error field", () => {
    expect(isFailedBackendPolishResponse(false, {})).toBe(true);
  });

  it("is a failure when an error field is present, even though a fallback `polished` value also exists", () => {
    // This is the exact shape routers/polish.py returns (HTTP 200) when
    // GROQ_API_KEY is unset: a real error, alongside a crude local-heuristic
    // fallback reconstruction in `polished` that must never be mistaken for
    // genuine AI output.
    expect(
      isFailedBackendPolishResponse(true, {
        error: "GROQ_API_KEY is not configured",
        polished: "I don't understand.",
      }),
    ).toBe(true);
  });

  it("is not a failure when the response is ok and carries no error field", () => {
    expect(isFailedBackendPolishResponse(true, {})).toBe(false);
  });
});
