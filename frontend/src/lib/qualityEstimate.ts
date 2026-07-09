export type QualityEstimate = {
  score: number;
  label: "high" | "medium" | "low";
  basis: "heuristic";
};

/**
 * Heuristic quality estimate for an AI polish result.
 *
 * This is NOT a model-reported confidence score — none of Groq, Gemini,
 * Anthropic, or Ollama expose one for text generation. It mirrors the same
 * heuristic used server-side (backend/routers/polish.py:estimate_quality)
 * for the one path that bypasses the backend entirely: Ollama called
 * directly from the browser at localhost:11434.
 */
export function estimateQuality(
  rawText: string,
  polishedText: string,
  hadError: boolean,
): QualityEstimate {
  if (hadError) {
    return { score: 0.3, label: "low", basis: "heuristic" };
  }

  const rawNormalized = rawText.trim().toLowerCase();
  const polishedNormalized = polishedText.trim().toLowerCase();

  if (!polishedNormalized) {
    return { score: 0.2, label: "low", basis: "heuristic" };
  }

  if (polishedNormalized === rawNormalized) {
    return { score: 0.5, label: "medium", basis: "heuristic" };
  }

  if (polishedNormalized.length < rawNormalized.length * 0.4) {
    return { score: 0.45, label: "medium", basis: "heuristic" };
  }

  return { score: 0.9, label: "high", basis: "heuristic" };
}
