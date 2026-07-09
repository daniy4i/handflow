"use client";

import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";

import { estimateQuality, type QualityEstimate } from "@/src/lib/qualityEstimate";
import { fetchWithTimeout } from "@/src/lib/fetchWithTimeout";
import {
  getLoadingProviderName,
  resolvePolishRoute,
  type AIProviderConfig as ProviderConfig,
} from "@/src/lib/aiProviderRouting";
import {
  isFailedBackendPolishResponse,
  resolvePolishFailure,
  resolvePolishSuccess,
} from "@/src/lib/polishOutcome";

export type { ProviderConfig };

type UseAIPolishInput = {
  rawText: string;
  providerConfig: ProviderConfig;
};

type PolishResponse = {
  polished?: string;
  provider?: string;
  model?: string;
  error?: string;
  detail?: string;
  quality_estimate?: QualityEstimate;
};

// fetchWithTimeout's default (15s) matches PROVIDER_TIMEOUT_SECONDS in
// backend/routers/polish.py, so both the backend-routed providers and the
// direct-from-browser Ollama call give up around the same time instead of
// hanging the UI indefinitely.
async function executeBackendPolish(route: ReturnType<typeof resolvePolishRoute>) {
  if (route.target !== "backend") {
    throw new Error("Internal routing error: expected backend polish route");
  }

  const response = await fetchWithTimeout(route.url, {
    method: "POST",
    headers: route.headers,
    body: JSON.stringify(route.body),
  });
  const data = (await response.json()) as PolishResponse;

  if (isFailedBackendPolishResponse(response.ok, data)) {
    throw new Error(data.error ?? data.detail ?? "Polish request failed");
  }

  return data;
}

export function useAIPolish({ rawText, providerConfig }: UseAIPolishInput) {
  const [polishedText, setPolishedText] = useState("");
  const [isPolishing, setIsPolishing] = useState(false);
  const [error, setError] = useState("");
  const [providerUsed, setProviderUsed] = useState("");
  const [modelUsed, setModelUsed] = useState("");
  const [qualityEstimate, setQualityEstimate] = useState<QualityEstimate | null>(null);

  useEffect(() => {
    setPolishedText("");
    setError("");
    setProviderUsed("");
    setModelUsed("");
    setQualityEstimate(null);
  }, [rawText]);

  const polish = useCallback(async (overrideText?: string) => {
    const text = (overrideText ?? rawText).trim();

    if (!text) {
      setError("No text to polish");
      toast("No text to polish");
      return;
    }

    setIsPolishing(true);
    setError("");
    toast(`Polishing with ${getLoadingProviderName(providerConfig)}...`);

    try {
      const route = resolvePolishRoute(providerConfig, text);
      let result: PolishResponse;

      if (route.target === "backend") {
        result = await executeBackendPolish(route);
      } else {
        // Ollama is called directly from the browser at localhost:11434 —
        // never proxied through the backend — so a deployed backend never
        // needs to reach the user's machine, and no key/network hop is
        // introduced for a provider that doesn't even use a key.
        const response = await fetchWithTimeout(route.url, {
          method: "POST",
          headers: route.headers,
          body: JSON.stringify(route.body),
        });
        const data = (await response.json()) as { response?: string; error?: string };

        if (!response.ok || data.error) {
          throw new Error(data.error ?? "Ollama polish request failed");
        }

        const polished = (data.response ?? "").trim();
        result = {
          polished,
          provider: "ollama",
          model: route.modelLabel,
          // The backend computes this for the other three providers; since
          // this path never touches the backend, compute the same heuristic
          // client-side so the UI always has a quality estimate to show.
          quality_estimate: estimateQuality(text, polished, false),
        };
      }

      const nextPolishedText = (result.polished || text).trim();
      const outcome = resolvePolishSuccess(
        nextPolishedText,
        route.providerLabel,
        result.model ?? route.modelLabel,
        result.quality_estimate ?? estimateQuality(text, nextPolishedText, false),
      );

      setPolishedText(outcome.polishedText);
      setProviderUsed(outcome.providerUsed);
      setModelUsed(outcome.modelUsed);
      setQualityEstimate(outcome.qualityEstimate);
      toast(`✨ Polished with ${outcome.modelUsed}`);
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "Polish request failed";
      const outcome = resolvePolishFailure(message);

      setError(outcome.error);
      setPolishedText(outcome.polishedText);
      setProviderUsed(outcome.providerUsed);
      setModelUsed(outcome.modelUsed);
      setQualityEstimate(outcome.qualityEstimate);
      toast("Polish failed — showing your original text instead");
    } finally {
      setIsPolishing(false);
    }
  }, [providerConfig, rawText]);

  const resetPolish = useCallback(() => {
    setPolishedText("");
    setError("");
    setProviderUsed("");
    setModelUsed("");
    setQualityEstimate(null);
  }, []);

  return {
    polish,
    resetPolish,
    polishedText,
    isPolishing,
    error,
    providerUsed,
    modelUsed,
    qualityEstimate,
  };
}
