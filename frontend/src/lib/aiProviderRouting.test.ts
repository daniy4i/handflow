import { describe, expect, it } from "vitest";

import {
  ANTHROPIC_MODEL,
  GEMINI_MODEL,
  GROQ_MODEL,
  OLLAMA_URL,
  buildOllamaPrompt,
  getProviderDisplay,
  resolvePolishRoute,
} from "./aiProviderRouting";

const API_URL = "https://api.example.test";

describe("resolvePolishRoute", () => {
  it("routes Groq default through the backend with no user key header", () => {
    const route = resolvePolishRoute(
      { provider: "groq-default" },
      "YESTERDAY I GO STORE BUY FOOD",
      API_URL,
    );

    expect(route.target).toBe("backend");
    expect(route.url).toBe(`${API_URL}/api/polish/groq`);
    expect(route.headers).toEqual({ "Content-Type": "application/json" });
    expect(route.body).toEqual({ raw_text: "YESTERDAY I GO STORE BUY FOOD" });
    expect(route.modelLabel).toBe(GROQ_MODEL);
  });

  it("routes a user Groq key through the backend only for that request", () => {
    const route = resolvePolishRoute(
      { provider: "groq-own", key: "gsk_user_key" },
      "I NOT UNDERSTAND",
      API_URL,
    );

    expect(route.target).toBe("backend");
    expect(route.url).toBe(`${API_URL}/api/polish/groq`);
    expect(route.headers["X-Groq-Key"]).toBe("gsk_user_key");
  });

  it("requires configured user-owned cloud keys", () => {
    expect(() => resolvePolishRoute({ provider: "gemini" }, "STORE WHERE?", API_URL)).toThrow(
      "Enter your Gemini API key first",
    );
    expect(() =>
      resolvePolishRoute({ provider: "anthropic" }, "STORE WHERE?", API_URL),
    ).toThrow("Enter your Anthropic API key first");
  });

  it("routes Gemini and Anthropic to their explicit backend endpoints and models", () => {
    const gemini = resolvePolishRoute(
      { provider: "gemini", key: "gemini-key" },
      "STORE WHERE?",
      API_URL,
    );
    const anthropic = resolvePolishRoute(
      { provider: "anthropic", key: "anthropic-key" },
      "SHE NOT COME TODAY",
      API_URL,
    );

    expect(gemini.target).toBe("backend");
    expect(gemini.url).toBe(`${API_URL}/api/polish/gemini`);
    expect(gemini.headers["X-Gemini-Key"]).toBe("gemini-key");
    expect(gemini.modelLabel).toBe(GEMINI_MODEL);
    expect(anthropic.target).toBe("backend");
    expect(anthropic.url).toBe(`${API_URL}/api/polish/anthropic`);
    expect(anthropic.headers["X-Anthropic-Key"]).toBe("anthropic-key");
    expect(anthropic.modelLabel).toBe(ANTHROPIC_MODEL);
  });

  it("routes Ollama directly to the user's localhost, bypassing the backend", () => {
    const route = resolvePolishRoute(
      { provider: "ollama", ollamaModel: "llama3.2:3b" },
      "ME NAME DANIYAL",
      API_URL,
    );

    expect(route.target).toBe("ollama");
    if (route.target !== "ollama") {
      throw new Error("expected Ollama route");
    }
    expect(route.url).toBe(`${OLLAMA_URL}/api/generate`);
    expect(route.body.model).toBe("llama3.2:3b");
    expect(route.body.prompt).toBe(buildOllamaPrompt("ME NAME DANIYAL"));
    expect(route.body.prompt).toContain("Preserve meaning. Do not add facts.");
  });
});

describe("getProviderDisplay", () => {
  it("returns provider/model labels for metrics", () => {
    expect(getProviderDisplay({ provider: "groq-default" })).toEqual({
      providerLabel: "Groq default",
      modelLabel: GROQ_MODEL,
    });
    expect(getProviderDisplay({ provider: "ollama", ollamaModel: "phi3:mini" })).toEqual({
      providerLabel: "Ollama (phi3:mini)",
      modelLabel: "phi3:mini",
    });
  });
});
