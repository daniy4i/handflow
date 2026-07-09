import { API_URL } from "./env";

export type AIProviderId = "groq-default" | "groq-own" | "gemini" | "anthropic" | "ollama";

export type AIProviderConfig = {
  provider: AIProviderId;
  key?: string;
  ollamaModel?: string;
};

export type PolishRoute =
  | {
      target: "backend";
      url: string;
      headers: Record<string, string>;
      body: { raw_text: string };
      providerLabel: string;
      modelLabel: string;
    }
  | {
      target: "ollama";
      url: string;
      headers: Record<string, string>;
      body: {
        model: string;
        prompt: string;
        stream: false;
        options: { temperature: number; num_predict: number };
      };
      providerLabel: string;
      modelLabel: string;
    };

export const OLLAMA_URL = "http://localhost:11434";
export const GROQ_MODEL = "llama-3.3-70b-versatile";
export const GEMINI_MODEL = "gemini-2.0-flash";
export const ANTHROPIC_MODEL = "claude-haiku-4-5";

export const ASL_POLISH_SYSTEM_PROMPT =
  "You are an ASL-to-English reconstruction assistant. Convert raw ASL gloss or ASL-order text into natural English. Preserve meaning. Do not add facts. Keep the sentence concise, clear, and readable. If input is incomplete, produce the shortest neutral English version that fits without overexplaining.\n\n" +
  "Apply these ASL grammar rules: topic-comment structure (reorder to English subject-verb-object), time signs often come first (reconstruct tense from them), no articles (add a/an/the), no \"to be\" verbs (add is/am/are/was/were), WH-words often at the end (move to the front in English), negation with NOT/NONE (becomes don't/doesn't/isn't/no). Return ONLY the English sentence.";

export const EXAMPLE_ASL_INPUTS = [
  "YESTERDAY I GO STORE BUY FOOD",
  "I NOT UNDERSTAND",
  "TOMORROW MEETING YOU COME?",
  "STORE WHERE?",
  "ME NAME DANIYAL",
  "THANK YOU HELP ME",
  "I FINISH WORK",
  "SHE NOT COME TODAY",
];

export function buildOllamaPrompt(rawText: string) {
  return `${ASL_POLISH_SYSTEM_PROMPT}\n\nRaw ASL text:\n${rawText}`;
}

export function getProviderDisplay(config: AIProviderConfig) {
  if (config.provider === "groq-default") {
    return { providerLabel: "Groq default", modelLabel: GROQ_MODEL };
  }

  if (config.provider === "groq-own") {
    return { providerLabel: "Groq key", modelLabel: GROQ_MODEL };
  }

  if (config.provider === "gemini") {
    return { providerLabel: "Gemini", modelLabel: GEMINI_MODEL };
  }

  if (config.provider === "anthropic") {
    return { providerLabel: "Claude", modelLabel: ANTHROPIC_MODEL };
  }

  return {
    providerLabel: config.ollamaModel ? `Ollama (${config.ollamaModel})` : "Ollama",
    modelLabel: config.ollamaModel || "local",
  };
}

export function getLoadingProviderName(config: AIProviderConfig) {
  if (config.provider === "gemini") return "Gemini";
  if (config.provider === "anthropic") return "Claude";
  if (config.provider === "ollama") return "Ollama";
  return "Groq";
}

export function resolvePolishRoute(
  config: AIProviderConfig,
  rawText: string,
  apiUrl: string = API_URL,
): PolishRoute {
  const text = rawText.trim();
  const { providerLabel, modelLabel } = getProviderDisplay(config);

  if (config.provider === "groq-default") {
    return {
      target: "backend",
      url: `${apiUrl}/api/polish/groq`,
      headers: { "Content-Type": "application/json" },
      body: { raw_text: text },
      providerLabel,
      modelLabel,
    };
  }

  if (config.provider === "groq-own") {
    if (!config.key) {
      throw new Error("Enter your Groq API key first");
    }

    return {
      target: "backend",
      url: `${apiUrl}/api/polish/groq`,
      headers: { "Content-Type": "application/json", "X-Groq-Key": config.key },
      body: { raw_text: text },
      providerLabel,
      modelLabel,
    };
  }

  if (config.provider === "gemini") {
    if (!config.key) {
      throw new Error("Enter your Gemini API key first");
    }

    return {
      target: "backend",
      url: `${apiUrl}/api/polish/gemini`,
      headers: { "Content-Type": "application/json", "X-Gemini-Key": config.key },
      body: { raw_text: text },
      providerLabel,
      modelLabel,
    };
  }

  if (config.provider === "anthropic") {
    if (!config.key) {
      throw new Error("Enter your Anthropic API key first");
    }

    return {
      target: "backend",
      url: `${apiUrl}/api/polish/anthropic`,
      headers: { "Content-Type": "application/json", "X-Anthropic-Key": config.key },
      body: { raw_text: text },
      providerLabel,
      modelLabel,
    };
  }

  if (!config.ollamaModel) {
    throw new Error("Select an Ollama model first");
  }

  return {
    target: "ollama",
    url: `${OLLAMA_URL}/api/generate`,
    headers: { "Content-Type": "application/json" },
    body: {
      model: config.ollamaModel,
      prompt: buildOllamaPrompt(text),
      stream: false,
      options: { temperature: 0.3, num_predict: 200 },
    },
    providerLabel,
    modelLabel: config.ollamaModel,
  };
}
