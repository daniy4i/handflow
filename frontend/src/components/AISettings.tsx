"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  Check,
  ChevronRight,
  Cloud,
  Download,
  Eye,
  EyeOff,
  Laptop,
  Loader2,
  Settings,
  X,
} from "lucide-react";
import { toast } from "sonner";

import { API_URL } from "@/src/lib/env";
import { fetchWithTimeout } from "@/src/lib/fetchWithTimeout";
import {
  EXAMPLE_ASL_INPUTS,
  type AIProviderConfig,
  type AIProviderId as Provider,
} from "@/src/lib/aiProviderRouting";
import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";

export type { AIProviderConfig };

type AISettingsProps = {
  onProviderChange: (config: AIProviderConfig) => void;
};

type OllamaModel = {
  name: string;
  size: string;
  modified: string;
};

type StoredSettings = {
  selectedProvider: Provider;
  userGroqKey: string;
  userGeminiKey: string;
  userAnthropicKey: string;
  selectedOllamaModel: string;
};

const STORAGE_KEY = "handflow.ai.settings";
const OLLAMA_URL = "http://localhost:11434";
const TEST_RAW_TEXT = EXAMPLE_ASL_INPUTS[0];
const RECOMMENDED_MODELS = [
  { name: "llama3.2:3b", size: "2.0 GB" },
  { name: "gemma3:4b", size: "2.5 GB" },
  { name: "phi3:mini", size: "2.2 GB" },
  { name: "mistral:7b", size: "4.1 GB" },
];

const DEFAULT_SETTINGS: StoredSettings = {
  selectedProvider: "groq-default",
  userGroqKey: "",
  userGeminiKey: "",
  userAnthropicKey: "",
  selectedOllamaModel: "",
};

function formatModelSize(sizeBytes?: number) {
  if (!sizeBytes) {
    return "";
  }

  let size = sizeBytes;
  for (const unit of ["B", "KB", "MB", "GB", "TB"]) {
    if (size < 1024 || unit === "TB") {
      return unit === "B" ? `${Math.round(size)} ${unit}` : `${size.toFixed(1)} ${unit}`;
    }
    size /= 1024;
  }

  return "";
}

function maskKey(key: string) {
  if (!key) {
    return "Not saved";
  }

  if (key.length <= 8) {
    return "Saved";
  }

  return `${key.slice(0, 4)}...${key.slice(-4)}`;
}

export default function AISettings({ onProviderChange }: AISettingsProps) {
  const [isOpen, setIsOpen] = useState(false);
  const panelRef = useRef<HTMLElement | null>(null);
  const hasCheckedOllamaRef = useRef(false);
  useCloseOnEscape(isOpen, () => setIsOpen(false));
  useFocusTrap(isOpen, panelRef);
  const [isHydrated, setIsHydrated] = useState(false);
  const [settings, setSettings] = useState<StoredSettings>(DEFAULT_SETTINGS);
  const [showKeys, setShowKeys] = useState<Record<string, boolean>>({});
  const [ollamaRunning, setOllamaRunning] = useState(false);
  const [ollamaModels, setOllamaModels] = useState<OllamaModel[]>([]);
  const [isCheckingOllama, setIsCheckingOllama] = useState(false);
  const [testingProvider, setTestingProvider] = useState<Provider | null>(null);
  const [pullingModel, setPullingModel] = useState<string | null>(null);

  const installedModelNames = useMemo(
    () => new Set(ollamaModels.map((model) => model.name)),
    [ollamaModels],
  );

  const updateSettings = (nextSettings: Partial<StoredSettings>) => {
    setSettings((current) => ({
      ...current,
      ...nextSettings,
    }));
  };

  const selectProvider = (provider: Provider) => {
    updateSettings({ selectedProvider: provider });
  };

  const refreshOllamaStatus = async () => {
    hasCheckedOllamaRef.current = true;
    setIsCheckingOllama(true);

    try {
      const response = await fetchWithTimeout(`${OLLAMA_URL}/api/tags`, {}, 5000);

      if (!response.ok) {
        throw new Error("Ollama is not responding");
      }

      const data = (await response.json()) as {
        models?: Array<{ name?: string; size?: number; modified_at?: string }>;
      };
      const models =
        data.models?.map((model) => ({
          name: model.name ?? "",
          size: formatModelSize(model.size),
          modified: model.modified_at ?? "",
        })) ?? [];

      setOllamaRunning(true);
      setOllamaModels(models);

      if (!settings.selectedOllamaModel && models[0]?.name) {
        updateSettings({ selectedOllamaModel: models[0].name });
      }
    } catch {
      setOllamaRunning(false);
      setOllamaModels([]);
    } finally {
      setIsCheckingOllama(false);
    }
  };

  const testProvider = async (provider: Provider) => {
    setTestingProvider(provider);

    try {
      if (provider === "ollama") {
        if (!settings.selectedOllamaModel) {
          throw new Error("Select an Ollama model first");
        }

        const response = await fetchWithTimeout(`${OLLAMA_URL}/api/generate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: settings.selectedOllamaModel,
            prompt: TEST_RAW_TEXT,
            stream: false,
            options: { temperature: 0.3, num_predict: 40 },
          }),
        });

        if (!response.ok) {
          throw new Error("Ollama test failed");
        }
      } else {
        const endpoint =
          provider === "gemini"
            ? "/api/polish/gemini"
            : provider === "anthropic"
              ? "/api/polish/anthropic"
              : "/api/polish/groq";
        const headers: Record<string, string> = {
          "Content-Type": "application/json",
        };

        if (provider === "groq-own") {
          if (!settings.userGroqKey) {
            throw new Error("Enter your Groq API key first");
          }
          headers["X-Groq-Key"] = settings.userGroqKey;
        }

        if (provider === "gemini") {
          if (!settings.userGeminiKey) {
            throw new Error("Enter your Gemini API key first");
          }
          headers["X-Gemini-Key"] = settings.userGeminiKey;
        }

        if (provider === "anthropic") {
          if (!settings.userAnthropicKey) {
            throw new Error("Enter your Anthropic API key first");
          }
          headers["X-Anthropic-Key"] = settings.userAnthropicKey;
        }

        const response = await fetchWithTimeout(`${API_URL}${endpoint}`, {
          method: "POST",
          headers,
          body: JSON.stringify({ raw_text: TEST_RAW_TEXT }),
        });
        const data = (await response.json()) as { error?: string; detail?: string };

        if (!response.ok || data.error) {
          throw new Error(data.error ?? data.detail ?? "Connection test failed");
        }
      }

      toast("Connection test passed");
    } catch (error) {
      toast(error instanceof Error ? error.message : "Connection test failed");
    } finally {
      setTestingProvider(null);
    }
  };

  const pullModel = async (model: string) => {
    setPullingModel(model);

    try {
      const response = await fetch(`${OLLAMA_URL}/api/pull`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: model, stream: false }),
      });

      if (!response.ok) {
        throw new Error("Model download failed");
      }

      toast(`${model} downloaded`);
      await refreshOllamaStatus();
    } catch (error) {
      toast(error instanceof Error ? error.message : "Model download failed");
    } finally {
      setPullingModel(null);
    }
  };

  useEffect(() => {
    const savedSettings = window.localStorage.getItem(STORAGE_KEY);

    if (savedSettings) {
      try {
        setSettings({
          ...DEFAULT_SETTINGS,
          ...(JSON.parse(savedSettings) as Partial<StoredSettings>),
        });
      } catch {
        window.localStorage.removeItem(STORAGE_KEY);
      }
    }

    setIsHydrated(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!isHydrated || !isOpen || hasCheckedOllamaRef.current) {
      return;
    }

    void refreshOllamaStatus();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isHydrated, isOpen]);

  useEffect(() => {
    if (!isHydrated) {
      return;
    }

    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));

    const providerConfig: AIProviderConfig = {
      provider: settings.selectedProvider,
    };

    if (settings.selectedProvider === "groq-own") {
      providerConfig.key = settings.userGroqKey;
    }

    if (settings.selectedProvider === "gemini") {
      providerConfig.key = settings.userGeminiKey;
    }

    if (settings.selectedProvider === "anthropic") {
      providerConfig.key = settings.userAnthropicKey;
    }

    if (settings.selectedProvider === "ollama") {
      providerConfig.ollamaModel = settings.selectedOllamaModel;
    }

    onProviderChange(providerConfig);
  }, [isHydrated, onProviderChange, settings]);

  const providerCards = [
    {
      id: "groq-default" as const,
      title: "Groq (Default)",
      description: "Powered by llama-3.3-70b · No setup needed",
      activeText: "Active",
      icon: Cloud,
    },
    {
      id: "groq-own" as const,
      title: "Groq (Your Key)",
      description: maskKey(settings.userGroqKey),
      icon: Cloud,
    },
    {
      id: "gemini" as const,
      title: "Google Gemini",
      description: maskKey(settings.userGeminiKey),
      icon: Cloud,
    },
    {
      id: "anthropic" as const,
      title: "Anthropic Claude",
      description: maskKey(settings.userAnthropicKey),
      icon: Cloud,
    },
  ];

  return (
    <>
      <button
        type="button"
        onClick={() => setIsOpen(true)}
        className="inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-3 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
        aria-label="Open AI settings"
      >
        <Settings className="h-4 w-4" aria-hidden="true" />
        <span className="hidden sm:inline">AI</span>
      </button>

      <div
        className={`fixed inset-0 z-40 bg-black/55 transition-opacity duration-300 ${
          isOpen ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
        onClick={() => setIsOpen(false)}
      />

      <aside
        ref={panelRef}
        tabIndex={-1}
        className={`fixed inset-x-0 bottom-0 z-50 flex max-h-[92dvh] w-full flex-col rounded-t-[30px] border-t border-[#262626] bg-[#141414] text-white shadow-2xl shadow-black/50 transition-transform duration-300 md:inset-x-auto md:right-0 md:top-0 md:h-dvh md:max-h-none md:max-w-md md:rounded-none md:border-l md:border-t-0 ${
          isOpen ? "translate-y-0 md:translate-x-0" : "translate-y-full md:translate-x-full md:translate-y-0"
        }`}
        aria-label="AI provider settings"
      >
        <header className="flex items-center justify-between border-b border-[#262626] px-5 py-4">
          <div>
            <p className="text-lg font-semibold">AI Settings</p>
            <p className="text-sm text-white/50">Model picker</p>
          </div>
          <button
            type="button"
            onClick={() => setIsOpen(false)}
            className="grid h-9 w-9 place-items-center rounded-full bg-[#1c1c1c] text-white/75 transition hover:text-white"
            aria-label="Close AI settings"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </header>

        <div className="flex-1 space-y-6 overflow-y-auto px-5 py-5">
          <section className="space-y-3">
            <div className="flex items-center gap-3 text-xs font-semibold uppercase tracking-normal text-white/45">
              <span>Cloud Providers</span>
              <span className="h-px flex-1 bg-white/10" />
            </div>

            {providerCards.map((provider) => {
              const Icon = provider.icon;
              const isSelected = settings.selectedProvider === provider.id;

              return (
                <div
                  key={provider.id}
                  className={`rounded-[22px] border p-3 transition ${
                    isSelected
                      ? "border-[#0099ff] bg-[#0099ff]/10 shadow-[0_0_0_1px_rgba(0,153,255,0.24)]"
                      : "border-[#262626] bg-[#090909]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => selectProvider(provider.id)}
                    className="flex w-full items-start gap-3 text-left"
                  >
                    <span
                      className={`mt-0.5 grid h-6 w-6 shrink-0 place-items-center rounded-full border ${
                        isSelected
                          ? "border-[#0099ff] bg-[#0099ff] text-black"
                          : "border-white/25 text-white/35"
                      }`}
                    >
                      {isSelected && <Check className="h-4 w-4" aria-hidden="true" />}
                    </span>
                    <Icon className="mt-0.5 h-5 w-5 shrink-0 text-white/55" aria-hidden="true" />
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center justify-between gap-3">
                        <span className="font-medium">{provider.title}</span>
                        {isSelected && (
                          <span className="rounded-full bg-[#0099ff]/20 px-2 py-0.5 text-xs text-white">
                            {provider.activeText ?? "Selected"}
                          </span>
                        )}
                      </span>
                      <span className="mt-1 block text-sm text-white/50">
                        {provider.description}
                      </span>
                    </span>
                  </button>

                  {provider.id !== "groq-default" && (
                    <ProviderKeyInput
                      id={provider.id}
                      placeholder={
                        provider.id === "groq-own"
                          ? "Enter your Groq API key..."
                          : provider.id === "gemini"
                            ? "Enter Gemini API key..."
                            : "Enter Anthropic API key..."
                      }
                      value={
                        provider.id === "groq-own"
                          ? settings.userGroqKey
                          : provider.id === "gemini"
                            ? settings.userGeminiKey
                            : settings.userAnthropicKey
                      }
                      isVisible={showKeys[provider.id] ?? false}
                      isTesting={testingProvider === provider.id}
                      onToggleVisible={() =>
                        setShowKeys((current) => ({
                          ...current,
                          [provider.id]: !current[provider.id],
                        }))
                      }
                      onChange={(value) => {
                        if (provider.id === "groq-own") {
                          updateSettings({ userGroqKey: value });
                        } else if (provider.id === "gemini") {
                          updateSettings({ userGeminiKey: value });
                        } else {
                          updateSettings({ userAnthropicKey: value });
                        }
                      }}
                      onSave={() => {
                        selectProvider(provider.id);
                        toast("Saved");
                      }}
                      onTest={() => testProvider(provider.id)}
                    />
                  )}

                  {provider.id === "groq-default" && (
                    <div className="mt-3 flex justify-end">
                      <TestButton
                        isTesting={testingProvider === provider.id}
                        onClick={() => testProvider(provider.id)}
                      />
                    </div>
                  )}
                </div>
              );
            })}
          </section>

          <section className="space-y-3">
            <div className="flex items-center gap-3 text-xs font-semibold uppercase tracking-normal text-white/45">
              <span>Local Models (via Ollama)</span>
              <span className="h-px flex-1 bg-white/10" />
            </div>

            <div
              className={`rounded-[22px] border p-3 transition ${
                settings.selectedProvider === "ollama"
                  ? "border-[#0099ff] bg-[#0099ff]/10"
                  : "border-[#262626] bg-[#090909]"
              }`}
            >
              <div className="flex items-center justify-between gap-3">
                <button
                  type="button"
                  onClick={() => selectProvider("ollama")}
                  className="flex min-w-0 items-center gap-3 text-left"
                >
                  <span
                    className={`grid h-6 w-6 shrink-0 place-items-center rounded-full border ${
                      settings.selectedProvider === "ollama"
                        ? "border-[#0099ff] bg-[#0099ff] text-black"
                        : "border-white/25 text-white/35"
                    }`}
                  >
                    {settings.selectedProvider === "ollama" && (
                      <Check className="h-4 w-4" aria-hidden="true" />
                    )}
                  </span>
                  <Laptop className="h-5 w-5 text-white/55" aria-hidden="true" />
                  <span>
                    <span className="block font-medium">Ollama</span>
                    <span className="block text-sm text-white/50">
                      Local models on your machine
                    </span>
                  </span>
                </button>

                <button
                  type="button"
                  onClick={refreshOllamaStatus}
                  className="inline-flex h-9 items-center gap-2 rounded-full bg-[#1c1c1c] px-3 text-xs text-white/70 transition hover:text-white"
                >
                  {isCheckingOllama ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  Refresh
                </button>
              </div>

              <div className="mt-4 flex items-center gap-2 text-sm">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    ollamaRunning ? "bg-emerald-400" : "bg-red-500"
                  }`}
                  aria-hidden="true"
                />
                <span className={ollamaRunning ? "text-emerald-200" : "text-red-200"}>
                  {ollamaRunning ? "Ollama detected" : "Not running"}
                </span>
              </div>

              {ollamaRunning && (
                <div className="mt-4 space-y-2">
                  {ollamaModels.length > 0 ? (
                    ollamaModels.map((model) => (
                      <label
                        key={model.name}
                        className="flex items-center justify-between gap-3 rounded-[16px] border border-[#262626] bg-black/20 px-3 py-2 text-sm"
                      >
                        <span className="flex min-w-0 items-center gap-3">
                          <input
                            type="radio"
                            name="ollama-model"
                            checked={settings.selectedOllamaModel === model.name}
                            onChange={() =>
                              updateSettings({
                                selectedProvider: "ollama",
                                selectedOllamaModel: model.name,
                              })
                            }
                            className="h-4 w-4 accent-[#0099ff]"
                          />
                          <span className="truncate font-mono">{model.name}</span>
                        </span>
                        <span className="shrink-0 text-white/45">{model.size}</span>
                      </label>
                    ))
                  ) : (
                    <p className="rounded-[16px] border border-[#262626] bg-black/20 px-3 py-2 text-sm text-white/45">
                      No local models installed
                    </p>
                  )}

                  <div className="flex justify-end">
                    <TestButton
                      isTesting={testingProvider === "ollama"}
                      onClick={() => testProvider("ollama")}
                    />
                  </div>
                </div>
              )}
            </div>
          </section>

          <section className="space-y-3">
            <div className="flex items-center gap-3 text-xs font-semibold uppercase tracking-normal text-white/45">
              <span>Recommended Local Models</span>
              <span className="h-px flex-1 bg-white/10" />
            </div>

            <div className="space-y-2 rounded-[22px] border border-[#262626] bg-[#090909] p-3">
              <p className="text-sm text-white/55">
                Models good for this task: llama3.2:3b · gemma3:4b · phi3:mini · mistral:7b
              </p>
              {RECOMMENDED_MODELS.map((model) => {
                const isInstalled = installedModelNames.has(model.name);

                return (
                  <div
                    key={model.name}
                    className="flex items-center justify-between gap-3 rounded-[16px] border border-[#262626] bg-black/20 px-3 py-2 text-sm"
                  >
                    <span className="min-w-0">
                      <span className="block truncate font-mono">{model.name}</span>
                      <span className="text-white/45">{model.size}</span>
                    </span>
                    {isInstalled ? (
                      <button
                        type="button"
                        onClick={() =>
                          updateSettings({
                            selectedProvider: "ollama",
                            selectedOllamaModel: model.name,
                          })
                        }
                        className="h-8 rounded-full border border-[#0099ff]/35 bg-[#0099ff]/10 px-3 text-xs text-white transition hover:bg-[#0099ff]/18"
                      >
                        Select
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => pullModel(model.name)}
                        disabled={!ollamaRunning || pullingModel === model.name}
                        className="inline-flex h-8 items-center gap-2 rounded-full bg-[#1c1c1c] px-3 text-xs text-white/70 transition hover:text-white disabled:cursor-not-allowed disabled:opacity-45"
                      >
                        {pullingModel === model.name ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        ) : (
                          <Download className="h-3.5 w-3.5" aria-hidden="true" />
                        )}
                        Download
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </section>

          <section className="rounded-[22px] border border-[#262626] bg-[#090909] p-3">
            <div className="flex items-start gap-3">
              <span className="text-lg" aria-hidden="true">
                💡
              </span>
              <p className="text-sm leading-6 text-white/58">
                Your API keys are stored in your browser only. They are never
                saved on our servers. Local models run entirely on your machine.{" "}
                <Link href="/privacy" className="underline decoration-white/30 underline-offset-2 hover:text-white">
                  Read the full privacy notice
                </Link>
                .
              </p>
            </div>
          </section>
        </div>
      </aside>
    </>
  );
}

type ProviderKeyInputProps = {
  id: Provider;
  placeholder: string;
  value: string;
  isVisible: boolean;
  isTesting: boolean;
  onChange: (value: string) => void;
  onSave: () => void;
  onTest: () => void;
  onToggleVisible: () => void;
};

function ProviderKeyInput({
  placeholder,
  value,
  isVisible,
  isTesting,
  onChange,
  onSave,
  onTest,
  onToggleVisible,
}: ProviderKeyInputProps) {
  return (
    <div className="mt-3 space-y-2">
      <div className="flex gap-2">
        <div className="relative min-w-0 flex-1">
          <input
            type={isVisible ? "text" : "password"}
            value={value}
            onChange={(event) => onChange(event.target.value)}
            placeholder={placeholder}
            className="h-10 w-full rounded-[14px] border border-[#262626] bg-black/28 px-3 pr-10 text-sm text-white outline-none transition placeholder:text-white/30 focus:border-[#0099ff]"
          />
          <button
            type="button"
            onClick={onToggleVisible}
            className="absolute right-2 top-1/2 grid h-7 w-7 -translate-y-1/2 place-items-center rounded-full text-white/45 transition hover:text-white"
            aria-label={isVisible ? "Hide API key" : "Show API key"}
          >
            {isVisible ? (
              <EyeOff className="h-4 w-4" aria-hidden="true" />
            ) : (
              <Eye className="h-4 w-4" aria-hidden="true" />
            )}
          </button>
        </div>
        <button
          type="button"
          onClick={onSave}
          className="h-10 rounded-full bg-white px-4 text-sm font-medium text-black transition hover:bg-white/88"
        >
          Save
        </button>
      </div>
      <div className="flex justify-end">
        <TestButton isTesting={isTesting} onClick={onTest} />
      </div>
    </div>
  );
}

type TestButtonProps = {
  isTesting: boolean;
  onClick: () => void;
};

function TestButton({ isTesting, onClick }: TestButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={isTesting}
      className="inline-flex h-8 items-center gap-2 rounded-full bg-[#1c1c1c] px-3 text-xs text-white/70 transition hover:text-white disabled:cursor-wait disabled:opacity-60"
    >
      {isTesting && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
      Test Connection
    </button>
  );
}
