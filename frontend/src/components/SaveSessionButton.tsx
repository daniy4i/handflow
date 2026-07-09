"use client";

import { useState } from "react";
import { useAuth } from "@clerk/nextjs";
import { Check, Loader2, Save } from "lucide-react";
import { toast } from "sonner";

import { API_URL } from "@/src/lib/env";

type SaveSessionButtonProps = {
  // Only ever rendered by the parent when a signed-in user's id is present
  // (same gating pattern as HistoryDrawer) — calling useAuth() requires a
  // ClerkProvider ancestor, which only exists when Clerk is configured.
  rawSentence: string;
  polishedSentence: string;
  providerUsed: string;
  modelUsed: string;
  modeUsed: "spelling" | "gesture" | "mixed" | "demo";
  letterCount: number;
  wordCount: number;
  durationSeconds: number;
  averageConfidence?: number;
};

export default function SaveSessionButton({
  rawSentence,
  polishedSentence,
  providerUsed,
  modelUsed,
  modeUsed,
  letterCount,
  wordCount,
  durationSeconds,
  averageConfidence,
}: SaveSessionButtonProps) {
  const { getToken } = useAuth();
  const [isSaving, setIsSaving] = useState(false);
  const [justSaved, setJustSaved] = useState(false);

  const handleSave = async () => {
    if (!rawSentence.trim() || isSaving) {
      return;
    }

    setIsSaving(true);

    try {
      const token = await getToken();
      if (!token) {
        throw new Error("Not signed in");
      }

      const response = await fetch(`${API_URL}/api/sessions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          raw_sentence: rawSentence,
          polished_sentence: polishedSentence || null,
          ai_provider_used: providerUsed || null,
          ai_model_used: modelUsed || null,
          mode_used: modeUsed,
          duration_seconds: Math.max(0, Math.round(durationSeconds)),
          letter_count: letterCount,
          word_count: wordCount,
          average_confidence:
            typeof averageConfidence === "number"
              ? Math.max(0, Math.min(averageConfidence, 1))
              : null,
        }),
      });

      if (!response.ok) {
        const data = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to save session");
      }

      toast("Session saved");
      setJustSaved(true);
      window.setTimeout(() => setJustSaved(false), 2000);
    } catch (error) {
      toast(error instanceof Error ? error.message : "Failed to save session");
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <button
      type="button"
      onClick={() => void handleSave()}
      disabled={isSaving || !rawSentence.trim()}
      className="inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-4 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c] disabled:cursor-not-allowed disabled:opacity-45"
      title="Save this session to your history"
    >
      {isSaving ? (
        <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
      ) : justSaved ? (
        <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
      ) : (
        <Save className="h-4 w-4" aria-hidden="true" />
      )}
      {isSaving ? "Saving..." : justSaved ? "Saved" : "Save"}
    </button>
  );
}
