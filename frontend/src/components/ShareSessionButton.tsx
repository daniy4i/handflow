"use client";

import { useState } from "react";
import { useAuth } from "@clerk/nextjs";
import { Link2, Loader2 } from "lucide-react";
import { toast } from "sonner";

import { API_URL } from "@/src/lib/env";

type ShareSessionButtonProps = {
  // Only ever rendered by the parent when a signed-in user's id is present
  // (same gating pattern as SaveSessionButton/HistoryDrawer) — sharing a
  // sentence requires a saved session tied to a real account.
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

export default function ShareSessionButton({
  rawSentence,
  polishedSentence,
  providerUsed,
  modelUsed,
  modeUsed,
  letterCount,
  wordCount,
  durationSeconds,
  averageConfidence,
}: ShareSessionButtonProps) {
  const { getToken } = useAuth();
  const [isSharing, setIsSharing] = useState(false);

  const handleShare = async () => {
    if (!rawSentence.trim() || isSharing) {
      return;
    }

    setIsSharing(true);

    try {
      const token = await getToken();
      if (!token) {
        throw new Error("Not signed in");
      }

      // This sentence was never explicitly saved (the user just accepted a
      // polish result) -- create the session first, then share the one just
      // created, so "Share" works as a single action instead of requiring
      // Save first.
      const createResponse = await fetch(`${API_URL}/api/sessions`, {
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

      if (!createResponse.ok) {
        const data = (await createResponse.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to save session");
      }

      const created = (await createResponse.json()) as { id: string };

      const shareResponse = await fetch(`${API_URL}/api/sessions/${created.id}/share`, {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
      });

      if (!shareResponse.ok) {
        const data = (await shareResponse.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to create share link");
      }

      const { share_url: shareUrl } = (await shareResponse.json()) as { share_url: string };

      await navigator.clipboard.writeText(shareUrl);
      toast("Link copied — anyone with this link can view");
    } catch (error) {
      toast(error instanceof Error ? error.message : "Failed to create share link");
    } finally {
      setIsSharing(false);
    }
  };

  return (
    <button
      type="button"
      onClick={() => void handleShare()}
      disabled={isSharing || !rawSentence.trim()}
      className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-full bg-[#141414] px-3 text-xs font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c] disabled:cursor-not-allowed disabled:opacity-45"
      title="Save and share this sentence"
    >
      {isSharing ? (
        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
      ) : (
        <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
      )}
      Share
    </button>
  );
}
