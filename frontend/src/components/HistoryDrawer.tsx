"use client";

import { useEffect, useRef, useState } from "react";
import { useAuth } from "@clerk/nextjs";
import { ArrowLeft, Link2, Link2Off, Loader2, Trash2, X } from "lucide-react";
import { toast } from "sonner";

import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";
import { API_URL } from "@/src/lib/env";

type TranslationSession = {
  id: string;
  user_id: string;
  created_at: string;
  raw_sentence: string;
  polished_sentence: string | null;
  ai_provider_used: string | null;
  ai_model_used: string | null;
  mode_used: string | null;
  duration_seconds: number;
  letter_count: number;
  word_count: number;
  average_confidence: number | null;
  share_token: string | null;
};

type HistoryDrawerProps = {
  userId?: string;
  onLoadSession: (text: string) => void;
};

function truncateSentence(sentence: string) {
  return sentence.length > 60 ? `${sentence.slice(0, 60)}...` : sentence;
}

function formatTimestamp(value: string) {
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(value));
}

function formatDuration(seconds: number) {
  const safeSeconds = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(safeSeconds / 60);
  const remainder = safeSeconds % 60;
  return `${minutes}:${String(remainder).padStart(2, "0")}`;
}

function formatConfidence(confidence: number | null) {
  if (typeof confidence !== "number") {
    return "n/a";
  }

  return `${Math.round(confidence * 100)}%`;
}

export default function HistoryDrawer({ userId, onLoadSession }: HistoryDrawerProps) {
  const { getToken } = useAuth();
  const [isOpen, setIsOpen] = useState(false);
  const panelRef = useRef<HTMLElement | null>(null);
  useCloseOnEscape(isOpen, () => setIsOpen(false));
  useFocusTrap(isOpen, panelRef);
  const [sessions, setSessions] = useState<TranslationSession[]>([]);
  const [selectedSession, setSelectedSession] = useState<TranslationSession | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isLoadingDetails, setIsLoadingDetails] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [sharingId, setSharingId] = useState<string | null>(null);

  // userId is only a "is someone signed in" signal for whether to attempt a
  // fetch at all — the backend never trusts it as identity. The actual
  // caller is whoever the Clerk session token (below) verifies to.
  const authHeaders = async (): Promise<Record<string, string>> => {
    const token = await getToken();
    if (!token) {
      throw new Error("Not signed in");
    }
    return { Authorization: `Bearer ${token}` };
  };

  const fetchSessions = async () => {
    if (!userId) {
      setSessions([]);
      return;
    }

    setIsLoading(true);

    try {
      const response = await fetch(`${API_URL}/api/sessions/me`, {
        headers: await authHeaders(),
      });

      if (!response.ok) {
        const data = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to load history");
      }

      setSessions((await response.json()) as TranslationSession[]);
    } catch (error) {
      toast(error instanceof Error ? error.message : "Failed to load history");
    } finally {
      setIsLoading(false);
    }
  };

  const deleteSession = async (sessionId: string) => {
    setDeletingId(sessionId);

    try {
      const response = await fetch(`${API_URL}/api/sessions/${sessionId}`, {
        method: "DELETE",
        headers: await authHeaders(),
      });

      if (!response.ok) {
        const data = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to delete session");
      }

      setSessions((current) => current.filter((session) => session.id !== sessionId));
      setSelectedSession((current) => (current?.id === sessionId ? null : current));
      toast("Session deleted");
    } catch (error) {
      toast(error instanceof Error ? error.message : "Failed to delete session");
    } finally {
      setDeletingId(null);
    }
  };

  const updateSessionShareToken = (sessionId: string, shareToken: string | null) => {
    setSessions((current) =>
      current.map((session) =>
        session.id === sessionId ? { ...session, share_token: shareToken } : session,
      ),
    );
    setSelectedSession((current) =>
      current?.id === sessionId ? { ...current, share_token: shareToken } : current,
    );
  };

  const shareSession = async (sessionId: string) => {
    setSharingId(sessionId);

    try {
      const response = await fetch(`${API_URL}/api/sessions/${sessionId}/share`, {
        method: "POST",
        headers: await authHeaders(),
      });

      if (!response.ok) {
        const data = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to create share link");
      }

      const data = (await response.json()) as { share_url: string };
      const token = data.share_url.split("/t/").pop() ?? "";
      updateSessionShareToken(sessionId, token);

      await navigator.clipboard.writeText(data.share_url);
      toast("Link copied — anyone with this link can view");
    } catch (error) {
      toast(error instanceof Error ? error.message : "Failed to create share link");
    } finally {
      setSharingId(null);
    }
  };

  const unshareSession = async (sessionId: string) => {
    setSharingId(sessionId);

    try {
      const response = await fetch(`${API_URL}/api/sessions/${sessionId}/share`, {
        method: "DELETE",
        headers: await authHeaders(),
      });

      if (!response.ok) {
        const data = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to remove share link");
      }

      updateSessionShareToken(sessionId, null);
      toast("Share link removed");
    } catch (error) {
      toast(error instanceof Error ? error.message : "Failed to remove share link");
    } finally {
      setSharingId(null);
    }
  };

  const openSessionDetails = async (sessionId: string) => {
    setIsLoadingDetails(true);

    try {
      const response = await fetch(`${API_URL}/api/sessions/${sessionId}`, {
        headers: await authHeaders(),
      });

      if (!response.ok) {
        const data = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(data?.detail ?? "Failed to load session details");
      }

      setSelectedSession((await response.json()) as TranslationSession);
    } catch (error) {
      toast(error instanceof Error ? error.message : "Failed to load session details");
    } finally {
      setIsLoadingDetails(false);
    }
  };

  const clearAll = async () => {
    if (!sessions.length || !window.confirm("Delete all visible history sessions?")) {
      return;
    }

    for (const session of sessions) {
      await deleteSession(session.id);
    }
  };

  useEffect(() => {
    if (isOpen) {
      setSelectedSession(null);
      void fetchSessions();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, userId]);

  return (
    <>
      <button
        type="button"
        onClick={() => setIsOpen(true)}
        className="inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-3 text-sm text-white transition hover:bg-[#1c1c1c]"
      >
        <span aria-hidden="true">📋</span>
        History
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
        aria-label="Translation history"
      >
        <header className="flex items-center justify-between border-b border-[#262626] px-5 py-4">
          <div>
            <p className="text-lg font-semibold">History</p>
            <p className="text-sm text-white/50">Last 20 saved sessions</p>
          </div>
          <button
            type="button"
            onClick={() => setIsOpen(false)}
            className="grid h-9 w-9 place-items-center rounded-full bg-[#1c1c1c] text-white/75 transition hover:text-white"
            aria-label="Close history"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </header>

        <div className="flex-1 overflow-y-auto px-5 py-5">
          {selectedSession ? (
            <div className="space-y-4">
              <button
                type="button"
                onClick={() => setSelectedSession(null)}
                className="inline-flex h-9 items-center gap-2 rounded-full border border-[#262626] bg-[#090909] px-3 text-sm text-white/75 transition hover:text-white"
              >
                <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                Back to history
              </button>

              <section className="rounded-[22px] border border-[#262626] bg-[#090909] p-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-[0.16em] text-white/45">
                      Session details
                    </p>
                    <p className="mt-1 text-sm text-white/65">
                      {formatTimestamp(selectedSession.created_at)}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => deleteSession(selectedSession.id)}
                    disabled={deletingId === selectedSession.id}
                    className="inline-flex h-8 items-center gap-2 rounded border border-red-400/20 bg-red-500/10 px-3 text-xs text-red-100 transition hover:bg-red-500/18 disabled:cursor-wait disabled:opacity-50"
                  >
                    {deletingId === selectedSession.id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    Delete
                  </button>
                </div>

                <dl className="mt-4 grid grid-cols-2 gap-3 text-xs text-white/55">
                  <div className="rounded-[14px] bg-white/[0.03] p-3">
                    <dt>Mode</dt>
                    <dd className="mt-1 font-semibold text-white">{selectedSession.mode_used ?? "n/a"}</dd>
                  </div>
                  <div className="rounded-[14px] bg-white/[0.03] p-3">
                    <dt>Duration</dt>
                    <dd className="mt-1 font-semibold text-white">
                      {formatDuration(selectedSession.duration_seconds)}
                    </dd>
                  </div>
                  <div className="rounded-[14px] bg-white/[0.03] p-3">
                    <dt>AI provider</dt>
                    <dd className="mt-1 font-semibold text-white">
                      {selectedSession.ai_provider_used ?? "none"}
                    </dd>
                  </div>
                  <div className="rounded-[14px] bg-white/[0.03] p-3">
                    <dt>Avg confidence</dt>
                    <dd className="mt-1 font-semibold text-white">
                      {formatConfidence(selectedSession.average_confidence)}
                    </dd>
                  </div>
                  <div className="rounded-[14px] bg-white/[0.03] p-3">
                    <dt>Words</dt>
                    <dd className="mt-1 font-semibold text-white">{selectedSession.word_count}</dd>
                  </div>
                  <div className="rounded-[14px] bg-white/[0.03] p-3">
                    <dt>Letters</dt>
                    <dd className="mt-1 font-semibold text-white">{selectedSession.letter_count}</dd>
                  </div>
                </dl>

                <div className="mt-4 space-y-3">
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-[0.14em] text-white/45">
                      Raw ASL order
                    </p>
                    <p className="mt-2 rounded-[16px] border border-white/10 bg-black/20 p-3 text-sm leading-6 text-white/82">
                      {selectedSession.raw_sentence}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs font-semibold uppercase tracking-[0.14em] text-white/45">
                      Polished English
                    </p>
                    <p className="mt-2 rounded-[16px] border border-[#3B82F6]/25 bg-[#3B82F6]/10 p-3 text-sm leading-6 text-white/90">
                      {selectedSession.polished_sentence || "No polished sentence saved."}
                    </p>
                  </div>
                  {selectedSession.ai_model_used && (
                    <p className="text-xs text-white/42">Model: {selectedSession.ai_model_used}</p>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => {
                    onLoadSession(selectedSession.polished_sentence || selectedSession.raw_sentence);
                    setIsOpen(false);
                  }}
                  className="mt-4 h-10 w-full rounded-full bg-[#3B82F6] text-sm font-semibold text-white transition hover:bg-[#2563EB]"
                >
                  Load into translator
                </button>
              </section>
            </div>
          ) : isLoading ? (
            <div className="flex h-32 items-center justify-center text-white/45" role="status">
              <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
              <span className="sr-only">Loading your saved sessions</span>
            </div>
          ) : sessions.length ? (
            <div className="space-y-3">
              {sessions.map((session) => {
                const displaySentence = session.polished_sentence || session.raw_sentence;

                return (
                  <article
                    key={session.id}
                    className="rounded-[22px] border border-[#262626] bg-[#090909] p-3"
                  >
                    <button
                      type="button"
                      onClick={() => void openSessionDetails(session.id)}
                      disabled={isLoadingDetails}
                      className="block w-full text-left"
                    >
                      <div className="flex items-center justify-between gap-3 text-xs text-white/55">
                        <span>{formatTimestamp(session.created_at)}</span>
                        {session.ai_provider_used && (
                          <span className="rounded-full bg-[#0099ff]/10 px-2 py-0.5 text-white">
                            {session.ai_provider_used}
                          </span>
                        )}
                      </div>
                      <p className="mt-2 text-sm leading-6 text-white/80">
                        {truncateSentence(displaySentence)}
                      </p>
                      <p className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-xs text-white/42">
                        <span>{session.word_count} words</span>
                        <span>{formatDuration(session.duration_seconds)}</span>
                        <span>{session.mode_used ?? "mode n/a"}</span>
                        <span>conf {formatConfidence(session.average_confidence)}</span>
                      </p>
                    </button>
                    <div className="mt-3 flex justify-end gap-2">
                      {session.share_token ? (
                        <button
                          type="button"
                          onClick={() => unshareSession(session.id)}
                          disabled={sharingId === session.id}
                          className="inline-flex h-8 items-center gap-2 rounded border border-white/10 bg-white/5 px-3 text-xs text-white/75 transition hover:bg-white/10 disabled:cursor-wait disabled:opacity-50"
                        >
                          {sharingId === session.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                          ) : (
                            <Link2Off className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                          Remove link
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => shareSession(session.id)}
                          disabled={sharingId === session.id}
                          className="inline-flex h-8 items-center gap-2 rounded border border-[#3B82F6]/25 bg-[#3B82F6]/10 px-3 text-xs text-blue-100 transition hover:bg-[#3B82F6]/18 disabled:cursor-wait disabled:opacity-50"
                        >
                          {sharingId === session.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                          ) : (
                            <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                          Share
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => deleteSession(session.id)}
                        disabled={deletingId === session.id}
                        className="inline-flex h-8 items-center gap-2 rounded border border-red-400/20 bg-red-500/10 px-3 text-xs text-red-100 transition hover:bg-red-500/18 disabled:cursor-wait disabled:opacity-50"
                      >
                        {deletingId === session.id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        )}
                        Delete
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          ) : (
            <div className="rounded-[22px] border border-[#262626] bg-[#090909] p-4 text-sm text-white/55">
              No saved sessions yet. Build a sentence and click Save to see it here.
            </div>
          )}
        </div>

        <footer className="border-t border-[#262626] p-5">
          <button
            type="button"
            onClick={clearAll}
            disabled={!sessions.length || Boolean(deletingId)}
            className="h-10 w-full rounded border border-red-400/25 bg-red-500/10 text-sm font-medium text-red-100 transition hover:bg-red-500/18 disabled:cursor-not-allowed disabled:opacity-45"
          >
            Clear All
          </button>
        </footer>
      </aside>
    </>
  );
}
