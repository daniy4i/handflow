import type { Metadata } from "next";
import Link from "next/link";
import { Toaster } from "sonner";

import CopyTranscriptButton from "@/src/components/CopyTranscriptButton";
import { API_URL } from "@/src/lib/env";

type SharedTranscript = {
  raw_sentence: string;
  polished_sentence: string | null;
  created_at: string;
  word_count: number;
  ai_provider_used: string | null;
};

type PageProps = {
  params: { token: string };
};

async function fetchSharedTranscript(token: string): Promise<SharedTranscript | null> {
  try {
    // no-store: a share link's content can change (unshared, re-shared with
    // a rotated token) between requests, and this is a low-traffic page --
    // not worth Next.js's default fetch caching semantics here.
    const response = await fetch(`${API_URL}/api/share/${encodeURIComponent(token)}`, {
      cache: "no-store",
    });

    if (!response.ok) {
      return null;
    }

    return (await response.json()) as SharedTranscript;
  } catch {
    return null;
  }
}

function formatSharedDate(value: string): string {
  return new Intl.DateTimeFormat(undefined, { dateStyle: "long" }).format(new Date(value));
}

export async function generateMetadata({ params }: PageProps): Promise<Metadata> {
  const transcript = await fetchSharedTranscript(params.token);

  if (!transcript) {
    return {
      title: "Transcript not found — HANDFLOW",
      description: "This shared ASL transcript is no longer available.",
    };
  }

  const summarySource = transcript.polished_sentence || transcript.raw_sentence;
  const description = summarySource.length > 100 ? `${summarySource.slice(0, 100)}...` : summarySource;

  return {
    title: "ASL Transcript — HANDFLOW",
    description,
    openGraph: {
      title: "ASL Transcript — HANDFLOW",
      description,
    },
    twitter: {
      card: "summary",
      title: "ASL Transcript — HANDFLOW",
      description,
    },
  };
}

export default async function SharedTranscriptPage({ params }: PageProps) {
  const transcript = await fetchSharedTranscript(params.token);

  return (
    <main className="handflow-artboard flex min-h-screen flex-col items-center px-5 py-10 text-[#F9FAFB] md:py-16">
      <Toaster theme="dark" position="bottom-center" />
      <div className="w-full max-w-2xl">
        <header className="flex items-center justify-between gap-3">
          <Link href="/" className="flex items-center gap-2">
            <span
              aria-hidden="true"
              className="grid h-9 w-9 place-items-center rounded-full bg-white text-sm font-bold text-black shadow-[0_0_32px_rgba(255,255,255,0.14)]"
            >
              H
            </span>{" "}
            <span className="text-xl font-semibold">HANDFLOW</span>
          </Link>
          <Link
            href="/"
            className="inline-flex h-10 items-center gap-2 rounded-full bg-[#3B82F6] px-4 text-sm font-semibold text-white shadow-[0_0_24px_rgba(59,130,246,0.28)] transition hover:bg-[#2563EB]"
          >
            Try HANDFLOW →
          </Link>
        </header>

        {transcript ? (
          <section className="mt-10 rounded-[30px] border border-[#262626] bg-[#090909]/96 p-6 shadow-2xl shadow-black/50 md:p-8">
            <p className="text-2xl font-semibold">ASL Transcript</p>
            <p className="mt-1 text-sm text-[#777777]">
              Shared on {formatSharedDate(transcript.created_at)}
            </p>

            <div className="mt-8">
              <p className="font-mono text-xs font-semibold uppercase tracking-[0.18em] text-[#999999]">
                ─── Raw (ASL order) ───
              </p>
              <p className="mt-3 rounded-[20px] border border-[#262626] bg-[#141414] p-4 text-lg leading-8">
                {transcript.raw_sentence}
              </p>
            </div>

            {transcript.polished_sentence && (
              <div className="mt-6">
                <p className="font-mono text-xs font-semibold uppercase tracking-[0.18em] text-[#999999]">
                  ─── Polished (AI) ───
                </p>
                <p className="mt-3 rounded-[20px] border border-[#3B82F6]/30 bg-[#3B82F6]/10 p-4 text-lg leading-8 text-white">
                  {transcript.polished_sentence}
                </p>
                {transcript.ai_provider_used && (
                  <p className="mt-2 text-right text-xs text-[#777777]">
                    via {transcript.ai_provider_used}
                  </p>
                )}
              </div>
            )}

            <div className="mt-8 flex flex-wrap gap-3">
              <CopyTranscriptButton
                text={transcript.polished_sentence || transcript.raw_sentence}
              />
              <Link
                href="/"
                className="inline-flex h-11 items-center gap-2 rounded-full bg-[#3B82F6] px-5 text-sm font-semibold text-white shadow-[0_0_24px_rgba(59,130,246,0.28)] transition hover:bg-[#2563EB]"
              >
                Try HANDFLOW
              </Link>
            </div>

            <div className="mt-8 border-t border-[#1a1a1a] pt-6 text-center text-xs text-[#666666]">
              Built with HANDFLOW — real-time ASL fingerspelling to text
            </div>
          </section>
        ) : (
          <section className="mt-10 rounded-[30px] border border-[#262626] bg-[#090909]/96 p-8 text-center shadow-2xl shadow-black/50">
            <p className="text-xl font-semibold">This transcript is no longer available</p>
            <p className="mt-2 text-sm text-[#999999]">
              The link may have been removed, or it never existed.
            </p>
            <Link
              href="/"
              className="mt-6 inline-flex h-11 items-center gap-2 rounded-full bg-[#3B82F6] px-5 text-sm font-semibold text-white shadow-[0_0_24px_rgba(59,130,246,0.28)] transition hover:bg-[#2563EB]"
            >
              Try HANDFLOW
            </Link>
          </section>
        )}
      </div>
    </main>
  );
}
