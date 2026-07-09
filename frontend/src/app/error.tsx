"use client";

import { useEffect } from "react";
import Link from "next/link";
import { RotateCcw } from "lucide-react";

export default function ErrorBoundary({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    // Full detail (message, stack) stays in the browser console for
    // debugging — the on-screen UI below never shows it to the user,
    // matching the backend's own rule against leaking internals.
    console.error("HANDFLOW encountered an unhandled error:", error);
  }, [error]);

  return (
    <main className="handflow-artboard flex min-h-screen flex-col items-center justify-center px-5 text-center text-white">
      <div className="handflow-surface-strong max-w-md rounded-[30px] p-8">
        <p className="text-2xl font-semibold">Something went wrong</p>
        <p className="mt-3 text-[15px] leading-6 text-[#999999]">
          HANDFLOW hit an unexpected error. Your webcam, if it was on, has stopped — nothing was
          uploaded or lost. Try again, or head back to the homepage.
        </p>
        {error.digest && (
          <p className="mt-4 font-mono text-xs text-[#666666]">Reference: {error.digest}</p>
        )}
        <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:justify-center">
          <button
            type="button"
            onClick={reset}
            className="handflow-pill inline-flex h-11 items-center justify-center gap-2 bg-white px-5 text-sm font-medium text-black transition hover:bg-white/88"
          >
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
            Try again
          </button>
          <Link
            href="/"
            className="handflow-pill inline-flex h-11 items-center justify-center gap-2 bg-[#141414] px-5 text-sm font-medium text-white transition hover:bg-[#1c1c1c]"
          >
            Go home
          </Link>
        </div>
      </div>
    </main>
  );
}
