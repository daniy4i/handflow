"use client";

import { useEffect } from "react";

// Only fires if the root layout itself throws (rare — normal page errors
// are caught by error.tsx instead). This replaces the entire document, so
// it must supply its own <html>/<body> and avoid anything that depends on
// context the crashed layout would have provided (e.g. ClerkProvider).
export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error("HANDFLOW encountered a fatal error:", error);
  }, [error]);

  return (
    <html lang="en">
      <body
        style={{
          margin: 0,
          minHeight: "100vh",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "#050505",
          color: "#F9FAFB",
          fontFamily: "system-ui, -apple-system, sans-serif",
          textAlign: "center",
          padding: "20px",
        }}
      >
        <div style={{ maxWidth: 420 }}>
          <p style={{ fontSize: 24, fontWeight: 600, margin: 0 }}>HANDFLOW failed to load</p>
          <p style={{ marginTop: 12, color: "#999999", lineHeight: 1.6 }}>
            Something went wrong loading the app. Nothing was uploaded or lost. Reloading usually
            fixes this.
          </p>
          {error.digest && (
            <p style={{ marginTop: 16, fontFamily: "monospace", fontSize: 12, color: "#666666" }}>
              Reference: {error.digest}
            </p>
          )}
          <button
            type="button"
            onClick={reset}
            style={{
              marginTop: 24,
              height: 44,
              padding: "0 20px",
              borderRadius: 9999,
              background: "#ffffff",
              color: "#000000",
              fontSize: 14,
              fontWeight: 500,
              border: "none",
              cursor: "pointer",
            }}
          >
            Reload
          </button>
        </div>
      </body>
    </html>
  );
}
