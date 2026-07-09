import Link from "next/link";
import { ArrowLeft } from "lucide-react";

export const metadata = {
  title: "Privacy — HANDFLOW",
  description: "What HANDFLOW processes, what it saves, and how AI providers are used.",
};

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="border-t border-[#1a1a1a] py-8 first:border-t-0 first:pt-0">
      <h2 className="text-xl font-semibold text-white">{title}</h2>
      <div className="mt-3 space-y-3 text-[15px] leading-7 text-[#999999]">{children}</div>
    </section>
  );
}

export default function PrivacyPage() {
  return (
    <main className="handflow-artboard min-h-screen text-white">
      <section className="mx-auto w-full max-w-3xl px-5 py-10 md:px-8 md:py-16">
        <Link
          href="/"
          className="inline-flex items-center gap-2 text-sm font-medium text-[#999999] transition hover:text-white"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          Back to HANDFLOW
        </Link>

        <h1 className="handflow-display mt-6 text-4xl sm:text-5xl">Privacy</h1>
        <p className="mt-4 max-w-xl text-lg leading-7 text-[#999999]">
          A plain-language explanation of what HANDFLOW processes, what it saves, and what it
          sends to third parties. This is not a substitute for a formal legal privacy policy —
          it&apos;s the same explanation we&apos;d want if we were the ones signing in.
        </p>

        <Section title="Your webcam video never leaves your browser (by default)">
          <p>
            HANDFLOW uses MediaPipe, a hand-tracking library that runs entirely inside your
            browser tab. The camera feed is processed on your own device, frame by frame, to
            find the position of your hand — 21 points per hand, each with an x/y/z coordinate.
          </p>
          <p>
            Only those coordinates are sent to HANDFLOW&apos;s server, over a WebSocket
            connection, roughly 24-30 times per second while you&apos;re signing. The video
            itself — the actual pixels of you and your surroundings — is never uploaded,
            recorded, or transmitted anywhere by default. The one exception is the optional
            Enhanced Gesture Engine described in the next section: an off-by-default mode that
            sends nothing unless you explicitly turn it on yourself. With it off — the state
            every visitor starts in — no code path in this app sends an image or video frame
            to any server.
          </p>
        </Section>

        <Section title="Optional: Enhanced Gesture Engine (off by default)">
          <p>
            Gesture Mode can offer an optional Enhanced Gesture Engine that uses a
            detection model running on HANDFLOW&apos;s server. While — and only while — it is
            enabled, the app sends individual camera frames (JPEG snapshots of the current
            video frame) to the server, which looks for whole-word gestures and immediately
            discards the frame.
          </p>
          <ul className="list-disc space-y-2 pl-5">
            <li>
              <span className="text-white">Doubly opt-in.</span> The option only exists when
              the server operator has enabled it, and it never runs until you have read the
              in-app notice and clicked &quot;Enable Enhanced Gesture Engine&quot; yourself. It
              is never on by default, and it never appears in Spelling Mode or Demo Mode.
            </li>
            <li>
              <span className="text-white">Frames are transient.</span> Each frame is processed
              in memory for one prediction and discarded. Frames are never stored, never
              logged, and never used for anything except that single detection.
            </li>
            <li>
              <span className="text-white">It stops the moment you leave.</span> Switching to
              Spelling Mode or Demo Mode, or turning the engine off, immediately stops frame
              uploads. Spelling Mode always sends only hand landmark coordinates — never
              images — regardless of this setting.
            </li>
          </ul>
        </Section>

        <Section title="What HANDFLOW processes">
          <ul className="list-disc space-y-2 pl-5">
            <li>
              <span className="text-white">Hand landmark coordinates</span> — sent to HANDFLOW&apos;s
              backend over WebSocket while you&apos;re actively signing, used to classify the
              letter or gesture you&apos;re making. These are not stored; each frame is
              processed and discarded.
            </li>
            <li>
              <span className="text-white">The text you build</span> (letters, words, and
              sentences from spelling or gesture recognition) stays in your browser&apos;s
              memory unless you explicitly save a session (see below) or send it for AI polish.
            </li>
            <li>
              <span className="text-white">Connection metadata</span> — HANDFLOW&apos;s server
              logs connection events (when a WebSocket connects/disconnects) including your IP
              address, for operational debugging and abuse prevention. It does not log the
              landmark data, predictions, or transcript text that flow over that connection.
            </li>
          </ul>
        </Section>

        <Section title="What HANDFLOW saves">
          <p>
            Nothing is saved unless you are signed in <span className="text-white">and</span>{" "}
            explicitly click Save. If you use HANDFLOW signed out (including Demo Mode), nothing
            about your session is ever written to a database — it exists only in your browser
            tab and disappears when you close it or leave the page.
          </p>
          <p>When you do save a session, it stores:</p>
          <ul className="list-disc space-y-2 pl-5">
            <li>The raw signed sentence and, if you polished it, the AI-polished version</li>
            <li>Which AI provider and model (if any) were used to polish it</li>
            <li>Basic counts — letters, words, and how long the session lasted</li>
            <li>A timestamp</li>
          </ul>
          <p>
            Every saved session is tied to your authenticated account ID, verified server-side
            on every request — never to a value your browser merely claims. Your account can
            only ever read, list, or delete sessions it created; there is no way to access
            another user&apos;s saved history through this app.
          </p>
          <p>
            <span className="text-white">Demo Mode</span> never saves anything for real, even if
            you&apos;re signed in — its &ldquo;Save transcript&rdquo; button is a clearly labeled
            simulation, since demo data shouldn&apos;t end up mixed into your real history.
          </p>
        </Section>

        <Section title="Deleting your data">
          <p>
            Open History from the app, and delete any saved session individually, or use
            &ldquo;Clear All&rdquo; to remove everything currently listed there. Deletion is
            immediate and permanent — there is no recovery or soft-delete step, and no residual
            record of the deleted text is kept.
          </p>
        </Section>

        <Section title="How AI polish works">
          <p>
            AI polish turns your raw, ASL-order sentence into natural English. What happens to
            that sentence depends on which provider you choose in AI Settings:
          </p>
          <ul className="list-disc space-y-2 pl-5">
            <li>
              <span className="text-white">Groq (default)</span> — your sentence is sent from
              HANDFLOW&apos;s server to Groq&apos;s API, using HANDFLOW&apos;s own shared API key.
              You don&apos;t need an account or key for this option.
            </li>
            <li>
              <span className="text-white">Groq, Gemini, or Anthropic (your own key)</span> —
              your sentence is sent from HANDFLOW&apos;s server to that provider, using the API
              key you entered. Your key is sent only as part of that one request; HANDFLOW&apos;s
              server never stores it. Your key lives only in your own browser&apos;s local
              storage, on your own device.
            </li>
            <li>
              <span className="text-white">Ollama (local)</span> — your sentence never leaves
              your device. The browser calls a model running on your own machine
              (localhost:11434) directly; HANDFLOW&apos;s server is never involved in this path
              at all.
            </li>
          </ul>
          <p>
            In every case, only the text you&apos;ve built is sent for polishing — never webcam
            video, never landmark coordinates.
          </p>
        </Section>

        <Section title="What HANDFLOW does not do">
          <ul className="list-disc space-y-2 pl-5">
            <li>Does not upload, store, or transmit webcam video or images, ever</li>
            <li>Does not store your AI provider API keys on the server</li>
            <li>Does not log the content of your signed sentences or saved transcripts</li>
            <li>Does not share your saved sessions with other users or third parties</li>
            <li>Does not claim to translate full ASL — this is fingerspelling and a small set of recognized gestures, not a substitute for a human interpreter</li>
          </ul>
        </Section>

        <Section title="Third parties involved">
          <ul className="list-disc space-y-2 pl-5">
            <li>
              <span className="text-white">Clerk</span> — handles sign-in, if you choose to sign
              in. See Clerk&apos;s own privacy policy for how they handle authentication data.
            </li>
            <li>
              <span className="text-white">Groq, Google (Gemini), or Anthropic</span> — only if
              you use AI polish with that provider, and only receive the sentence text being
              polished, per each provider&apos;s own data policy.
            </li>
          </ul>
        </Section>
      </section>
    </main>
  );
}
