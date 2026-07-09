// Content model + act configuration for the HANDFLOW LABS dossier microsite
// (/labs). This adapts the "classified lab terminal" spec to HANDFLOW's actual
// product: four acts are the recognition pipeline, the ASL grammar engine, the
// gesture set, and the tech stack — instead of the original booth/sessions/
// party/sponsors conference content. All copy here is honest about scope
// (fingerspelling + a small gesture set + AI reconstruction, not full ASL).

export type ActKey = "recognition" | "grammar" | "gestures" | "stack" | "about";

export type ActConfig = {
  key: ActKey;
  /** File code shown top-left of the card and in the act, e.g. "001//RC". */
  code: string;
  /** Nav + card label. */
  label: string;
  /** One-line description under the card label. */
  tagline: string;
  /** Accent color (card underline, active tab fill, act highlights). */
  accent: string;
  /** Faint per-act background tint (washes the void base). */
  tint: string;
};

export const ACTS: ActConfig[] = [
  {
    key: "recognition",
    code: "001//RC",
    label: "Recognition",
    tagline: "How HANDFLOW sees your hands",
    accent: "#3B82F6",
    tint: "#0c1119",
  },
  {
    key: "grammar",
    code: "002//GR",
    label: "Grammar",
    tagline: "ASL order → natural English",
    accent: "#A855F7",
    tint: "#140f1c",
  },
  {
    key: "gestures",
    code: "003//GE",
    label: "Gestures",
    tagline: "The whole-word handshapes",
    accent: "#22C55E",
    tint: "#0a1610",
  },
  {
    key: "stack",
    code: "004//ST",
    label: "Stack",
    tagline: "What it's actually built with",
    accent: "#EAB308",
    tint: "#16130a",
  },
  {
    key: "about",
    code: "005//AB",
    label: "About",
    tagline: "Who built this, and why",
    accent: "#FB7185",
    tint: "#170f13",
  },
];

// Cool blue-gray base (matches the reference dossier), not near-black — so
// the blueprint grid texture reads clearly over it.
export const VOID_TINT = "#121822";

export function getAct(key: ActKey): ActConfig {
  return ACTS.find((act) => act.key === key) ?? ACTS[0];
}

// Header marquee data strip (repeats). Small-caps mono, drifts horizontally.
export const MARQUEE_ITEMS = [
  "REAL-TIME ASL RECOGNITION",
  "FINGERSPELLING + GESTURE MODE",
  "AI-POLISHED ENGLISH",
  "VIDEO NEVER LEAVES YOUR DEVICE",
  "NOT FULL ASL TRANSLATION — HONEST ABOUT SCOPE",
  "PORTFOLIO BUILD // 2026",
];

// ── Recognition act (001//RC) ──────────────────────────────────────────────
export type PipelineStage = {
  code: string;
  name: string;
  detail: string;
};

export const PIPELINE_STAGES: PipelineStage[] = [
  { code: "01", name: "MEDIAPIPE HANDS", detail: "21 hand landmarks extracted in-browser" },
  { code: "02", name: "HANDFLOWNET", detail: "PyTorch MLP · 28 classes · <10ms/frame" },
  { code: "03", name: "GESTURE RULES", detail: "Geometric whole-word classifier" },
  { code: "04", name: "ENSEMBLE", detail: "Both run every frame, cross-validate" },
];

export const RECOGNITION_SPECS = [
  { label: "LANDMARKS", value: "21" },
  { label: "FEATURES", value: "63" },
  { label: "CLASSES", value: "28" },
  { label: "INFERENCE", value: "<10ms" },
];

// ── Grammar act (002//GR) ───────────────────────────────────────────────────
export type GrammarRule = {
  code: string;
  name: string;
  detail: string;
};

export const GRAMMAR_RULES: GrammarRule[] = [
  { code: "01", name: "TOPIC-COMMENT", detail: "Reorder to natural subject-verb-object" },
  { code: "02", name: "TIME-FIRST", detail: "Reconstruct tense from leading time signs" },
  { code: "03", name: "NO ARTICLES", detail: "Add a / an / the where English needs them" },
  { code: "04", name: "NO TO-BE", detail: "Add is / am / are / was as needed" },
  { code: "05", name: "WH-MOVEMENT", detail: "Question word moves to the front" },
  { code: "06", name: "NEGATION", detail: "NOT + verb becomes don't / doesn't / isn't" },
];

// Cycled by the reconstruction "log" panel: raw ASL-order → polished English.
export const RECONSTRUCTIONS = [
  { raw: "YESTERDAY I GO STORE BUY FOOD", polished: "Yesterday I went to the store to buy food." },
  { raw: "I NOT UNDERSTAND", polished: "I don't understand." },
  { raw: "YOU NAME WHAT", polished: "What is your name?" },
  { raw: "TOMORROW MEETING YOU COME", polished: "Are you coming to the meeting tomorrow?" },
];

// ── Gestures act (003//GE) ──────────────────────────────────────────────────
export type GestureStickerDef = {
  id: string;
  name: string;
  handshape: string;
  /** initial position as % of the drop zone, plus a rotation for the collage look */
  x: number;
  y: number;
  rot: number;
};

export const GESTURE_STICKERS: GestureStickerDef[] = [
  { id: "good", name: "GOOD", handshape: "thumbs up", x: 12, y: 16, rot: -8 },
  { id: "bad", name: "BAD", handshape: "thumbs down", x: 58, y: 10, rot: 7 },
  { id: "stop", name: "STOP / HELLO", handshape: "open palm", x: 8, y: 58, rot: 5 },
  { id: "ily", name: "ILY", handshape: "thumb + index + pinky", x: 62, y: 54, rot: -10 },
  { id: "yes", name: "YES", handshape: "closed fist", x: 34, y: 40, rot: 3 },
  { id: "okay", name: "OKAY", handshape: "thumb + index circle", x: 40, y: 70, rot: -4 },
  { id: "numbers", name: "0-10", handshape: "static ASL number proxies", x: 18, y: 78, rot: 8 },
  { id: "no", name: "NO", handshape: "static tap endpoint", x: 72, y: 24, rot: -5 },
];

// ── Stack act (004//ST) ─────────────────────────────────────────────────────
export type StackEntry = {
  name: string;
  blurb?: string;
  url: string;
  tier: "core" | "support";
};

export const STACK_ENTRIES: StackEntry[] = [
  {
    name: "MediaPipe",
    blurb: "Google's on-device hand tracking. Extracts 21 landmarks per frame in the browser — the only thing that ever touches the camera.",
    url: "https://developers.google.com/mediapipe",
    tier: "core",
  },
  {
    name: "PyTorch",
    blurb: "HandFlowNet — a small MLP trained on normalized landmarks. 28 classes, calibrated confidence, sub-10ms inference.",
    url: "https://pytorch.org",
    tier: "core",
  },
  {
    name: "Groq",
    blurb: "Fast LLM inference for the ASL-order → English reconstruction. Bring-your-own-key for Gemini, Anthropic, or local Ollama too.",
    url: "https://groq.com",
    tier: "core",
  },
  { name: "Next.js", url: "https://nextjs.org", tier: "support" },
  { name: "FastAPI", url: "https://fastapi.tiangolo.com", tier: "support" },
  { name: "PostgreSQL", url: "https://www.postgresql.org", tier: "support" },
  { name: "Docker", url: "https://www.docker.com", tier: "support" },
];
