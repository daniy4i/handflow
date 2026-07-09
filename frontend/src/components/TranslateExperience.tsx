"use client";

import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
  type ComponentType,
  type ReactNode,
} from "react";
import Link from "next/link";
import {
  ChevronRight,
  Clapperboard,
  Copy,
  Hand,
  Loader2,
  PenLine,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Undo2,
  Video,
  Zap,
} from "lucide-react";
import { Toaster, toast } from "sonner";

import AISettings, { type AIProviderConfig } from "@/src/components/AISettings";
import ASLReference from "@/src/components/ASLReference";
import DemoModePanel from "@/src/components/DemoModePanel";
import DictionaryPanel from "@/src/components/DictionaryPanel";
import HandTracker from "@/src/components/HandTracker";
import HeaderMoreMenu, { HEADER_MORE_MENU_ITEM_CLASS } from "@/src/components/HeaderMoreMenu";
import HistoryDrawer from "@/src/components/HistoryDrawer";
import HowItWorksModal from "@/src/components/HowItWorksModal";
import SaveSessionButton from "@/src/components/SaveSessionButton";
import ShareSessionButton from "@/src/components/ShareSessionButton";
import SignalQuality, { GestureWarningTooltip } from "@/src/components/SignalQuality";
import {
  FistIcon,
  ILYIcon,
  OKIcon,
  OpenPalmIcon,
  ThumbsDownIcon,
  ThumbsUpIcon,
} from "@/src/components/GestureIcons";
import LiveTutorial, { type LiveTutorialStep } from "@/src/components/LiveTutorial";
import MetricsPanel from "@/src/components/MetricsPanel";
import QuickPhrases from "@/src/components/QuickPhrases";
import { useAIPolish } from "@/src/hooks/useAIPolish";
import { useHandFlowPipeline, type RecognitionMode } from "@/src/hooks/useHandFlowPipeline";
import { useWordBuilder, type SentenceToken, type WordSource } from "@/src/hooks/useWordBuilder";
import { getProviderDisplay } from "@/src/lib/aiProviderRouting";
import { shouldShowPolishNudge } from "@/src/lib/polishNudge";
import { MARQUEE_ITEMS } from "@/src/components/labs/labsData";
import { API_URL, warnIfMisconfigured } from "@/src/lib/env";
import {
  DETR_ENABLE_BUTTON_LABEL,
  DETR_OPTION_LABEL,
  DETR_PRIVACY_NOTICE,
  MODEL_CONFIDENCE_LABEL,
  activeEngineBadge,
  detrReducer,
  evaluatedGestureWords,
  filterShippedDetections,
  isDetrOptionVisible,
  recommendedConfidenceLabel,
  shouldDeactivateDetr,
  toGesturePrediction,
  type DetrCapability,
  type DetrDetection,
} from "@/src/lib/detrEngine";
import { fetchDetrCapability, postDetrFrame } from "@/src/lib/detrClient";

type TranslateExperienceProps = {
  banner?: ReactNode;
  headerActions?: ReactNode;
  historyUserId?: string;
  initialAppMode?: "live" | "demo";
};

type DictionaryEntry = {
  primary: string;
  synonyms: string[];
  category: string;
  usage_examples: string[];
};
const LIVE_TUTORIAL_SESSION_KEY = "handflow.liveTutorial.completed";
type CheatSheetGesture = {
  icon?: ComponentType<{ className?: string }>;
  glyph?: string;
  name: string;
  handshape: string;
  group: "Words" | "Motion" | "Numbers";
  note?: string;
};

const GESTURE_CHEAT_SHEET: CheatSheetGesture[] = [
  { icon: ThumbsUpIcon, name: "GOOD", handshape: "thumbs up", group: "Words" },
  { icon: ThumbsDownIcon, name: "BAD", handshape: "thumbs down", group: "Words" },
  {
    icon: OpenPalmIcon,
    name: "STOP / HELLO",
    handshape: "open palm; higher near face = hello",
    group: "Words",
  },
  { icon: ILYIcon, name: "ILY", handshape: "thumb + index + pinky", group: "Words" },
  { icon: FistIcon, name: "YES", handshape: "closed fist", group: "Words" },
  { icon: OKIcon, name: "OKAY", handshape: "thumb + index circle", group: "Words" },
  {
    glyph: "NO",
    name: "NO",
    handshape: "index + middle tap to thumb",
    group: "Motion",
    note: "Requires the tap motion; the endpoint alone is ignored.",
  },
  {
    glyph: "PLS",
    name: "PLEASE",
    handshape: "flat hand circular path",
    group: "Motion",
    note: "Conservative one-hand motion proxy.",
  },
  { glyph: "0", name: "0", handshape: "O hand", group: "Numbers" },
  { glyph: "1", name: "1", handshape: "index up", group: "Numbers" },
  { glyph: "2", name: "2", handshape: "index + middle", group: "Numbers" },
  { glyph: "3", name: "3", handshape: "thumb + index + middle", group: "Numbers" },
  { glyph: "4", name: "4", handshape: "four fingers, thumb folded", group: "Numbers" },
  {
    glyph: "5",
    name: "5",
    handshape: "low open palm",
    group: "Numbers",
    note: "Constrained low-frame proxy so STOP/HELLO keep priority.",
  },
  { glyph: "6", name: "6", handshape: "thumb touches pinky", group: "Numbers" },
  { glyph: "7", name: "7", handshape: "thumb touches ring", group: "Numbers" },
  { glyph: "8", name: "8", handshape: "thumb touches middle", group: "Numbers" },
  {
    glyph: "9",
    name: "9",
    handshape: "low thumb + index circle",
    group: "Numbers",
    note: "Constrained low-frame proxy so OKAY keeps priority.",
  },
  {
    glyph: "10",
    name: "10",
    handshape: "compact vertical thumb",
    group: "Numbers",
    note: "Real ASL usually includes a small thumb shake.",
  },
];
const UNSUPPORTED_MOTION_GESTURES = [
  "THANK YOU",
  "SORRY",
  "MORE",
  "HELP",
  "WANT",
  "ME/I",
  "YOU",
  "NAME",
];

function getSourceIcon(source?: WordSource) {
  if (source === "gesture") {
    return "🤟";
  }

  if (source === "quick") {
    return "⚡";
  }

  return "";
}

const SentenceWord = memo(function SentenceWord({ word, source }: { word: string; source?: WordSource }) {
  const [entry, setEntry] = useState<DictionaryEntry | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  const cleanWord = word.replace(/[^\w']/g, "").toLowerCase();
  const sourceIcon = getSourceIcon(source);
  const displayWord = source === "gesture" ? word.toLowerCase() : word;
  const chipClass =
    source === "gesture"
      ? "border-[#3B82F6]/60 bg-[#3B82F6] text-white shadow-[0_0_18px_rgba(59,130,246,0.35)]"
      : source === "quick"
        ? "border-[#22C55E]/55 bg-[#22C55E] text-black"
        : source === "spelled"
          ? "border-white/80 bg-[#F9FAFB] text-black"
          : "border-transparent bg-transparent text-inherit";

  useEffect(() => {
    if (!isOpen || !cleanWord || entry) {
      return;
    }

    const controller = new AbortController();
    void fetch(`${API_URL}/api/dictionary/lookup?word=${encodeURIComponent(cleanWord)}`, {
      signal: controller.signal,
    })
      .then((response) => (response.ok ? response.json() : null))
      .then((data: DictionaryEntry | null) => {
        if (data) {
          setEntry(data);
        }
      })
      .catch(() => undefined);

    return () => controller.abort();
  }, [cleanWord, entry, isOpen]);

  return (
    <span
      className="group relative inline-flex items-baseline"
      onMouseEnter={() => setIsOpen(true)}
      onMouseLeave={() => setIsOpen(false)}
    >
      <span
        className={`word-chip-slide inline-flex h-6 max-w-[128px] items-center gap-1 rounded-full border px-2 text-xs font-semibold leading-none transition ${chipClass}`}
      >
        {sourceIcon && (
          <span className="shrink-0 text-[0.78em] leading-none" aria-label={`${source} source`}>
            {sourceIcon}
          </span>
        )}
        <span className="min-w-0 overflow-hidden text-ellipsis whitespace-nowrap">
          {displayWord}
        </span>
      </span>
      {isOpen && entry && (
        <span className="absolute bottom-full left-1/2 z-30 mb-2 w-64 -translate-x-1/2 rounded-[16px] border border-[#262626] bg-[#141414] p-3 text-left text-xs leading-5 text-white shadow-2xl shadow-black/50">
          <span className="block font-semibold">{entry.primary}</span>
          <span className="mt-1 block text-[#999999]">
            {entry.category}
            {entry.synonyms.length ? ` · ${entry.synonyms.slice(0, 4).join(", ")}` : ""}
          </span>
          <span className="mt-2 block text-[#cfcfcf]">{entry.usage_examples?.[0]}</span>
        </span>
      )}
    </span>
  );
});

const SentenceText = memo(function SentenceText({ text, tokens }: { text?: string; tokens?: SentenceToken[] }) {
  if (tokens) {
    return (
      <>
        {tokens.map((token, index) => (
          <span key={`${token.text}-${token.source}-${index}`}>
            {index > 0 && " "}
            <SentenceWord word={token.text} source={token.source} />
          </span>
        ))}
      </>
    );
  }

  return (
    <>
      {(text ?? "").split(/(\s+)/).map((part, index) =>
        part.trim() ? <SentenceWord key={`${part}-${index}`} word={part} /> : part,
      )}
    </>
  );
});

export default function TranslateExperience({
  banner,
  headerActions,
  historyUserId,
  initialAppMode = "live",
}: TranslateExperienceProps) {
  const [aiProviderConfig, setAiProviderConfig] = useState<AIProviderConfig>({
    provider: "groq-default",
  });
  // Live Mode drives everything from the real webcam/classifier pipeline
  // below. Demo Mode renders a fully separate, self-contained panel
  // (DemoModePanel) fed by scripted input — it never touches this state
  // machine, so switching modes can never leave live recognition state
  // corrupted or Demo Mode confused with something real.
  const [appMode, setAppMode] = useState<"live" | "demo">(initialAppMode);
  const [fps, setFps] = useState(0);
  const [sessionActive, setSessionActive] = useState(false);
  const [sentenceCompletion, setSentenceCompletion] = useState("");
  const [completeRejectedForText, setCompleteRejectedForText] = useState("");
  const [isCompletingSentence, setIsCompletingSentence] = useState(false);
  const [isAutoPolishing, setIsAutoPolishing] = useState(false);
  const [acceptedPolishedText, setAcceptedPolishedText] = useState("");
  const [recognitionMode, setRecognitionMode] = useState<RecognitionMode>("spelling");
  // ── optional DETR Enhanced Gesture Engine ─────────────────────────
  // All policy (visibility, consent-before-enable, teardown rules) lives
  // in lib/detrEngine.ts; this component only dispatches events and runs
  // the capture loop. DETR is NEVER the default: reaching "enabled"
  // requires an available backend AND the user explicitly confirming the
  // privacy notice, every session.
  const [detrUi, dispatchDetr] = useReducer(detrReducer, { phase: "checking" as const });
  const [detrCapability, setDetrCapability] = useState<DetrCapability | null>(null);
  const [detrDetections, setDetrDetections] = useState<DetrDetection[]>([]);
  const [detrPrediction, setDetrPrediction] = useState<{
    label: string;
    confidence: number;
    frameId: number;
  } | null>(null);
  // DETR frame ids live in their own high range so they can never collide
  // with WebSocket frame ids inside useWordBuilder's equality guard.
  const detrFrameIdRef = useRef(1_000_000_000);
  const captureFrameRef = useRef<(() => Promise<Blob | null>) | null>(null);
  const detrBusyRef = useRef(false);
  const detrFailuresRef = useRef(0);
  const detrActive =
    detrUi.phase === "enabled" && recognitionMode === "gesture" && appMode === "live";
  const detrEvaluatedWords = useMemo(
    () => evaluatedGestureWords(detrCapability),
    [detrCapability],
  );
  const detrConfidenceLabel = useMemo(
    () => recommendedConfidenceLabel(detrCapability),
    [detrCapability],
  );

  useEffect(() => {
    let cancelled = false;
    void fetchDetrCapability().then((capability) => {
      if (!cancelled) {
        setDetrCapability(capability);
        dispatchDetr({ type: "capability", capability });
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Switching back to Spelling Mode disables the DETR path; switching to
  // Demo Mode tears down live inference (the reducer collapses "enabled"
  // and any pending consent back to "available").
  useEffect(() => {
    dispatchDetr({ type: "context-changed", recognitionMode, appMode });
    if (shouldDeactivateDetr(recognitionMode, appMode)) {
      setDetrDetections([]);
      setDetrPrediction(null);
    }
  }, [recognitionMode, appMode]);

  useEffect(() => {
    if (!detrActive) {
      return;
    }
    const interval = window.setInterval(() => {
      if (detrBusyRef.current) {
        return;
      }
      const capture = captureFrameRef.current;
      if (!capture) {
        return;
      }
      detrBusyRef.current = true;
      void (async () => {
        try {
          const blob = await capture();
          if (!blob) {
            return;
          }
          // Only evaluation-passed gestures exist product-side: the model's
          // head includes untrained experimental classes it could emit
          // spuriously, so they're dropped before touching any state.
          const detections = filterShippedDetections(await postDetrFrame(blob));
          detrFailuresRef.current = 0;
          setDetrDetections(detections);
          const top = toGesturePrediction(detections);
          const nextFrameId = ++detrFrameIdRef.current;
          // An empty label with a fresh frame id means "no gesture this
          // frame" -- useWordBuilder resets holds exactly as it does when
          // a hand leaves the landmark pipeline's view.
          setDetrPrediction(
            top
              ? { ...top, frameId: nextFrameId }
              : { label: "", confidence: 0, frameId: nextFrameId },
          );
        } catch (error) {
          detrFailuresRef.current += 1;
          if (detrFailuresRef.current >= 3) {
            const capability = {
              engine: "detr",
              available: false,
              reason: error instanceof Error ? error.message : "DETR unavailable",
              evaluation: null,
            };
            dispatchDetr({
              type: "capability",
              capability,
            });
            setDetrCapability(capability);
            setDetrDetections([]);
            setDetrPrediction(null);
          }
        } finally {
          detrBusyRef.current = false;
        }
      })();
    }, 350);
    return () => window.clearInterval(interval);
  }, [detrActive]);

  // Collapsed by default: these are secondary reference panels, not the
  // primary focus of the right panel (see the visual-hierarchy redesign).
  const [isGestureSheetOpen, setIsGestureSheetOpen] = useState(false);
  const [isQuickPhrasesOpen, setIsQuickPhrasesOpen] = useState(false);
  // Floating "Ready to polish?" nudge: shown once a sentence has 4+ words
  // and the user hasn't added a new word in 4 seconds. nudgeDismissedForSentence
  // makes "Not yet" stick for the rest of THIS sentence, not just this instant.
  const [showPolishNudge, setShowPolishNudge] = useState(false);
  const [nudgeDismissedForSentence, setNudgeDismissedForSentence] = useState(false);
  const lastWordTimeRef = useRef(Date.now());
  // Purely presentational: briefly shows "✓ Done" on the Polish button
  // right after a polish completes, then reverts to the normal enabled
  // state. Doesn't touch polish/session logic.
  const [justPolished, setJustPolished] = useState(false);
  const [liveTutorialOpen, setLiveTutorialOpen] = useState(false);
  const [liveTutorialStep, setLiveTutorialStep] = useState<LiveTutorialStep>(1);
  const sentenceContainerRef = useRef<HTMLDivElement | null>(null);
  const lastAutoPolishedRef = useRef("");
  const wasConnectedRef = useRef(false);
  const hasConnectedOnceRef = useRef(false);
  const sessionStartRef = useRef<number | null>(null);
  const {
    hands,
    handCount,
    activeHand,
    inferenceMs,
    frameId,
    totalFrames,
    wsLatencyMs,
    isConnected,
    worker,
  } = useHandFlowPipeline(recognitionMode);
  // Fingerspelling and the gesture set are both single-hand ASL conventions
  // (see model/gesture_rules.py) -- there is one confirmed-output stream,
  // not two parallel ones, so useWordBuilder below is fed only the hand the
  // backend picked as "active" (highest current-frame confidence, with
  // hysteresis -- see _pick_active_hand in routers/translate.py). The other
  // hand's live state is still available via `hands` for display, just not
  // wired into confirmation logic.
  const activeHandState = activeHand ? hands[activeHand] : undefined;
  const prediction = activeHandState?.prediction ?? "";
  const confidence = activeHandState?.confidence ?? 0;
  const predictionType = activeHandState?.predictionType ?? "none";
  const gestureWarning = activeHandState?.gestureWarning ?? null;
  const sessionAccuracy = activeHandState?.sessionAccuracy ?? null;
  // DETR fusion point: while the Enhanced Gesture Engine is active, its
  // mapped predictions replace the WebSocket gesture stream as
  // useWordBuilder's input -- the SAME GestureStabilizer hold/cooldown
  // smoothing and word/sentence flow, never a direct sentenceBuilder
  // insertion. Spelling Mode is structurally untouched: detrActive
  // requires recognitionMode === "gesture".
  const effectivePrediction = detrActive ? detrPrediction?.label ?? "" : prediction;
  const effectiveConfidence = detrActive ? detrPrediction?.confidence ?? 0 : confidence;
  const effectiveFrameId = detrActive ? detrPrediction?.frameId ?? 0 : frameId;
  const effectivePredictionType = detrActive ? ("word" as const) : predictionType;
  const {
    currentLetter,
    holdProgress,
    letterConfidence,
    letterFlash,
    currentWord,
    sentenceTokens,
    fullText,
    sentenceFull,
    averageConfidence,
    lastConfirmedLetter,
    suggestions,
    suggestionSource,
    gestureFlashWord,
    gestureCooldownWord,
    speedMode,
    autocorrect,
    clearAll,
    clearCurrentWord,
    undo,
    addCurrentWordToSentence,
    loadText,
    acceptSuggestion,
    addQuickPhrase,
    toggleSpeedMode,
    acceptAutocorrect,
  } = useWordBuilder(
    effectivePrediction,
    effectiveConfidence,
    effectiveFrameId,
    effectivePredictionType,
    recognitionMode,
    {
      engine: detrActive
        ? "detr"
        : effectivePredictionType === "word"
          ? "rule_gesture"
          : "landmark",
      appMode,
      detrEnabled: detrUi.phase === "enabled",
      // The backend reported DETR available (which requires both server
      // flags) whenever the UI state is past "unavailable"/"checking".
      frameInferenceEnabled:
        detrUi.phase === "available" ||
        detrUi.phase === "consent" ||
        detrUi.phase === "enabled",
    },
  );

  const { providerLabel, modelLabel } = useMemo(
    () => getProviderDisplay(aiProviderConfig),
    [aiProviderConfig],
  );
  const isGestureCooldown =
    recognitionMode === "gesture" && Boolean(gestureCooldownWord) && !gestureFlashWord;
  const isLetterConfirmed = recognitionMode === "spelling" && Boolean(letterFlash);
  const hasDetectedPrediction = Boolean(prediction) && predictionType !== "none";
  const isActiveHolding =
    Boolean(currentLetter) || Boolean(gestureFlashWord) || Boolean(letterFlash);
  const isLowConfidenceHold =
    hasDetectedPrediction && !isActiveHolding && !isGestureCooldown;
  const isNoHandHold = !hasDetectedPrediction && !isActiveHolding && !isGestureCooldown;
  // Zone 1's "Confirmed" visual state (see the right-panel redesign):
  // collapses the gesture-flash and letter-flash cases into one shared
  // green-flash display, matching the "3 states only" spec.
  const isGestureFlashOrConfirmed = Boolean(gestureFlashWord) || isLetterConfirmed;
  const letterCount = useMemo(
    () => `${fullText}${currentWord}`.replace(/\s/g, "").length,
    [currentWord, fullText],
  );
  const polishInputText = useMemo(
    () =>
      sentenceTokens
        .map((token) =>
          token.source === "gesture" ? `🤟 ${token.text}` : token.text,
        )
        .join(" "),
    [sentenceTokens],
  );
  const wordCount = useMemo(() => {
    const count = fullText ? fullText.split(/\s+/).filter(Boolean).length : 0;
    return currentWord ? count + 1 : count;
  }, [currentWord, fullText]);
  const {
    polish,
    resetPolish,
    polishedText,
    isPolishing,
    error: polishError,
    providerUsed,
    modelUsed,
  } = useAIPolish({
    rawText: polishInputText || fullText,
    providerConfig: aiProviderConfig,
  });
  const displayedSentence = acceptedPolishedText || polishedText || fullText;
  const gestureWordCount = useMemo(
    () =>
      new Set(
        sentenceTokens
          .filter((token) => token.source === "gesture")
          .map((token) => token.text.toUpperCase()),
      ).size,
    [sentenceTokens],
  );
  const hasSpelledWord = useMemo(
    () => sentenceTokens.some((token) => token.source === "spelled"),
    [sentenceTokens],
  );
  const savedSessionMode = useMemo<"spelling" | "gesture" | "mixed" | "demo">(() => {
    if (appMode === "demo") {
      return "demo";
    }

    const hasGestureWord = sentenceTokens.some((token) => token.source === "gesture");

    if (hasSpelledWord && hasGestureWord) {
      return "mixed";
    }

    if (hasGestureWord) {
      return "gesture";
    }

    return "spelling";
  }, [appMode, hasSpelledWord, sentenceTokens]);
  const normalizedRawSentence = fullText.trim().toLowerCase().replace(/\s+/g, " ");
  const normalizedCompletion = sentenceCompletion.trim().toLowerCase().replace(/\s+/g, " ");
  const canCompleteSentence =
    sentenceTokens.length >= 4 &&
    (hasSpelledWord || gestureWordCount >= 2) &&
    !polishedText &&
    !acceptedPolishedText &&
    completeRejectedForText !== fullText;
  const hasUsefulCompletion =
    Boolean(sentenceCompletion) && normalizedCompletion !== normalizedRawSentence;
  const showCompleteControl = canCompleteSentence || hasUsefulCompletion;
  const sentenceConfidenceLabel =
    sentenceTokens.length === 0
      ? ""
      : averageConfidence < 0.82
        ? "⚠️ Low confidence"
        : averageConfidence > 0.88
          ? "✓ High confidence"
          : "Confidence OK";
  const copyText = async () => {
    const textToCopy = displayedSentence || fullText;

    if (!textToCopy.trim()) {
      toast("Nothing to copy yet");
      return;
    }

    try {
      await navigator.clipboard.writeText(textToCopy);
      toast("Copied!");
    } catch {
      // Clipboard access can be denied or unavailable (insecure context,
      // browser permission policy, etc.) — without this catch, the
      // rejected promise from an onClick handler is unhandled and surfaces
      // as a console error, and the user gets no feedback either way.
      toast("Couldn't copy — try selecting and copying the text manually");
    }
  };

  const startLiveTutorial = useCallback(() => {
    setLiveTutorialStep(1);
    setLiveTutorialOpen(true);
  }, []);

  const completeLiveTutorial = useCallback(() => {
    window.sessionStorage.setItem(LIVE_TUTORIAL_SESSION_KEY, "true");
    setLiveTutorialOpen(false);
    toast("You're ready. Sign naturally and build real sentences.");
  }, []);

  const dismissLiveTutorial = useCallback(() => {
    window.sessionStorage.setItem(LIVE_TUTORIAL_SESSION_KEY, "true");
    setLiveTutorialOpen(false);
  }, []);

  const handleProviderChange = useCallback((config: AIProviderConfig) => {
    setAiProviderConfig(config);
  }, []);

  // HandTracker submits frames directly to the worker now (see
  // useHandFlowPipeline/handFlowPipeline.worker.ts) -- this only needs to
  // watch the resulting hand count to flip the one-way "a hand was
  // detected at least once" session flag.
  useEffect(() => {
    if (handCount > 0) {
      setSessionActive(true);
    }
  }, [handCount]);

  useEffect(() => {
    warnIfMisconfigured();
  }, []);

  useEffect(() => {
    setSentenceCompletion("");
    setCompleteRejectedForText("");
    setAcceptedPolishedText("");
  }, [fullText]);

  useEffect(() => {
    if (sessionActive && sessionStartRef.current === null) {
      sessionStartRef.current = Date.now();
    }
  }, [sessionActive]);

  useEffect(() => {
    // This walkthrough is Live-Mode-specific ("Switch to Gesture Mode",
    // hold-a-letter instructions) -- must not pop up over Demo Mode when a
    // page (e.g. /demo) mounts TranslateExperience with initialAppMode="demo".
    // Reads appMode's mount-time value deliberately (empty dep array): this
    // is a once-per-session first-visit check, not something that should
    // re-fire on every live/demo toggle.
    if (initialAppMode === "live" && window.sessionStorage.getItem(LIVE_TUTORIAL_SESSION_KEY) !== "true") {
      setLiveTutorialOpen(true);
      setLiveTutorialStep(1);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Surface WebSocket connection loss/recovery as a toast — the footer dot
  // alone is easy to miss while actively signing. The pipeline worker
  // already reconnects with backoff on its own; this only reports the
  // transition, not the reconnect attempts themselves.
  useEffect(() => {
    if (isConnected) {
      if (hasConnectedOnceRef.current && !wasConnectedRef.current) {
        toast("Reconnected to HANDFLOW");
      }
      hasConnectedOnceRef.current = true;
    } else if (hasConnectedOnceRef.current && wasConnectedRef.current) {
      toast("Connection to HANDFLOW lost — reconnecting…");
    }
    wasConnectedRef.current = isConnected;
  }, [isConnected]);

  useEffect(() => {
    if (sentenceContainerRef.current) {
      sentenceContainerRef.current.scrollTo({
        top: sentenceContainerRef.current.scrollHeight,
        behavior: "smooth",
      });
    }
  }, [sentenceTokens.length]);

  const handleClearAll = useCallback(() => {
    clearAll();
    setSentenceCompletion("");
    setCompleteRejectedForText("");
    setShowPolishNudge(false);
    setNudgeDismissedForSentence(false);
    setAcceptedPolishedText("");
    resetPolish();
  }, [clearAll, resetPolish]);

  const handleStartOver = useCallback(() => {
    handleClearAll();
    toast("Ready for a new sentence");
  }, [handleClearAll]);

  const runPolish = useCallback(() => {
    if (!fullText || wordCount < 2 || isPolishing) {
      return;
    }

    setShowPolishNudge(false);
    setAcceptedPolishedText("");
    void polish(polishInputText || fullText);
  }, [fullText, isPolishing, polish, polishInputText, wordCount]);

  const handlePolishNow = useCallback(() => {
    setShowPolishNudge(false);
    runPolish();
  }, [runPolish]);

  const handleNotYet = useCallback(() => {
    setShowPolishNudge(false);
    setNudgeDismissedForSentence(true);
  }, []);

  const acceptPolishedText = useCallback(() => {
    if (!polishedText) {
      return;
    }

    setAcceptedPolishedText(polishedText);
    resetPolish();
    toast("Polished sentence accepted");
  }, [polishedText, resetPolish]);

  const keepOriginalText = useCallback(() => {
    resetPolish();
    toast("Keeping original sentence");
  }, [resetPolish]);

  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        runPolish();
      } else if (event.key === "Escape") {
        resetPolish();
        setAcceptedPolishedText("");
      }
    };

    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [resetPolish, runPolish]);

  // CHANGE 1 — Smart Polish nudge: mark "now" every time a new word is
  // added (this is the "touched the sentence" signal), then poll until 4
  // real seconds have passed since that mark with no further word added.
  useEffect(() => {
    lastWordTimeRef.current = Date.now();
  }, [sentenceTokens.length]);

  useEffect(() => {
    if (nudgeDismissedForSentence || polishedText || acceptedPolishedText) {
      setShowPolishNudge(false);
      return;
    }

    const interval = window.setInterval(() => {
      setShowPolishNudge(
        shouldShowPolishNudge({
          wordCount: sentenceTokens.length,
          msSinceLastWord: Date.now() - lastWordTimeRef.current,
          dismissedForSentence: nudgeDismissedForSentence,
          hasPolishResult: Boolean(polishedText || acceptedPolishedText),
        }),
      );
    }, 500);

    return () => window.clearInterval(interval);
  }, [sentenceTokens.length, nudgeDismissedForSentence, polishedText, acceptedPolishedText]);

  useEffect(() => {
    if (!polishedText || isPolishing) {
      return;
    }

    setJustPolished(true);
    const timeout = window.setTimeout(() => setJustPolished(false), 2000);
    return () => window.clearTimeout(timeout);
  }, [polishedText, isPolishing]);

  useEffect(() => {
    if (
      !sentenceFull ||
      !fullText ||
      isAutoPolishing ||
      lastAutoPolishedRef.current === fullText
    ) {
      return;
    }

    lastAutoPolishedRef.current = fullText;
    setIsAutoPolishing(true);

    void polish(polishInputText || fullText).finally(() => {
      toast("Sentence full — polished and starting a new sentence");
      clearAll();
      setShowPolishNudge(false);
      setNudgeDismissedForSentence(false);
      setIsAutoPolishing(false);
    });
  }, [clearAll, fullText, isAutoPolishing, polish, polishInputText, sentenceFull]);

  const requestSentenceCompletion = async () => {
    if (!canCompleteSentence || isCompletingSentence) {
      return;
    }

    setIsCompletingSentence(true);

    try {
      const response = await fetch(`${API_URL}/api/sentence/complete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          partial_sentence: sentenceTokens.map((token) => token.text),
          word_sources: sentenceTokens.map((token) => token.source),
          context_hint: fullText.includes("WHAT") ? "question" : undefined,
        }),
      });
      const data = (await response.json()) as {
        makes_sense?: boolean;
        interpretation?: string | null;
        reason?: string;
      };

      const interpretation = data.interpretation?.trim() ?? "";
      const normalizedInterpretation = interpretation.toLowerCase().replace(/\s+/g, " ");

      if (
        data.makes_sense &&
        interpretation &&
        normalizedInterpretation !== normalizedRawSentence
      ) {
        setSentenceCompletion(interpretation);
        setCompleteRejectedForText("");
      } else {
        setSentenceCompletion("");
        setCompleteRejectedForText(fullText);
      }
    } catch {
      setSentenceCompletion("");
      setCompleteRejectedForText(fullText);
      toast("Sentence completion failed");
    } finally {
      setIsCompletingSentence(false);
    }
  };

  const acceptSentenceCompletion = () => {
    if (!sentenceCompletion) {
      return;
    }

    setAcceptedPolishedText(sentenceCompletion);
    setSentenceCompletion("");
  };

  // Announces discrete recognition events (a letter or gesture actually
  // confirmed) to screen readers. Deliberately NOT wired to the
  // continuously-changing candidate/hold-progress state — announcing every
  // in-progress guess several times a second would be unusable noise. Only
  // confirmed, meaningful state changes are spoken, matching the visual
  // "flash" language already used for the same events.
  const liveAnnouncement =
    appMode !== "live"
      ? ""
      : gestureFlashWord
        ? `${gestureFlashWord} confirmed`
        : letterFlash
          ? `Letter ${letterFlash} confirmed`
          : "";

  return (
    <main className="handflow-artboard flex min-h-screen flex-col px-3 py-3 text-[#F9FAFB] md:px-6 md:py-5">
      <Toaster theme="dark" position="bottom-center" />
      <div aria-live="polite" role="status" className="sr-only">
        {liveAnnouncement}
      </div>
      <LiveTutorial
        isOpen={liveTutorialOpen}
        step={liveTutorialStep}
        recognitionMode={recognitionMode}
        gestureFlashWord={gestureFlashWord}
        currentLetter={currentLetter}
        currentWord={currentWord}
        holdProgress={holdProgress}
        onStepChange={setLiveTutorialStep}
        onComplete={completeLiveTutorial}
        onDismiss={dismissLiveTutorial}
      />
      <div className="mx-auto flex min-h-[calc(100vh-1.5rem)] w-full max-w-7xl flex-col overflow-hidden rounded-[30px] border border-[#262626] bg-[#090909]/96 shadow-2xl shadow-black/50 md:min-h-[calc(100vh-2.5rem)]">
        {banner && <div className="border-b border-[#1a1a1a] p-3">{banner}</div>}

        <header className="flex items-center justify-between gap-3 border-b border-[#1a1a1a] bg-[#090909]/92 px-4 py-3 md:px-5">
          <div className="flex min-w-0 flex-1 items-center gap-3">
            <div
              aria-hidden="true"
              className="grid h-9 w-9 shrink-0 place-items-center rounded-[7px] text-sm font-black text-white"
              style={{
                backgroundImage:
                  "radial-gradient(circle at 3px 3px, rgba(255,255,255,0.5) 1px, transparent 1.4px), linear-gradient(135deg, #ff7a3d, #d44df0 55%, #3b82f6)",
                backgroundSize: "6px 6px, cover",
              }}
            >
              H
            </div>{" "}
            <h1
              className="shrink-0 bg-clip-text text-2xl font-extrabold tracking-tight text-transparent"
              style={{
                backgroundImage: "linear-gradient(90deg, #ff7a3d, #d44df0 45%, #7cc4d8 82%, #3b82f6)",
              }}
            >
              HANDFLOW
            </h1>
            <span className="hidden shrink-0 font-mono text-[9px] uppercase tracking-[0.16em] text-[#7cc4d8] sm:inline">
              {"// Live Terminal"}
            </span>
            {/* dossier data-strip marquee */}
            <div className="ml-2 hidden min-w-0 flex-1 overflow-hidden lg:block">
              <div className="labs-marquee-track">
                {Array.from({ length: 2 }).map((_, copy) => (
                  <span key={copy} className="flex shrink-0">
                    {MARQUEE_ITEMS.map((item) => (
                      <span
                        key={item}
                        className="px-4 font-mono text-[9px] uppercase tracking-[0.14em] text-[#7cc4d8]"
                      >
                        {item} <span className="text-[#5a6b78]">|</span>
                      </span>
                    ))}
                  </span>
                ))}
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              data-testid="mode-toggle"
              onClick={() =>
                setRecognitionMode((current) =>
                  current === "spelling" ? "gesture" : "spelling",
                )
              }
              className={`inline-flex h-11 items-center gap-2 rounded border px-3 text-sm font-medium transition ${
                recognitionMode === "gesture"
                  ? "border-[#3B82F6]/60 bg-[#3B82F6]/18 text-blue-100 shadow-[0_0_18px_rgba(59,130,246,0.22)]"
                  : "border-[#262626] bg-[#141414] text-[#F9FAFB] hover:border-white/35"
              }`}
              title={
                recognitionMode === "gesture"
                  ? "Gesture Mode: hold a whole-word sign briefly to confirm it"
                  : "Spelling Mode: spell words letter by letter, hold each letter briefly to confirm it"
              }
              aria-label={
                recognitionMode === "gesture"
                  ? "Currently in Gesture Mode. Activate to switch to Spelling Mode."
                  : "Currently in Spelling Mode. Activate to switch to Gesture Mode."
              }
            >
              {recognitionMode === "gesture" ? (
                <Hand className="h-4 w-4" aria-hidden="true" />
              ) : (
                <PenLine className="h-4 w-4" aria-hidden="true" />
              )}
              <span className="hidden lg:inline">
                {recognitionMode === "gesture" ? "Gesture" : "Spelling"}
              </span>
            </button>
            <AISettings onProviderChange={handleProviderChange} />
            {historyUserId && (
              <HistoryDrawer userId={historyUserId} onLoadSession={loadText} />
            )}
            <HeaderMoreMenu>
              <button
                type="button"
                onClick={startLiveTutorial}
                className={HEADER_MORE_MENU_ITEM_CLASS}
                title="Interactive onboarding walkthrough — not Demo Mode"
              >
                <Play className="h-4 w-4" aria-hidden="true" />
                <span>Tutorial</span>
              </button>
              <DictionaryPanel buttonClassName={HEADER_MORE_MENU_ITEM_CLASS} />
              <ASLReference
                currentLetter={currentLetter}
                buttonClassName={HEADER_MORE_MENU_ITEM_CLASS}
              />
              <HowItWorksModal buttonClassName={HEADER_MORE_MENU_ITEM_CLASS} />
              <button
                type="button"
                onClick={toggleSpeedMode}
                className={HEADER_MORE_MENU_ITEM_CLASS}
                title="Speed Mode: shorter hold time per letter, for faster (less careful) spelling"
              >
                <Zap className={`h-4 w-4 ${speedMode ? "text-[#EAB308]" : ""}`} aria-hidden="true" />
                <span>{speedMode ? "Speed Mode: On" : "Speed Mode: Off"}</span>
              </button>
              <MetricsPanel
                inferenceMs={inferenceMs}
                wsLatencyMs={wsLatencyMs}
                fps={fps}
                totalFrames={totalFrames}
                letterCount={letterCount}
                wordCount={wordCount}
                sessionActive={sessionActive}
                provider={providerLabel}
                model={modelLabel}
                buttonClassName={HEADER_MORE_MENU_ITEM_CLASS}
              />
              <Link href="/privacy" className={HEADER_MORE_MENU_ITEM_CLASS}>
                <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                <span>Privacy</span>
              </Link>
            </HeaderMoreMenu>
            {headerActions}
          </div>
        </header>

        <div className="flex flex-wrap items-center justify-center gap-3 border-b border-[#1a1a1a] bg-[#090909] px-4 py-2.5 md:px-5">
          <div
            className="inline-flex items-center rounded-full border border-[#262626] bg-[#141414] p-1"
            role="group"
            aria-label="Live Mode or Demo Mode"
          >
            <button
              type="button"
              onClick={() => setAppMode("live")}
              className={`inline-flex h-9 items-center gap-2 rounded-full px-4 text-sm font-semibold transition ${
                appMode === "live"
                  ? "bg-[#3B82F6] text-white shadow-[0_0_16px_rgba(59,130,246,0.3)]"
                  : "text-white/55 hover:text-white"
              }`}
              aria-pressed={appMode === "live"}
            >
              <Video className="h-4 w-4" aria-hidden="true" />
              Live Mode
            </button>
            <button
              type="button"
              onClick={() => setAppMode("demo")}
              className={`inline-flex h-9 items-center gap-2 rounded-full px-4 text-sm font-semibold transition ${
                appMode === "demo"
                  ? "bg-[#A855F7] text-white shadow-[0_0_16px_rgba(168,85,247,0.32)]"
                  : "text-white/55 hover:text-white"
              }`}
              aria-pressed={appMode === "demo"}
            >
              <Clapperboard className="h-4 w-4" aria-hidden="true" />
              Demo Mode
            </button>
          </div>
          {appMode === "demo" && (
            <span className="rounded-full border border-[#A855F7]/40 bg-[#A855F7]/10 px-3 py-1 text-xs font-semibold text-purple-200">
              🎬 SIMULATED INPUT — not live camera recognition
            </span>
          )}
          {appMode === "live" && (
            <span
              className="rounded-full border border-[#262626] bg-[#141414] px-3 py-1 font-mono text-[10px] uppercase tracking-[0.14em] text-[#7cc4d8]"
              title="Which recognition engine is currently producing predictions"
            >
              {activeEngineBadge(recognitionMode, detrActive)}
            </span>
          )}
          {isDetrOptionVisible(recognitionMode, appMode) &&
            detrUi.phase !== "checking" &&
            (detrUi.phase === "unavailable" ? (
              <span
                className="cursor-not-allowed rounded-full border border-[#262626] bg-[#141414] px-3 py-1 text-xs font-semibold text-white/35"
                title={detrUi.reason}
              >
                {DETR_OPTION_LABEL} — unavailable
              </span>
            ) : (
              <button
                type="button"
                onClick={() => {
                  if (detrUi.phase === "enabled") {
                    dispatchDetr({ type: "disable" });
                    setDetrDetections([]);
                    setDetrPrediction(null);
                  } else {
                    dispatchDetr({ type: "request-enable" });
                  }
                }}
                aria-pressed={detrUi.phase === "enabled"}
                className={`rounded-full border px-3 py-1 text-xs font-semibold transition ${
                  detrUi.phase === "enabled"
                    ? "border-[#22C55E]/50 bg-[#22C55E]/15 text-[#86efac]"
                    : "border-[#262626] bg-[#141414] text-white/70 hover:text-white"
                }`}
              >
                {DETR_OPTION_LABEL}
                {detrUi.phase === "enabled" ? ": On" : ""}
              </button>
            ))}
          {detrUi.phase === "consent" && (
            <div className="w-full max-w-xl rounded-2xl border border-[#3B82F6]/35 bg-[#0d1420] px-4 py-3 text-sm text-white/85">
              <p className="font-semibold text-white">{DETR_OPTION_LABEL}</p>
              <p className="mt-1 text-white/75">{DETR_PRIVACY_NOTICE}</p>
              <p className="mt-1 text-xs text-white/55">
                Evaluated gestures:{" "}
                {detrEvaluatedWords.map(
                  (word) => word.charAt(0) + word.slice(1).toLowerCase(),
                ).join(" · ")}{" "}
                · {MODEL_CONFIDENCE_LABEL}: {detrConfidenceLabel}. Experimental signs are hidden
                until they pass evaluation.
              </p>
              <div className="mt-3 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => dispatchDetr({ type: "confirm-enable" })}
                  className="rounded-full bg-[#3B82F6] px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-[#2563EB]"
                >
                  {DETR_ENABLE_BUTTON_LABEL}
                </button>
                <button
                  type="button"
                  onClick={() => dispatchDetr({ type: "cancel-consent" })}
                  className="rounded-full border border-[#262626] px-4 py-1.5 text-xs font-semibold text-white/60 transition hover:text-white"
                >
                  Not now
                </button>
              </div>
            </div>
          )}
        </div>

        {appMode === "demo" && (
          <DemoModePanel providerConfig={aiProviderConfig} />
        )}

        {appMode === "live" && (
        <section className="grid flex-1 gap-4 p-4 md:grid-cols-[minmax(0,1.12fr)_minmax(360px,0.88fr)] md:p-5">
          <div className="flex flex-col gap-3">
          <SignalQuality
            recognitionMode={recognitionMode}
            sessionAccuracy={sessionAccuracy}
            totalFrames={totalFrames}
            handCount={handCount}
          />
          <div className="relative overflow-hidden rounded-[30px] border border-[#262626] bg-[#141414] shadow-2xl shadow-black/35">
            <span className="pointer-events-none absolute left-3 top-3 z-10 font-mono text-[9px] uppercase tracking-[0.16em] text-[#7cc4d8]">
              {"Feed // 01"}
            </span>
            <HandTracker
              worker={worker}
              onFps={setFps}
              isActive
              detrBoxes={detrActive ? detrDetections : undefined}
              captureFrameRef={captureFrameRef}
            />
            <div className="pointer-events-none absolute bottom-3 left-3 flex items-center gap-2 rounded-full border border-white/10 bg-black/70 px-3 py-1.5 font-mono text-xs text-[#F9FAFB] backdrop-blur">
              FPS: {fps.toFixed(0)}
              <span
                className={`h-2 w-2 rounded-full ${isConnected ? "bg-[#22C55E]" : "bg-[#EF4444]"}`}
                aria-hidden="true"
              />
            </div>
            {!isConnected && sessionActive && (
              <div className="pointer-events-none absolute inset-x-3 top-14 flex items-center gap-2 rounded-2xl border border-[#EF4444]/40 bg-[#EF4444]/15 px-3 py-2 text-xs font-semibold text-red-100 backdrop-blur">
                <span className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-[#EF4444]" aria-hidden="true" />
                Lost connection to HANDFLOW — signs won&apos;t be recognized until it reconnects.
              </div>
            )}
          </div>
          </div>

          <div className="flex h-full flex-col p-4" style={{ display: "flex", flexDirection: "column" }}>
            {/* ZONE 1 — mode + detection, compact, fixed 64px, no ring, no large text */}
            <section className="handflow-surface relative flex h-16 shrink-0 items-center justify-between rounded-[14px] px-3">
              {recognitionMode === "spelling" && (
                <GestureWarningTooltip
                  gestureWarning={gestureWarning}
                  onSwitchToGestureMode={() => setRecognitionMode("gesture")}
                />
              )}
              <span
                className={`inline-flex h-6 shrink-0 items-center rounded-full border px-2 text-xs font-semibold ${
                  recognitionMode === "gesture"
                    ? "border-[#EAB308]/35 bg-[#EAB308]/10 text-yellow-100"
                    : "border-[#3B82F6]/35 bg-[#3B82F6]/10 text-blue-100"
                }`}
              >
                {recognitionMode === "gesture" ? "🤟 Gesture" : "✍️ Spelling"}
              </span>

              {isNoHandHold ? (
                <div className="flex min-w-0 items-center gap-1.5 text-[#777777]">
                  <Hand className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="truncate text-xs font-medium">
                    {/* A hand can be camera-visible (handCount > 0) but still
                        have nothing confirmable from the active stream yet
                        (mid-transition, ambiguous shape) -- "No hand" would
                        be actively wrong to show in that case. */}
                    {handCount === 0 ? "No hand" : "No clear sign"}
                  </span>
                </div>
              ) : isGestureFlashOrConfirmed ? (
                <div className="min-w-0 truncate text-sm font-semibold text-[#22C55E]">
                  {gestureFlashWord ? `${gestureFlashWord} ✓` : `${letterFlash} ✓`}
                </div>
              ) : (
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="truncate text-sm font-semibold text-[#F9FAFB]">
                    {isGestureCooldown
                      ? gestureCooldownWord.toLowerCase()
                      : currentLetter || prediction || "—"}
                  </span>
                  {handCount === 2 && activeHand && (
                    <span
                      className="shrink-0 rounded border border-[#262626] px-1 font-mono text-[9px] uppercase text-[#7cc4d8]"
                      title={`Driving output: ${activeHand} hand`}
                    >
                      {activeHand === "Left" ? "L" : "R"}
                    </span>
                  )}
                  <span className="shrink-0 text-xs text-[#777777]">
                    {isGestureCooldown
                      ? "recharging..."
                      : isLowConfidenceHold
                        ? "low confidence"
                        : `${Math.round((currentLetter ? letterConfidence : confidence) * 100)}%`}
                  </span>
                </div>
              )}
            </section>

            <div className="h-3 shrink-0" aria-hidden="true" />

            {/* ZONE 2 — sentence, dominant, fills remaining space */}
            <section
              data-testid="sentence-box"
              className={`relative flex flex-1 min-h-0 flex-col rounded-[20px] border p-3 transition-colors ${
                fullText || currentWord ? "border-[#1E3A5F]" : "border-[#1A1A1A]"
              }`}
            >
              <div className="flex shrink-0 items-center justify-between gap-2">
                {showCompleteControl ? (
                  <div className="group relative">
                    <button
                      type="button"
                      onClick={requestSentenceCompletion}
                      disabled={isCompletingSentence || !canCompleteSentence}
                      className="grid h-6 w-6 place-items-center rounded-full border border-[#262626] bg-[#141414] text-xs transition hover:border-[#EAB308]/40 disabled:cursor-default disabled:opacity-70"
                      aria-label="Sentence interpretation"
                    >
                      {isCompletingSentence ? (
                        <Loader2 className="h-3 w-3 animate-spin text-[#EAB308]" />
                      ) : (
                        "💡"
                      )}
                    </button>
                    <div className="pointer-events-none absolute left-0 top-8 z-30 w-72 rounded-[18px] border border-[#3B82F6]/40 bg-[#111111] p-3 text-left text-xs text-white opacity-0 shadow-2xl shadow-black/45 transition group-hover:pointer-events-auto group-hover:opacity-100">
                      {hasUsefulCompletion ? (
                        <div className="space-y-3">
                          <p className="leading-5 text-white/80">{sentenceCompletion}</p>
                          <button
                            type="button"
                            onClick={acceptSentenceCompletion}
                            className="rounded-full bg-[#3B82F6] px-3 py-1.5 text-xs font-semibold text-white"
                          >
                            Use interpretation
                          </button>
                        </div>
                      ) : (
                        <p className="text-white/65">Click to check whether this sentence can be interpreted.</p>
                      )}
                    </div>
                  </div>
                ) : (
                  <span className="font-mono text-[9px] uppercase tracking-[0.16em] text-[#7cc4d8]">
                    {"Output // 02"}
                  </span>
                )}
                <p className="font-mono text-[10px] text-[#777777]">
                  {wordCount}w · {letterCount}l
                </p>
              </div>

              {sentenceFull && (
                <div className="mt-2 inline-flex shrink-0 rounded-full border border-[#EAB308]/30 bg-[#EAB308]/10 px-2.5 py-0.5 text-[10px] font-semibold text-yellow-100">
                  sentence full {isAutoPolishing ? "— polishing..." : "— starting next"}
                </div>
              )}

              <div className="mt-2 min-h-0 flex-1 overflow-y-auto rounded-[16px] bg-[#090909] p-4 text-lg leading-8 text-[#F9FAFB]">
                {polishedText && !acceptedPolishedText ? (
                  // CHANGE 2 — polish result replaces the sentence box entirely,
                  // instead of showing dimmed chips + a card underneath.
                  <div data-testid="polish-result" className="polish-fade-in flex h-full flex-col justify-center gap-4">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-white/35">
                        ── Raw (ASL order) ──
                      </p>
                      <p className="mt-1.5 text-sm text-white/40 line-through decoration-white/25">
                        {fullText}
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-blue-300">
                        ── Polished ──
                      </p>
                      <p className="mt-1.5 text-xl leading-8 text-white">{polishedText}</p>
                      {providerUsed && (
                        <p className="mt-1 text-right text-xs text-white/40">via {providerUsed}</p>
                      )}
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={acceptPolishedText}
                        className="h-10 flex-1 rounded-full bg-[#22C55E] text-sm font-semibold text-black transition hover:bg-[#37d46d]"
                      >
                        ✓ Keep this
                      </button>
                      <button
                        type="button"
                        onClick={keepOriginalText}
                        className="h-10 flex-1 rounded-full border border-white/10 bg-[#141414] text-sm font-medium text-white transition hover:bg-[#1c1c1c]"
                      >
                        ↩ Use original
                      </button>
                    </div>
                  </div>
                ) : acceptedPolishedText ? (
                  // Accepted: the chip stream is replaced by a single distinct
                  // "polished" chip, not the per-word chip system.
                  <div className="flex h-full flex-wrap content-start items-start gap-2">
                    <span className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-[#22C55E]/60 bg-[#22C55E]/15 px-4 py-2 text-base font-medium leading-6 text-[#22C55E]">
                      ✓ {acceptedPolishedText}
                    </span>
                  </div>
                ) : sentenceTokens.length > 0 ? (
                  <div className="polish-fade-in">
                    <div
                      ref={sentenceContainerRef}
                      className="max-h-[96px] overflow-y-auto overflow-x-hidden scroll-smooth pr-1 [mask-image:linear-gradient(to_bottom,transparent_0,black_14px,black_100%)]"
                    >
                      <div className="flex flex-wrap items-center gap-1.5 leading-6">
                        <SentenceText tokens={sentenceTokens} />
                        <button
                          type="button"
                          onClick={() => undo()}
                          className="inline-flex h-6 w-6 items-center justify-center rounded-full border border-white/10 bg-[#141414] text-xs text-white/70 transition hover:bg-[#1c1c1c] hover:text-white"
                          title="Undo last word"
                          aria-label="Undo last word"
                        >
                          ↩
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <span className="text-[#999999]">Your sentence builds here</span>
                )}
                {!polishedText && !acceptedPolishedText && autocorrect.corrected && autocorrect.corrected !== fullText && (
                  <div className="mt-4 rounded-[18px] border border-[#0099ff]/20 bg-[#0099ff]/10 p-3 text-sm text-[#cfcfcf]">
                    <p>{autocorrect.corrected}</p>
                    {autocorrect.changes.length > 0 && (
                      <p className="mt-1 text-xs text-[#999999]">
                        {autocorrect.changes.join(", ")}
                      </p>
                    )}
                    <button
                      type="button"
                      onClick={acceptAutocorrect}
                      className="mt-2 rounded-full border border-[#0099ff]/35 px-3 py-1 text-xs text-white"
                    >
                      ✓ Accept
                    </button>
                  </div>
                )}
              </div>

              {sentenceTokens.length > 0 && (
                <span
                  className={`absolute bottom-2 right-2 h-2 w-2 rounded-full ${
                    averageConfidence < 0.82
                      ? "bg-[#EF4444]"
                      : averageConfidence > 0.88
                        ? "bg-[#22C55E]"
                        : "bg-[#EAB308]"
                  }`}
                  title={sentenceConfidenceLabel}
                  aria-hidden="true"
                />
              )}
            </section>

            {/* ZONE 3 — current word being built, single line, not rendered at all when empty */}
            {currentWord && (
              <>
                <div className="h-2 shrink-0" aria-hidden="true" />
                <div className="flex shrink-0 items-center gap-2 font-mono text-sm text-[#666666]">
                  <span className="truncate">
                    Building: {currentWord.split("").join(" ")}
                    <span className="ml-1 animate-pulse text-[#0099ff]">_</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => addCurrentWordToSentence()}
                    className="shrink-0 rounded border border-[#262626] px-1.5 text-[10px] text-white/60 transition hover:text-white"
                    title="Add word to sentence"
                    aria-label="Add word to sentence"
                  >
                    +
                  </button>
                  <button
                    type="button"
                    onClick={clearCurrentWord}
                    className="shrink-0 rounded border border-[#262626] px-1.5 text-[10px] text-white/60 transition hover:text-white"
                    title="Clear current word"
                    aria-label="Clear current word"
                  >
                    ✕
                  </button>
                </div>
                {suggestions.length > 0 && (
                  <div
                    key={`${suggestionSource}-${suggestions.join("-")}`}
                    className="polish-fade-in mt-1.5 flex shrink-0 flex-wrap gap-1.5 transition-opacity duration-200"
                  >
                    {suggestions.map((suggestion) => (
                      <button
                        key={suggestion}
                        type="button"
                        onClick={() => acceptSuggestion(suggestion)}
                        className="rounded-full border border-[#0099ff]/45 bg-[#0099ff]/10 px-2.5 py-1 text-xs font-medium text-white transition hover:bg-[#0099ff]/20"
                      >
                        {suggestion}
                      </button>
                    ))}
                    <span className="rounded-full bg-[#1c1c1c] px-2 py-1 text-[10px] text-[#999999]">
                      {suggestionSource === "ai" ? "smart" : "instant"}
                    </span>
                  </div>
                )}
              </>
            )}

            <div className="h-1 shrink-0" aria-hidden="true" />

            {/* ZONE 4 — hold progress, spelling mode only */}
            {recognitionMode === "spelling" && (
              <div className="h-1 w-full shrink-0 overflow-hidden rounded-full bg-[#1A1A1A]">
                <div
                  className="h-full bg-[#3B82F6] transition-[width] duration-100"
                  style={{ width: `${Math.round(holdProgress * 100)}%` }}
                />
              </div>
            )}

            <div className="mt-auto" aria-hidden="true" />

            {/* CHANGE 1 — floating "Ready to polish?" nudge, once per sentence */}
            {showPolishNudge && !acceptedPolishedText && (
              <div className="polish-fade-in mb-2 shrink-0 rounded-[16px] border border-[#3B82F6]/45 bg-[#111111] p-3 shadow-xl shadow-black/30">
                <p className="text-sm font-semibold text-white">✨ Ready to polish?</p>
                <p className="mt-0.5 text-xs text-white/60">Turn this into natural English</p>
                <div className="mt-2 flex gap-2">
                  <button
                    type="button"
                    onClick={handlePolishNow}
                    className="h-8 flex-1 rounded-full bg-[#3B82F6] text-xs font-semibold text-white transition hover:bg-[#2563EB]"
                  >
                    Polish now
                  </button>
                  <button
                    type="button"
                    onClick={handleNotYet}
                    className="h-8 rounded-full border border-white/15 px-3 text-xs font-medium text-white/70 transition hover:bg-white/5"
                  >
                    Not yet
                  </button>
                </div>
              </div>
            )}

            {/* ZONE 5 — actions, always at bottom */}
            {acceptedPolishedText ? (
              <div className="mt-2 flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={copyText}
                  className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-full bg-[#141414] px-3 text-xs font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
                >
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  Copy
                </button>
                {historyUserId && (
                  <ShareSessionButton
                    rawSentence={fullText}
                    polishedSentence={acceptedPolishedText}
                    providerUsed={providerUsed}
                    modelUsed={modelUsed}
                    modeUsed={savedSessionMode}
                    letterCount={letterCount}
                    wordCount={wordCount}
                    durationSeconds={
                      sessionStartRef.current ? (Date.now() - sessionStartRef.current) / 1000 : 0
                    }
                    averageConfidence={averageConfidence}
                  />
                )}
                <button
                  type="button"
                  onClick={handleStartOver}
                  className="flex h-12 flex-1 items-center justify-center gap-2 rounded-full bg-[#3B82F6] text-sm font-semibold text-white shadow-[0_0_28px_rgba(59,130,246,0.28)] transition hover:bg-[#2563EB]"
                >
                  <RotateCcw className="h-4 w-4" aria-hidden="true" />
                  Sign another sentence
                </button>
              </div>
            ) : (
              <div className="mt-2 flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={() => undo()}
                  disabled={!currentWord && !sentenceTokens.length}
                  className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-full bg-[#141414] px-3 text-xs font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c] disabled:cursor-not-allowed disabled:opacity-45"
                  title="Undo last letter, or last word if nothing is being spelled"
                >
                  <Undo2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Undo
                </button>
                <button
                  type="button"
                  onClick={copyText}
                  className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-full bg-[#141414] px-3 text-xs font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
                >
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  Copy
                </button>
                <button
                  type="button"
                  onClick={handleClearAll}
                  className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-full bg-[#141414] px-3 text-xs font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Clear
                </button>
                {historyUserId && (
                  <SaveSessionButton
                    rawSentence={fullText}
                    polishedSentence={acceptedPolishedText || polishedText || ""}
                    providerUsed={providerUsed}
                    modelUsed={modelUsed}
                    modeUsed={savedSessionMode}
                    letterCount={letterCount}
                    wordCount={wordCount}
                    durationSeconds={
                      sessionStartRef.current ? (Date.now() - sessionStartRef.current) / 1000 : 0
                    }
                    averageConfidence={averageConfidence}
                  />
                )}
                <button
                  type="button"
                  data-testid="run-polish"
                  onClick={runPolish}
                  disabled={isPolishing || wordCount < 2}
                  className={`flex h-12 flex-1 items-center justify-center gap-2 rounded-full text-sm font-semibold transition disabled:cursor-not-allowed ${
                    isPolishing
                      ? "bg-[#3B82F6] text-white"
                      : justPolished
                        ? "bg-[#22C55E] text-black"
                        : wordCount >= 5
                          ? "animate-pulse bg-[#3B82F6] text-white shadow-[0_0_28px_rgba(59,130,246,0.35)] hover:bg-[#2563EB]"
                          : wordCount >= 2
                            ? "bg-[#3B82F6] text-white shadow-[0_0_28px_rgba(59,130,246,0.28)] hover:bg-[#2563EB]"
                            : "bg-[#303030] text-white/45"
                  }`}
                  title="Polish sentence (Cmd+Enter / Ctrl+Enter)"
                >
                  {isPolishing ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                      Polishing...
                    </>
                  ) : justPolished ? (
                    <>✓ Done</>
                  ) : (
                    <>
                      <Sparkles className="h-4 w-4" aria-hidden="true" />
                      Polish
                    </>
                  )}
                </button>
              </div>
            )}

            {!isPolishing && !acceptedPolishedText && (providerUsed || polishError) && (
              <p className="shrink-0 pt-1 text-[10px] text-[#666666]">
                {polishError ? (
                  <span className="text-red-300">{polishError}</span>
                ) : (
                  `via ${providerUsed}`
                )}
              </p>
            )}

            <div className="h-2 shrink-0" aria-hidden="true" />

            {/* ZONE 6 — collapsible reference panels, collapsed by default */}
            <div className="flex shrink-0 flex-col gap-2">
              <section className="rounded-[16px] border border-[#262626] bg-[#090909]">
                <button
                  type="button"
                  onClick={() => setIsGestureSheetOpen((current) => !current)}
                  className="flex w-full items-center gap-2 px-3 py-2.5 text-left"
                >
                  <ChevronRight
                    className={`h-3.5 w-3.5 shrink-0 text-white/50 transition-transform ${
                      isGestureSheetOpen ? "rotate-90" : ""
                    }`}
                    aria-hidden="true"
                  />
                  <span className="text-xs font-semibold text-[#F9FAFB]">🤟 Gestures available</span>
                </button>
                {isGestureSheetOpen && (
                  <div className="border-t border-[#1a1a1a] p-4">
                    <p className="mb-3 text-xs text-[#777777]">
                      Gesture Mode recognizes reliable static shapes plus two short motions.
                    </p>
                    {(["Words", "Motion", "Numbers"] as const).map((group) => (
                      <div key={group} className="mb-3 last:mb-0">
                        <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.18em] text-[#6B7280]">
                          {group}
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {GESTURE_CHEAT_SHEET.filter((gesture) => gesture.group === group).map((gesture) => {
                            const Icon = gesture.icon;

                            return (
                              <span
                                key={gesture.name}
                                className="inline-flex cursor-default items-center gap-2 rounded-full border border-[#262626] bg-[#141414] px-3 py-2 text-sm text-[#F9FAFB]"
                                title={gesture.note ? `${gesture.handshape}. ${gesture.note}` : gesture.handshape}
                              >
                                {Icon ? (
                                  <Icon className="h-7 w-7 shrink-0" aria-hidden="true" />
                                ) : (
                                  <span
                                    className="grid h-7 min-w-7 shrink-0 place-items-center rounded-full bg-[#3B82F6]/15 px-2 text-[11px] font-black text-[#60A5FA]"
                                    aria-hidden="true"
                                  >
                                    {gesture.glyph}
                                  </span>
                                )}
                                <span className="font-semibold">{gesture.name}</span>
                                <span className="text-xs text-[#777777]">{gesture.handshape}</span>
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    ))}
                    <p className="mt-3 border-t border-[#1a1a1a] pt-3 text-[11px] leading-5 text-[#777777]">
                      Not enabled yet:{" "}
                      <span className="text-[#BDBDBD]">{UNSUPPORTED_MOTION_GESTURES.join(", ")}</span>.
                      These still need two hands, body target context, or a trained motion model.
                    </p>
                  </div>
                )}
              </section>

              <section className="rounded-[16px] border border-[#262626] bg-[#090909]">
                <button
                  type="button"
                  onClick={() => setIsQuickPhrasesOpen((current) => !current)}
                  className="flex w-full items-center gap-2 px-3 py-2.5 text-left"
                >
                  <ChevronRight
                    className={`h-3.5 w-3.5 shrink-0 text-white/50 transition-transform ${
                      isQuickPhrasesOpen ? "rotate-90" : ""
                    }`}
                    aria-hidden="true"
                  />
                  <span className="text-xs font-semibold text-[#F9FAFB]">Quick Phrases</span>
                </button>
                {isQuickPhrasesOpen && (
                  <div className="border-t border-[#1a1a1a] p-4">
                    <QuickPhrases
                      onSelectPhrase={(phrase) => {
                        addQuickPhrase(phrase);
                        toast(`${phrase} added`);
                      }}
                    />
                  </div>
                )}
              </section>
            </div>
          </div>
        </section>
        )}

        <footer className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-[#1a1a1a] bg-[#090909]/92 px-4 py-3 text-xs text-[#999999] md:px-5">
          {appMode === "demo" ? (
            <span className="text-purple-200">
              🎬 Demo Mode — not connected to the live camera pipeline
            </span>
          ) : (
            <>
              {lastConfirmedLetter && (
                <span>
                  Last confirmed: <span className="font-medium text-[#F9FAFB]">{lastConfirmedLetter}</span>
                </span>
              )}
              <span className="text-white/50">
                Detailed speed and session stats: see the Metrics panel (More menu)
              </span>
            </>
          )}
          <span className="ml-auto flex items-center gap-2 text-[#F9FAFB]" role="status">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                appMode === "demo"
                  ? "bg-[#A855F7]"
                  : isConnected
                    ? "bg-[#22C55E]"
                    : "bg-[#EF4444]"
              }`}
              aria-hidden="true"
            />
            {appMode === "demo" ? "Simulated" : isConnected ? "Connected" : "Disconnected"}
          </span>
        </footer>
      </div>
    </main>
  );
}
