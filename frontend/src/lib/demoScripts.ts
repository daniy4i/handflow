// Scripted phrases for Demo Mode. These drive a *simulated* recognition
// playback (see demoPlayback.ts) — no camera or classifier is involved.
// "I LOVE YOU" is deliberately modeled as a gesture word rather than
// spelled letter-by-letter: in real usage it's one of the whole-word
// gesture signs (see backend/model/gesture_rules.py), and a presenter
// laboriously finger-spelling it would misrepresent how the product
// actually works. Every other phrase is realistically finger-spelled.

export type DemoScriptWord =
  | { type: "spelled"; text: string }
  | { type: "gesture"; text: string };

export type DemoScriptCategory = "spelling" | "gesture" | "mixed" | "edge case";

export type DemoScript = {
  id: string;
  label: string;
  /** Shown in the phrase picker; may include punctuation for readability. */
  displayPhrase: string;
  words: DemoScriptWord[];
  /** Space-joined plain text sent to AI polish — no punctuation, matching
   * what real recognized ASL-order text looks like (letters/gestures never
   * produce punctuation in this app). */
  rawText: string;
  /** Suggested narration for whoever is presenting the demo. */
  talkingPoints: string[];
  /** Badge shown on the phrase-picker card. */
  category: DemoScriptCategory;
};

function spelled(words: string[]): DemoScriptWord[] {
  return words.map((text) => ({ type: "spelled" as const, text }));
}

export const DEMO_SCRIPTS: DemoScript[] = [
  {
    id: "hello-name",
    label: "Greeting",
    displayPhrase: "HELLO MY NAME DANIYAL",
    words: spelled(["HELLO", "MY", "NAME", "DANIYAL"]),
    rawText: "HELLO MY NAME DANIYAL",
    talkingPoints: [
      "Opens with a simple fingerspelled introduction — every letter is confirmed with a hold, same as live Spelling Mode.",
      "Watch the word builder assemble HELLO, then MY, then NAME, then the presenter's own name.",
      "Point out that AI polish turns ASL word order into a natural greeting.",
    ],
    category: "spelling",
  },
  {
    id: "yesterday-store",
    label: "Past tense + sequence",
    displayPhrase: "YESTERDAY I GO STORE BUY FOOD",
    words: spelled(["YESTERDAY", "I", "GO", "STORE", "BUY", "FOOD"]),
    rawText: "YESTERDAY I GO STORE BUY FOOD",
    talkingPoints: [
      "A longer sentence — good for showing the sentence builder handle six separate words.",
      "ASL has no past-tense verb marking (\"GO\", not \"WENT\") — AI polish reconstructs the tense from the time sign YESTERDAY at the front.",
      "This exact phrase is also in the offline fallback dictionary, so it stays coherent even if the AI provider is unreachable during the demo.",
    ],
    category: "spelling",
  },
  {
    id: "not-understand",
    label: "Negation",
    displayPhrase: "I NOT UNDERSTAND",
    words: spelled(["I", "NOT", "UNDERSTAND"]),
    rawText: "I NOT UNDERSTAND",
    talkingPoints: [
      "Short and reliable — a good phrase to fall back to if you need a guaranteed-smooth moment.",
      "Demonstrates ASL negation (NOT placed before the verb) becoming \"I don't understand.\"",
    ],
    category: "spelling",
  },
  {
    id: "thank-you",
    label: "Common phrase",
    displayPhrase: "THANK YOU",
    words: spelled(["THANK", "YOU"]),
    rawText: "THANK YOU",
    talkingPoints: [
      "The fastest phrase in the set — useful for a quick, low-risk demo moment.",
      "Shows the whole pipeline (spelling -> word -> sentence -> polish) end-to-end in a few seconds.",
    ],
    // Deliberately "spelling", not "gesture": gesture_rules.py has no THANK
    // YOU detector (only GOOD, BAD, STOP/HELLO, YES, OKAY, I LOVE YOU are
    // real geometric gestures) -- simulating one here would demo a
    // capability the real backend doesn't have.
    category: "spelling",
  },
  {
    id: "i-love-you",
    label: "Whole-word gesture",
    displayPhrase: "I LOVE YOU",
    words: [{ type: "gesture", text: "I LOVE YOU" }],
    rawText: "I LOVE YOU",
    talkingPoints: [
      "This is the one phrase that uses Gesture Mode instead of fingerspelling — a single ILY handshape confirms the whole phrase at once.",
      "Good moment to explain the difference between Spelling Mode (letter-by-letter) and Gesture Mode (whole recognized signs like GOOD, HELLO, I LOVE YOU).",
    ],
    category: "gesture",
  },
  {
    id: "tomorrow-meeting",
    label: "Question",
    displayPhrase: "TOMORROW MEETING YOU COME?",
    words: spelled(["TOMORROW", "MEETING", "YOU", "COME"]),
    rawText: "TOMORROW MEETING YOU COME",
    talkingPoints: [
      "A question in ASL order, with no question mark in the raw signed text (ASL doesn't fingerspell punctuation).",
      "Honest moment to narrate: AI polish usually infers the question from context, but this is a harder case than the others in this list — a good example of where the model is not perfect, which is worth saying out loud rather than hiding.",
    ],
    category: "edge case",
  },
];

export function getDemoScript(id: string): DemoScript | undefined {
  return DEMO_SCRIPTS.find((script) => script.id === id);
}
