import { describe, expect, it } from "vitest";

import { DEMO_SCRIPTS, getDemoScript } from "./demoScripts";

describe("DEMO_SCRIPTS", () => {
  it("has exactly the six required scripted phrases", () => {
    expect(DEMO_SCRIPTS).toHaveLength(6);
    expect(DEMO_SCRIPTS.map((script) => script.rawText)).toEqual([
      "HELLO MY NAME DANIYAL",
      "YESTERDAY I GO STORE BUY FOOD",
      "I NOT UNDERSTAND",
      "THANK YOU",
      "I LOVE YOU",
      "TOMORROW MEETING YOU COME",
    ]);
  });

  it("has unique ids", () => {
    const ids = DEMO_SCRIPTS.map((script) => script.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("every script has at least one word and at least one talking point", () => {
    for (const script of DEMO_SCRIPTS) {
      expect(script.words.length).toBeGreaterThan(0);
      expect(script.talkingPoints.length).toBeGreaterThan(0);
    }
  });

  it("rawText never contains punctuation — real recognized ASL-order text never does", () => {
    for (const script of DEMO_SCRIPTS) {
      expect(script.rawText).toMatch(/^[A-Z ]+$/);
    }
  });

  it("spelled words' rawText tokens match their word text exactly", () => {
    for (const script of DEMO_SCRIPTS) {
      const expected = script.words.map((word) => word.text).join(" ");
      expect(script.rawText).toBe(expected);
    }
  });

  it("models I LOVE YOU as a single gesture word, not three spelled words", () => {
    const script = getDemoScript("i-love-you");
    expect(script?.words).toEqual([{ type: "gesture", text: "I LOVE YOU" }]);
  });

  it("models every other script as fully spelled words", () => {
    for (const script of DEMO_SCRIPTS) {
      if (script.id === "i-love-you") {
        continue;
      }
      expect(script.words.every((word) => word.type === "spelled")).toBe(true);
    }
  });
});

describe("getDemoScript", () => {
  it("returns the matching script by id", () => {
    expect(getDemoScript("thank-you")?.displayPhrase).toBe("THANK YOU");
  });

  it("returns undefined for an unknown id", () => {
    expect(getDemoScript("does-not-exist")).toBeUndefined();
  });
});
