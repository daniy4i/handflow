from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional, TypedDict


DATA_DIR = Path(__file__).resolve().parent
VOCABULARY_PATH = DATA_DIR / "asl_vocabulary.json"
WORD_LIST_PATH = DATA_DIR / "asl_word_list.txt"

CATEGORIES = {
    "emotion",
    "action",
    "object",
    "person",
    "place",
    "time",
    "question",
    "greeting",
    "number",
    "color",
    "food",
    "family",
    "health",
    "work",
    "education",
    "technology",
    "nature",
    "religion",
    "country",
    "other",
}


class VocabularyEntry(TypedDict):
    synonyms: list[str]
    category: str
    fingerspelled: bool
    compound: bool
    common: bool


RawEntry = tuple[str, list[str], str, Optional[bool], Optional[bool], bool]


def normalize_word(word: str) -> str:
    return " ".join(word.strip().lower().split())


def is_compound(word: str) -> bool:
    return " " in word or "+" in word


def is_fingerspelled(word: str) -> bool:
    normalized = normalize_word(word)
    return normalized.startswith("#")


def merge_entry(
    database: dict[str, VocabularyEntry],
    word: str,
    synonyms: list[str],
    category: str,
    fingerspelled: Optional[bool] = None,
    compound: Optional[bool] = None,
    common: bool = True,
) -> None:
    primary = normalize_word(word)
    synonym_values = [normalize_word(synonym) for synonym in synonyms if normalize_word(synonym)]

    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category for {primary}: {category}")

    next_entry: VocabularyEntry = {
        "synonyms": [],
        "category": category,
        "fingerspelled": is_fingerspelled(primary) if fingerspelled is None else fingerspelled,
        "compound": is_compound(primary) if compound is None else compound,
        "common": common,
    }

    existing = database.get(primary)
    if existing:
        next_entry = {
            "synonyms": existing["synonyms"],
            "category": existing["category"],
            "fingerspelled": existing["fingerspelled"] or next_entry["fingerspelled"],
            "compound": existing["compound"] or next_entry["compound"],
            "common": existing["common"] or common,
        }

        if existing["category"] == "other" and category != "other":
            next_entry["category"] = category

    seen = set(next_entry["synonyms"])
    for synonym in synonym_values:
        if synonym != primary and synonym not in seen:
            next_entry["synonyms"].append(synonym)
            seen.add(synonym)

    database[primary] = next_entry


def build_vocabulary() -> dict[str, VocabularyEntry]:
    database: dict[str, VocabularyEntry] = {}

    sections: list[list[RawEntry]] = [
        [
            ("hello", ["hi", "greet", "greeting"], "greeting", None, None, True),
            ("goodbye", ["bye", "farewell"], "greeting", None, None, True),
            ("please", [], "greeting", None, None, True),
            ("thank you", ["thanks", "grateful", "appreciation"], "greeting", None, None, True),
            ("sorry", ["apologize", "apology", "regret"], "greeting", None, None, True),
            ("welcome", ["you're welcome"], "greeting", None, None, True),
            ("nice to meet you", [], "greeting", None, None, True),
            ("how are you", [], "greeting", None, None, True),
            ("good morning", [], "greeting", None, None, True),
            ("good afternoon", [], "greeting", None, None, True),
            ("good night", [], "greeting", None, None, True),
            ("good evening", [], "greeting", None, None, True),
            ("i love you", [], "greeting", None, None, True),
            ("nice", ["pleasant", "enjoyable"], "other", None, None, True),
            ("fine", ["okay", "well"], "other", None, None, True),
        ],
        [
            ("who", [], "question", None, None, True),
            ("what", [], "question", None, None, True),
            ("when", [], "question", None, None, True),
            ("where", [], "question", None, None, True),
            ("why", [], "question", None, None, True),
            ("how", [], "question", None, None, True),
            ("which", [], "question", None, None, True),
            ("what's up", [], "question", None, None, True),
            ("how much", [], "question", None, None, True),
            ("how many", [], "question", None, None, True),
            ("how long", [], "question", None, None, True),
            ("how old", [], "question", None, None, True),
        ],
        [
            ("yes", ["yeah", "correct", "right", "affirmative"], "other", None, None, True),
            ("no", ["nope", "negative", "wrong"], "other", None, None, True),
            ("maybe", ["perhaps", "possibly", "uncertain"], "other", None, None, True),
            ("i don't know", ["not sure", "unsure"], "other", None, None, True),
            ("i understand", ["i see", "got it"], "other", None, None, True),
            ("i don't understand", ["confused", "lost"], "other", None, None, True),
            ("agree", ["all in favor of", "deal"], "action", None, None, True),
            ("disagree", ["oppose", "object"], "action", None, None, True),
        ],
        [
            ("happy", ["glad", "joyful", "cheerful", "pleased"], "emotion", None, None, True),
            ("sad", ["unhappy", "sorrow", "grief", "depressed"], "emotion", None, None, True),
            ("angry", ["mad", "furious", "upset", "irritated", "aggravated"], "emotion", None, None, True),
            ("afraid", ["scared", "frightened", "terrified", "terrify"], "emotion", None, None, True),
            ("excited", ["enthusiastic", "thrilled"], "emotion", None, None, True),
            ("worried", ["anxious", "nervous", "concerned"], "emotion", None, None, True),
            ("surprised", ["shocked", "amazed", "astonished"], "emotion", None, None, True),
            ("love", ["adore", "cherish"], "emotion", None, None, True),
            ("hate", ["dislike", "detest", "despise"], "emotion", None, None, True),
            ("frustrated", ["annoyed", "bothered"], "emotion", None, None, True),
            ("bored", ["uninterested"], "emotion", None, None, True),
            ("tired", ["exhausted", "sleepy", "fatigue"], "emotion", None, None, True),
            ("proud", [], "emotion", None, None, True),
            ("embarrassed", ["shame", "ashamed"], "emotion", None, None, True),
            ("jealous", ["envious"], "emotion", None, None, True),
            ("lonely", ["alone", "isolated"], "emotion", None, None, True),
            ("confused", ["lost", "puzzled"], "emotion", None, None, True),
        ],
        [
            ("eat", ["food", "meal", "hungry"], "food", None, None, True),
            ("drink", ["thirsty", "beverage", "water"], "food", None, None, True),
            ("sleep", ["bed", "rest", "nap", "tired"], "action", None, None, True),
            ("bathroom", ["restroom", "toilet", "washroom"], "place", None, None, True),
            ("help", ["assist", "aid", "support"], "action", None, None, True),
            ("stop", ["quit", "cease", "end", "finish", "done"], "action", None, None, True),
            ("go", ["leave", "depart"], "action", None, None, True),
            ("come", ["arrive"], "action", None, None, True),
            ("wait", ["hold on", "pause"], "action", None, None, True),
            ("sit", ["chair", "seat"], "action", None, None, True),
            ("stand", ["up", "rise"], "action", None, None, True),
            ("walk", ["step", "march"], "action", None, None, True),
            ("run", ["jog", "sprint"], "action", None, None, True),
            ("look", ["watch", "see", "observe"], "action", None, None, True),
            ("listen", ["hear"], "action", None, None, True),
        ],
        [
            ("mother", ["mom", "mama"], "family", None, None, True),
            ("father", ["dad", "papa"], "family", None, None, True),
            ("sister", [], "family", None, None, True),
            ("brother", [], "family", None, None, True),
            ("grandmother", ["grandma"], "family", None, None, True),
            ("grandfather", ["grandpa"], "family", None, None, True),
            ("baby", ["infant"], "person", None, None, True),
            ("boy", ["male", "man", "guy"], "person", None, None, True),
            ("girl", ["female", "woman", "lady"], "person", None, None, True),
            ("child", ["kid"], "person", None, None, True),
            ("friend", ["buddy", "pal"], "person", None, None, True),
            ("person", ["individual", "human"], "person", None, None, True),
            ("teacher", ["instructor"], "education", None, None, True),
            ("doctor", ["physician"], "health", None, None, True),
            ("police", ["cop", "officer"], "person", None, None, True),
            ("student", ["pupil"], "education", None, None, True),
        ],
        [
            ("now", ["current", "present", "today"], "time", None, None, True),
            ("later", ["future", "after", "afterward"], "time", None, None, True),
            ("before", ["past", "ago", "previous"], "time", None, None, True),
            ("yesterday", [], "time", None, None, True),
            ("today", [], "time", None, None, True),
            ("tomorrow", [], "time", None, None, True),
            ("morning", ["a.m."], "time", None, None, True),
            ("afternoon", ["p.m."], "time", None, None, True),
            ("night", ["evening", "dark"], "time", None, None, True),
            ("day", [], "time", None, None, True),
            ("week", [], "time", None, None, True),
            ("month", [], "time", None, None, True),
            ("year", [], "time", None, None, True),
            ("hour", [], "time", None, None, True),
            ("minute", [], "time", None, None, True),
            ("second", [], "time", None, None, True),
            ("always", ["forever", "constantly"], "time", None, None, True),
            ("never", ["not ever"], "time", None, None, True),
            ("sometimes", ["occasionally"], "time", None, None, True),
            ("soon", ["shortly"], "time", None, None, True),
            ("already", ["done"], "time", None, None, True),
            ("again", ["repeat", "encore", "over"], "time", None, None, True),
        ],
        [
            ("home", ["house", "live"], "place", None, None, True),
            ("school", ["education", "class"], "education", None, None, True),
            ("work", ["job", "office"], "work", None, None, True),
            ("hospital", ["clinic"], "health", None, None, True),
            ("store", ["shop", "market"], "place", None, None, True),
            ("restaurant", ["cafe"], "food", None, None, True),
            ("church", ["temple", "mosque"], "religion", None, None, True),
            ("park", [], "place", None, None, True),
            ("library", [], "place", None, None, True),
            ("bathroom", ["restroom"], "place", None, None, True),
            ("city", ["town"], "place", None, None, True),
            ("country", ["nation"], "country", None, None, True),
            ("here", ["this place"], "place", None, None, True),
            ("there", ["that place"], "place", None, None, True),
        ],
        [
            ("one", ["1", "first"], "number", False, False, True),
            ("two", ["2", "second"], "number", False, False, True),
            ("three", ["3", "third"], "number", False, False, True),
            ("four", ["4"], "number", False, False, True),
            ("five", ["5"], "number", False, False, True),
            ("ten", ["10"], "number", False, False, True),
            ("hundred", ["100"], "number", False, False, True),
            ("thousand", ["1000"], "number", False, False, True),
        ],
        [
            ("big", ["large", "huge", "enormous", "giant"], "other", None, None, True),
            ("small", ["little", "tiny", "miniature"], "other", None, None, True),
            ("fast", ["quick", "speed", "rapid"], "other", None, None, True),
            ("slow", [], "other", None, None, True),
            ("hot", ["warm", "heat"], "other", None, None, True),
            ("cold", ["cool", "freeze"], "other", None, None, True),
            ("good", ["great", "wonderful", "excellent", "nice", "fine", "positive"], "other", None, None, True),
            ("bad", ["terrible", "awful", "negative"], "other", None, None, True),
            ("beautiful", ["pretty", "lovely", "attractive"], "other", None, None, True),
            ("ugly", [], "other", None, None, True),
            ("clean", ["neat", "tidy"], "other", None, None, True),
            ("dirty", ["messy"], "other", None, None, True),
            ("new", ["modern", "recent"], "time", None, None, True),
            ("old", ["ancient", "elderly", "age"], "time", None, None, True),
            ("easy", ["simple", "basic"], "other", None, None, True),
            ("hard", ["difficult", "tough", "challenging"], "other", None, None, True),
            ("same", ["equal", "alike", "similar"], "other", None, None, True),
            ("different", ["various"], "other", None, None, True),
            ("important", ["significant", "critical", "major"], "other", None, None, True),
            ("fun", ["enjoy", "entertainment", "play"], "other", None, None, True),
        ],
        [
            ("know", ["knowledge", "understand", "aware"], "action", None, None, True),
            ("think", ["believe", "consider", "opinion"], "action", None, None, True),
            ("want", ["desire", "wish", "need"], "action", None, None, True),
            ("have", ["own", "possess", "hold"], "action", None, None, True),
            ("give", ["donate", "offer", "provide"], "action", None, None, True),
            ("take", ["grab", "get", "receive"], "action", None, None, True),
            ("make", ["create", "build", "produce"], "action", None, None, True),
            ("use", ["apply", "utilize"], "action", None, None, True),
            ("read", ["book", "story", "text"], "education", None, None, True),
            ("write", ["spell", "type"], "education", None, None, True),
            ("talk", ["speak", "say", "tell", "communicate", "discuss", "conversation"], "action", None, None, True),
            ("ask", ["question", "request", "inquire"], "action", None, None, True),
            ("answer", ["respond", "reply"], "action", None, None, True),
            ("learn", ["study", "practice", "skill"], "education", None, None, True),
            ("teach", ["instruct", "explain", "show"], "education", None, None, True),
            ("buy", ["purchase", "pay", "money"], "action", None, None, True),
            ("sell", ["trade", "exchange"], "action", None, None, True),
            ("open", [], "action", None, None, True),
            ("close", ["shut"], "action", None, None, True),
            ("start", ["begin", "commence"], "action", None, None, True),
            ("finish", ["end", "complete", "done"], "action", None, None, True),
            ("find", ["search", "look for"], "action", None, None, True),
            ("lose", ["lost", "missing"], "action", None, None, True),
            ("forget", ["memory"], "action", None, None, True),
            ("remember", ["recall", "memorize"], "action", None, None, True),
            ("try", ["attempt", "effort"], "action", None, None, True),
            ("can", ["able", "capable"], "action", None, None, True),
            ("need", ["require", "must"], "action", None, None, True),
            ("like", ["enjoy", "prefer", "favorite"], "emotion", None, None, True),
            ("call", ["phone", "contact"], "technology", None, None, True),
            ("meet", ["introduce", "encounter"], "action", None, None, True),
            ("change", ["modify", "adjust", "alter"], "action", None, None, True),
            ("check", ["verify", "test"], "action", None, None, True),
            ("move", ["transfer", "shift"], "action", None, None, True),
            ("show", ["demonstrate", "display", "present"], "action", None, None, True),
            ("plan", ["schedule", "organize", "prepare"], "action", None, None, True),
            ("decide", ["choose", "select", "pick"], "action", None, None, True),
            ("practice", ["rehearse", "train"], "education", None, None, True),
            ("improve", ["better", "progress"], "action", None, None, True),
            ("share", ["distribute", "divide"], "action", None, None, True),
            ("work", ["labor", "effort", "job"], "work", None, None, True),
            ("play", ["game", "sport", "fun"], "action", None, None, True),
            ("watch", ["view", "observe", "television"], "action", None, None, True),
            ("admit", ["confess", "willing"], "action", None, None, False),
            ("advice", ["counsel", "advise", "advisor", "consultant", "counselor"], "action", None, None, False),
        ],
        [
            ("sick", ["ill", "hurt", "pain", "injury", "disease"], "health", None, None, True),
            ("medicine", ["pill", "drug", "treatment"], "health", None, None, True),
            ("doctor", ["physician", "nurse", "hospital"], "health", None, None, True),
            ("emergency", ["urgent", "crisis"], "health", None, None, True),
            ("allergy", [], "health", None, None, True),
            ("deaf", ["hearing impaired", "hard of hearing"], "health", None, None, True),
            ("blind", ["vision"], "health", None, None, True),
        ],
        [
            ("computer", ["laptop", "device"], "technology", None, None, True),
            ("phone", ["smartphone", "call", "text", "message"], "technology", None, None, True),
            ("internet", ["online", "web", "wifi"], "technology", None, None, True),
            ("email", [], "technology", None, None, True),
            ("video", ["movie", "film", "watch"], "technology", None, None, True),
            ("app", ["application", "software"], "technology", None, None, True),
            ("camera", ["photo", "picture"], "technology", None, None, True),
        ],
        [
            ("school", ["class", "classroom"], "education", None, None, True),
            ("learn", ["study", "education"], "education", None, None, True),
            ("test", ["exam", "quiz"], "education", None, None, True),
            ("homework", ["assignment"], "education", None, None, True),
            ("grade", ["score", "gpa"], "education", None, None, True),
            ("graduate", ["diploma", "degree"], "education", None, None, True),
            ("college", ["university", "campus"], "education", None, None, True),
            ("major", ["subject", "course"], "education", None, None, True),
        ],
        [
            ("name", ["sign name", "what your name"], "other", None, None, True),
            ("name sign", [], "other", None, None, True),
            ("interpreter", ["translate", "sign language"], "person", None, None, True),
            ("deaf", ["deaf community", "hearing impaired"], "health", None, None, True),
            ("fingerspell", ["spell out", "manual alphabet"], "education", None, None, True),
            ("i", ["me", "myself"], "other", None, None, True),
            ("you", ["your", "yourself"], "other", None, None, True),
            ("he", ["him", "his"], "other", None, None, True),
            ("she", ["her"], "other", None, None, True),
            ("we", ["us", "our"], "other", None, None, True),
            ("they", ["them", "their"], "other", None, None, True),
            ("my", ["mine"], "other", None, None, True),
            ("your", ["yours"], "other", None, None, True),
        ],
        [
            ("good morning", [], "greeting", False, True, True),
            ("thank you very much", [], "greeting", False, True, True),
            ("nice to meet you", [], "greeting", False, True, True),
            ("what's your name", [], "question", False, True, True),
            ("how old are you", [], "question", False, True, True),
            ("where are you from", [], "question", False, True, True),
            ("i love you", [], "greeting", False, True, True),
            ("good luck", [], "greeting", False, True, True),
            ("never mind", ["forget it"], "other", False, True, True),
        ],
        [
            ("what's wrong", ["problem", "issue", "what happened"], "question", None, None, True),
            ("i'm fine", ["doing well", "feeling good"], "greeting", None, None, True),
            ("see you later", ["goodbye", "later"], "greeting", None, None, True),
            ("excuse me", ["pardon", "sorry"], "greeting", None, None, True),
            ("you're welcome", ["no problem", "of course"], "greeting", None, None, True),
        ],
    ]

    for section in sections:
        for word, synonyms, category, fingerspelled, compound, common in section:
            merge_entry(database, word, synonyms, category, fingerspelled, compound, common)

    return dict(sorted(database.items()))


def build_word_list(vocabulary: dict[str, VocabularyEntry]) -> list[str]:
    words: set[str] = set()
    for primary, entry in vocabulary.items():
        words.add(primary)
        words.update(entry["synonyms"])
    return sorted(words)


def write_outputs(vocabulary: dict[str, VocabularyEntry], word_list: list[str]) -> None:
    VOCABULARY_PATH.write_text(
        json.dumps(vocabulary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    WORD_LIST_PATH.write_text("\n".join(word_list) + "\n", encoding="utf-8")


def print_summary(vocabulary: dict[str, VocabularyEntry], word_list: list[str]) -> None:
    category_counts = Counter(entry["category"] for entry in vocabulary.values())

    print(f"Saved vocabulary: {VOCABULARY_PATH}")
    print(f"Saved word list: {WORD_LIST_PATH}")
    print(f"Total primary signs: {len(vocabulary):,}")
    print(f"Total words including synonyms: {len(word_list):,}")
    print("Categories breakdown:")
    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count:,}")


def main() -> None:
    vocabulary = build_vocabulary()
    word_list = build_word_list(vocabulary)
    write_outputs(vocabulary, word_list)
    print_summary(vocabulary, word_list)


if __name__ == "__main__":
    main()
