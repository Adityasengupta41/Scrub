"""Keyword tokenizer, sparse vectors and language detection for English, Hindi and Bengali."""

import re
import unicodedata
import zlib
from collections import Counter
from typing import Literal

# Python's \w+ splits Devanagari and Bengali words at vowel signs, so the script ranges are
# matched whole instead. The Devanagari range skips the danda punctuation marks (U+0964-0965).
TOKEN = re.compile(r"[a-z0-9_+#]+|[\u0900-\u0963\u0966-\u097F]+|[\u0980-\u09FF]+")
# Zero-width non-joiner and joiner change only how a word is drawn, and would split it.
REMOVE_JOINERS = str.maketrans("", "", "\u200c\u200d")
DEVANAGARI = re.compile(r"[\u0900-\u0963\u0966-\u097F]")
BENGALI = re.compile(r"[\u0980-\u09FF]")

Language = Literal["en", "hi", "bn", "hinglish", "banglish"]

# Words that are also English or technical (to, the, me, do, use, hue, ache, ami, ar, er) are left
# out on purpose, as are words common to Hinglish and Banglish (ek, diye).
_HINGLISH = """
    kya kaise kaisa kaisi kyun kyu kyon kab kahan kaun kaunsa kaunsi kitna kitne kitni
    hai hain hota hoti hote hoga hogi honge hua hui tha thi
    ka ke ko se mein aur ya agar lekin nahi nahin bhi jab jo yeh ye woh wo wala wale wali
    iska iske iski uska uske uski isme usme isko usko
    karta karte karti karna karne karo kiya karke
    matlab samjhao samjhaiye batao bataiye bataya fark chahiye liye saath
"""
_BANGLISH = """
    mane keno kivabe kibhabe kothay kokhon kemon koto konta konti kake
    hoy hobe holo hocche hochhe hoyeche achhe
    kore korbo korbe korte korle korar kora koren korche korchi
    bolo bolun bolte bujhiye bujhao bujhbo bujhte dekhao shekhao
    jonno ekta ekti duto dorkar theke jodi jokhon tokhon kintu ebong moddhe parthokko
    kichu amake tumi apni eita ete jabe
"""
HINGLISH_WORDS = frozenset(_HINGLISH.split())
BANGLISH_WORDS = frozenset(_BANGLISH.split())


def tokenize(text: str) -> list[str]:
    # NFC makes the one-code-point and two-code-point spellings of letters such as য় and ढ़ equal.
    normalized = unicodedata.normalize("NFC", text).translate(REMOVE_JOINERS)
    return TOKEN.findall(normalized.lower())


def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    counts = Counter(zlib.crc32(t.encode()) for t in tokenize(text))
    return list(counts.keys()), [1 + c / (c + 1.2) for c in counts.values()]


def has_devanagari(text: str) -> bool:
    return DEVANAGARI.search(text) is not None


def has_bengali(text: str) -> bool:
    return BENGALI.search(text) is not None


def detect_language(question: str) -> Language:
    """The language and script to answer in. Roman-letter questions are told apart by words."""
    if has_bengali(question):
        return "bn"
    if has_devanagari(question):
        return "hi"
    words = tokenize(question)
    hinglish = sum(word in HINGLISH_WORDS for word in words)
    banglish = sum(word in BANGLISH_WORDS for word in words)
    if banglish > hinglish:
        return "banglish"
    # "ki" is used in both; on its own it is read as Hinglish.
    return "hinglish" if hinglish or "ki" in words else "en"
