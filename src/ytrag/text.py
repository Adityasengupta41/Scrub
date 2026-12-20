"""Keyword tokenizer and sparse vectors for English, Hindi and Bengali text."""

import re
import unicodedata
import zlib
from collections import Counter

# Python's \w+ splits Devanagari and Bengali words at vowel signs, so the script ranges are
# matched whole instead. The Devanagari range skips the danda punctuation marks (U+0964-0965).
TOKEN = re.compile(r"[a-z0-9_+#]+|[\u0900-\u0963\u0966-\u097F]+|[\u0980-\u09FF]+")
# Zero-width non-joiner and joiner change only how a word is drawn, and would split it.
REMOVE_JOINERS = str.maketrans("", "", "\u200c\u200d")


def tokenize(text: str) -> list[str]:
    # NFC makes the one-code-point and two-code-point spellings of letters such as য় and ढ़ equal.
    normalized = unicodedata.normalize("NFC", text).translate(REMOVE_JOINERS)
    return TOKEN.findall(normalized.lower())


def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    counts = Counter(zlib.crc32(t.encode()) for t in tokenize(text))
    return list(counts.keys()), [1 + c / (c + 1.2) for c in counts.values()]
