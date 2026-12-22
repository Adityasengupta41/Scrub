"""Compare two questions by their words: the same text, or a difference that changes the answer."""

import re
import unicodedata
from dataclasses import dataclass

from ytrag.text import REMOVE_JOINERS, tokenize

# Brackets and operators are kept: "arr[-1]" and "arr[1]", or "C++" and "C#", differ only there.
SENTENCE_PUNCTUATION = "?!.,;:'\"‘’“”…।॥"
TO_SPACES = str.maketrans(dict.fromkeys(SENTENCE_PUNCTUATION, " "))
NUMBER = re.compile(r"(?<!\w)-\d+(?:\.\d+)?|\d+(?:\.\d+)?")
OPERATOR = re.compile(r"[!+*/%=<>&|^~#@-]+|\[\]|\{\}|\(\)")
NOT_OPERATORS = "!-"  # an exclamation mark, a dash or a hyphen when nothing else is with it
NEGATIVE_ENDING = re.compile(r"n['’]t\b")

# Each line is one idea with its English, Hinglish, Banglish, Hindi and Bengali words. Two
# questions must contain the same ideas. "ki" is left out: it is "what" in Banglish but "of" in
# Hinglish, and "when" because it often only joins clauses: "When merging, which pointer moves?".
# Hindi and Bengali spellings of "key" are left out: they are also "of" and "what".
# "mean" counts as "what", since "What does X mean?" is far commoner than an average.
_IDEAS = """
    best बेस्ट বেস্ট
    worst वर्स्ट ওয়ার্স্ট
    average avg औसत एवरेज গড় এভারেজ
    min minimum smallest shortest least lowest न्यूनतम मिनिमम সর্বনিম্ন মিনিমাম
    max maximum largest longest biggest highest greatest अधिकतम मैक्सिमम সর্বোচ্চ ম্যাক্সিমাম
    first pehla pehli prothom पहला पहली প্রথম
    second dusra dusri doosra ditiyo दूसरा दूसरी দ্বিতীয়
    third teesra tisra tritiyo तीसरा तीसरी তৃতীয়
    last aakhri akhri shesh आखिरी आख़िरी अंतिम শেষ
    left baaye baayein बाएं बाएँ लेफ्ट বাম বামে লেফট
    right daaye daayein दाएं दाएँ राइट ডান ডানে রাইট
    before pehle age agey पहले আগে
    after baad pore बाद পরে
    push पुश পুশ
    pop पॉप পপ
    append
    low lower लो লো
    high higher हाई হাই
    start starting begin beginning shuru शुरू शुरु স্টার্ট শুরু
    end ending khatam खत्म ख़त्म समाप्त
    forloop
    whileloop
    read reading padhna padhte pora पढ़ना पढ़ते रीड পড়া পড়তে রিড
    write writing likhna likhte likha lekha likhbo लिखना लिखते লেখা লিখতে লিখব
    open opening kholna kholte khola खोलना खोलते ओपन খোলা খুলতে ওপেন
    close closing band bondho बंद क्लोज বন্ধ ক্লোজ
    key keys
    value values वैल्यू ভ্যালু ভ্যালুর
    list lists लिस्ट লিস্ট লিস্টের লিস্টে
    tuple tuples टपल टुपल টাপল টাপলের টাপলে
    dictionary dictionaries dict डिक्शनरी ডিকশনারি ডিকশনারির ডিকশনারিতে
    set sets सेट সেট সেটের সেটে
    class classes क्लास ক্লাস ক্লাসের ক্লাসে
    object objects ऑब्जेक्ट অবজেক্ট অবজেক্টের
    constructor constructors कंस्ट्रक्टर কনস্ট্রাক্টর কনস্ট্রাক্টরের
    insert add insertion
    delete remove deletion
    not no never cannot nahi nahin na noy नहीं नही না নয় নেই
    without bina chhara chara बिना ছাড়া
    time samay somoy समय टाइम সময় টাইম
    space memory मेमोरी स्पेस মেমরি স্পেস
    fixed फिक्स्ड ফিক্সড
    variable वेरिएबल ভেরিয়েবল
    positive पॉजिटिव পজিটিভ
    negative नेगेटिव নেগেটিভ
    ascending increasing
    descending decreasing
    even
    odd
    break
    continue
    true
    false
    local
    global
    difference different fark farak parthokko अंतर फर्क फ़र्क পার্থক্য তফাত
    advantage advantages benefit benefits fayda faida फायदा फ़ायदा সুবিধা
    disadvantage disadvantages nuksan नुकसान অসুবিধা
    what mean meaning kya matlab mane क्या मतलब কী কি মানে
    why kyun kyu kyon keno क्यों क्यूं কেন
    how kaise kivabe kibhabe कैसे কীভাবে কিভাবে
    many much kitna kitne kitni koto कितना कितने कितनी কত কতগুলো
    kab kokhon कब কখন
    where kahan kothay कहाँ कहां কোথায়
"""
# "ek" and "ekta" are left out because they also mean "a", "do" and "char" because they are
# English or code.
_NUMBERS = {
    0: "zero शून्य শূন্য",
    1: "one",
    2: "two duto dui दो দুই দুটি দুটো",
    3: "three teen tin tinte तीन তিন তিনটি তিনটে",
    4: "four चार চার চারটি",
    5: "five paanch panch पांच पाँच পাঁচ পাঁচটি",
}
# "for" and "while" are ordinary words too, so they count only in front of "loop".
LOOP_IDEAS = {
    **dict.fromkeys(tokenize("for फॉर फ़ॉर ফর"), "forloop"),
    **dict.fromkeys(tokenize("while व्हाइल वाइल হোয়াইল"), "whileloop"),
}
LOOP_WORDS = ("loop", "लूप", "লুপ")  # also the start of forms such as "loops" and "লুপের"
# Built with tokenize() so the words are spelled exactly as it spells the words of a question.
IDEA_OF_WORD = {
    word: number
    for number, line in enumerate(_IDEAS.strip().splitlines())
    for word in tokenize(line)
}
QUESTION_IDEAS = {IDEA_OF_WORD[word] for word in ("what", "why", "how", "many", "kab", "where")}
DIRECTION_WORDS = frozenset(tokenize("to into from se theke से থেকে"))
NUMBER_OF_WORD = {
    word: float(number) for number, words in _NUMBERS.items() for word in tokenize(words)
}


def _clean(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(REMOVE_JOINERS).lower()


def _without_punctuation(part: str) -> str:
    has_word = any(unicodedata.category(char)[0] in "LMN" for char in part)
    # Symbols on their own, such as "!=", stay whole unless they are only punctuation.
    if has_word or all(char in SENTENCE_PUNCTUATION for char in part):
        return part.translate(TO_SPACES)
    return part


def normalize_question(question: str) -> str:
    """Lowercase, with sentence punctuation and extra spaces removed. Never empty for real text."""
    cleaned = _clean(question)
    parts = " ".join(_without_punctuation(part) for part in cleaned.split())
    return " ".join(parts.split()) or cleaned.strip()


@dataclass(frozen=True)
class Details:
    """What two questions must have in common before one can have the other's answer."""

    numbers: frozenset[float]
    operators: frozenset[str]
    ideas: frozenset[int]


def _ideas_in_order(words: list[str]) -> list[int]:
    ideas = []
    for word, following in zip(words, [*words[1:], ""], strict=True):
        if word in LOOP_IDEAS and following.startswith(LOOP_WORDS):
            word = LOOP_IDEAS[word]
        if word in IDEA_OF_WORD:
            ideas.append(IDEA_OF_WORD[word])
    return ideas


def _words(question: str) -> list[str]:
    return tokenize(NEGATIVE_ENDING.sub(" not", _clean(question)))


def _details(question: str) -> Details:
    text = _clean(question)
    words = _words(question)
    digits = {float(number) for number in NUMBER.findall(text)}
    spelled = {NUMBER_OF_WORD[word] for word in words if word in NUMBER_OF_WORD}
    operators = {run for run in OPERATOR.findall(text) if run.strip(NOT_OPERATORS)}
    ideas = _ideas_in_order(words)
    return Details(frozenset(digits | spelled), frozenset(operators), frozenset(ideas))


def _order_may_match(question: str, other: str) -> bool:
    """False if both questions have a direction word and their words come in another order.

    "Int to float" and "float to int" have the same words, so only the order tells them apart.
    """
    words, other_words = _words(question), _words(other)
    if DIRECTION_WORDS.isdisjoint(words) or DIRECTION_WORDS.isdisjoint(other_words):
        return True
    # A question word can move without changing the meaning, so its place is not compared.
    kept, other_kept = (
        [word for word in each if IDEA_OF_WORD.get(word) not in QUESTION_IDEAS]
        for each in (words, other_words)
    )
    if sorted(kept) == sorted(other_kept):
        return kept == other_kept
    # The wording differs, so only the order of the contrast words can be compared.
    first_uses, other_first_uses = (
        list(dict.fromkeys(_ideas_in_order(each))) for each in (kept, other_kept)
    )
    return first_uses == other_first_uses


def may_share_answer(question: str, other: str) -> bool:
    """False if the questions differ in a detail, or go in different directions.

    A detail is a number, a code operator or a contrasting word.
    """
    return _details(question) == _details(other) and _order_may_match(question, other)
