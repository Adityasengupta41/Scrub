import zlib

import pytest

from ytrag.text import (
    BANGLISH_WORDS,
    HINGLISH_WORDS,
    Language,
    detect_language,
    sparse_vector,
    tokenize,
)


def test_hindi_words_stay_whole() -> None:
    # \w+ would split these at the vowel signs, e.g. "सर्च" into "सर" and "च".
    assert tokenize("बाइनरी सर्च कैसे काम करता है?") == ["बाइनरी", "सर्च", "कैसे", "काम", "करता", "है"]


def test_hindi_danda_is_not_part_of_a_word() -> None:
    assert tokenize("यह सर्च है। अगला") == ["यह", "सर्च", "है", "अगला"]


def test_bengali_words_stay_whole() -> None:
    assert tokenize("বাইনারি সার্চ মানে কি?") == ["বাইনারি", "সার্চ", "মানে", "কি"]


def test_both_encodings_of_bengali_yya_give_the_same_token() -> None:
    one_code_point = "\u09b9\u09df"  # হ + য় (U+09DF)
    two_code_points = "\u09b9\u09af\u09bc"  # হ + য (U+09AF) + nukta (U+09BC)
    assert one_code_point != two_code_points
    assert tokenize(one_code_point) == tokenize(two_code_points)
    assert len(tokenize(one_code_point)) == 1


def test_both_encodings_of_hindi_rra_give_the_same_token() -> None:
    one_code_point = "\u092a\u095d\u0924\u0947"  # प + ढ़ (U+095D) + त + े
    two_code_points = "\u092a\u0922\u093c\u0924\u0947"  # प + ढ (U+0922) + nukta (U+093C) + त + े
    assert one_code_point != two_code_points
    assert tokenize(one_code_point) == tokenize(two_code_points)
    assert len(tokenize(one_code_point)) == 1


def test_zero_width_joiners_do_not_split_words() -> None:
    assert tokenize("क्\u200dष सर्\u200cच র\u200d্যাব") == tokenize("क्ष सर्च র্যাব")
    assert len(tokenize("र्\u200dय")) == 1


def test_english_is_lowercased_and_keeps_code_symbols() -> None:
    assert tokenize("Learn C++ and C# with my_var, O(log n)!") == [
        "learn",
        "c++",
        "and",
        "c#",
        "with",
        "my_var",
        "o",
        "log",
        "n",
    ]


def test_mixed_script_hinglish() -> None:
    assert tokenize("Binary search ka matlab सर्च") == ["binary", "search", "ka", "matlab", "सर्च"]


def test_sparse_vector_counts_repeats_once_with_saturating_weight() -> None:
    indices, values = sparse_vector("search search tree")
    weights = dict(zip(indices, values, strict=True))
    assert len(indices) == 2
    assert weights[zlib.crc32(b"search")] == 1 + 2 / 3.2
    assert weights[zlib.crc32(b"tree")] == 1 + 1 / 2.2


def test_sparse_vector_of_empty_text_is_empty() -> None:
    assert sparse_vector("") == ([], [])
    assert sparse_vector("?! ...") == ([], [])


LANGUAGE_EXAMPLES: dict[Language, list[str]] = {
    "en": [
        "What does binary search mean?",
        "Where is the base case explained?",
        "How do I push to the stack?",
        "Give me the time complexity",
        "Why use a hash map?",
        "What is an AMI in AWS?",
        "How do I change the hue of a colour?",
        "What does eta mean in gradient descent?",
        "Is there a main function?",
        "Explain two pointers",
    ],
    "hinglish": [
        "Binary search ka matlab kya hai?",
        "Recursion kaise kaam karta hai?",
        "Stack aur queue mein kya fark hai?",
        "Base case kyun chahiye?",
        "Time complexity batao",
        "Pointer ko samjhao",
        "Loop kab rukta hai?",
        "Dynamic programming ki zaroorat kyun hoti hai?",
        "Binary search ki?",
        "Array sorted nahi ho to kya hoga?",
    ],
    "hi": [
        "बाइनरी सर्च का मतलब क्या है?",
        "रिकर्शन कैसे काम करता है?",
        "स्टैक क्या होता है?",
        "Binary search क्या है?",
        "Stack और queue में फर्क बताओ",
        "लूप कब रुकता है?",
        "टाइम कॉम्प्लेक्सिटी क्या है?",
        "array को sort कैसे करें?",
        "पॉइंटर समझाओ",
        "बेस केस क्यों चाहिए?",
    ],
    "bn": [
        "বাইনারি সার্চ মানে কী?",
        "রিকার্শন কীভাবে কাজ করে?",
        "স্ট্যাক কী?",
        "Binary search কী?",
        "Stack আর queue এর পার্থক্য কী?",
        "লুপ কখন থামে?",
        "টাইম কমপ্লেক্সিটি কত?",
        "array কীভাবে sort করে?",
        "পয়েন্টার বুঝিয়ে দাও",
        "বেস কেস কেন দরকার?",
    ],
    "banglish": [
        "Binary search mane ki?",
        "Recursion kivabe kaj kore?",
        "Base case keno dorkar?",
        "Stack kothay use hoy?",
        "Loop kokhon thame?",
        "Pointer bujhiye dao",
        "Array ki kore sort korbo?",
        "Eta kibhabe kaj kore?",
        "Time complexity koto hobe?",
        "Queue er jonno ekta example bolo",
    ],
}


@pytest.mark.parametrize(
    ("language", "question"),
    [(language, q) for language, questions in LANGUAGE_EXAMPLES.items() for q in questions],
)
def test_detect_language(language: Language, question: str) -> None:
    assert detect_language(question) == language


def test_empty_question_is_english() -> None:
    assert detect_language("") == "en"


def test_word_lists_do_not_overlap_or_hold_english_words() -> None:
    assert not HINGLISH_WORDS & BANGLISH_WORDS
    english = {"to", "the", "me", "eta", "do", "use", "is", "in", "main", "hi", "ki"}
    assert not (HINGLISH_WORDS | BANGLISH_WORDS) & english
