import zlib

from ytrag.text import sparse_vector, tokenize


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
