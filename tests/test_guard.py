import pytest

from ytrag.guard import may_share_answer, normalize_question


@pytest.mark.parametrize(
    ("question", "same_as"),
    [
        ("What is binary search?", "  what is  BINARY search "),
        ("Binary search kya hai ?", "binary search kya hai"),
        ("बाइनरी सर्च क्या है।", "बाइनरी सर्च क्या है?"),
        ("What's a loop?", "what’s a loop"),
    ],
)
def test_case_spaces_and_punctuation_do_not_matter(question: str, same_as: str) -> None:
    assert normalize_question(question) == normalize_question(same_as)


@pytest.mark.parametrize(
    ("question", "other"),
    [
        ("What is C++?", "What is C#?"),
        ("What is C++?", "What is C?"),
        ("What does != do?", "What does = do?"),
        ("What does % do?", "What does * do?"),
        ("What does [] mean?", "What does {} mean?"),
        ("What is arr[-1]?", "What is arr[1]?"),
    ],
)
def test_code_symbols_make_questions_different(question: str, other: str) -> None:
    assert normalize_question(question) != normalize_question(other)
    assert not may_share_answer(question, other)


def test_a_question_of_only_punctuation_is_not_normalized_to_nothing() -> None:
    assert normalize_question(" ?! ") == "?!"


@pytest.mark.parametrize(
    ("question", "other"),
    [
        ("Best case of binary search", "Worst case of binary search"),
        ("Best case time complexity", "Time complexity"),
        ("minimum of the array", "maximum of the array"),
        ("first element", "last element"),
        ("move the left pointer", "move the right pointer"),
        ("before the loop", "after the loop"),
        ("push on a stack", "pop on a stack"),
        ("when is the array sorted", "when is the array not sorted"),
        ("when does it work", "when doesn't it work"),
        ("time complexity", "space complexity"),
        ("What is recursion?", "Why recursion?"),
        ("recursion kya hai", "recursion kaise karte hain"),
        ("recursion keno kore", "recursion kivabe kore"),
        ("रिकर्शन क्या है", "रिकर्शन क्यों है"),
        ("রিকার্সন কী", "রিকার্সন কেন"),
        ("loop kab chalta hai", "loop kab nahi chalta hai"),
        ("HTTP status 200", "HTTP status 404"),
        ("two pointers", "three pointers"),
        ("দুই পয়েন্টার", "তিন পয়েন্টার"),
        ("index -1 of a list", "index 1 of a list"),
        ("low index", "high index"),
        ("लो इंडेक्स", "हाई इंडेक्स"),
        ("start of the string", "end of the string"),
        ("syntax of a for loop", "syntax of a while loop"),
        ("फॉर लूप समझाओ", "व्हाइल लूप समझाओ"),
        ("ফর লুপের নিয়ম", "হোয়াইল লুপের নিয়ম"),
        ("read a file", "write a file"),
        ("open a file", "close a file"),
        ("print each key", "print each value"),
        ("sort a list", "sort a tuple"),
        ("loop over a dictionary", "loop over a set"),
        ("লিস্ট প্রিন্ট করা", "সেট প্রিন্ট করা"),
        ("print a class", "print an object"),
        ("क्लास बनाओ", "ऑब्जेक्ट बनाओ"),
        ("call the constructor", "call the object"),
        ("How do I convert a list to a tuple?", "How do I convert a tuple to a list?"),
        ("How do I convert an int to a float?", "How do I convert a float to an int?"),
        ("int se float kaise banaye", "float se int kaise banaye"),
        ("int theke float kivabe banabo", "float theke int kivabe banabo"),
        ("इंट से फ्लोट बनाना", "फ्लोट से इंट बनाना"),
        ("ইন্ট থেকে ফ্লোট", "ফ্লোট থেকে ইন্ট"),
        ("change a list to a tuple", "convert a tuple into a list"),
        ("list se tuple kaise banaye", "tuple se list kaise banaye"),
        ("list theke tuple kivabe banabo", "tuple theke list kivabe banabo"),
        ("लिस्ट से टपल बनाना", "टपल से लिस्ट बनाना"),
        ("লিস্ট থেকে টাপল", "টাপল থেকে লিস্ট"),
    ],
)
def test_the_guard_rejects_a_changed_detail_in_both_directions(question: str, other: str) -> None:
    assert not may_share_answer(question, other)
    assert not may_share_answer(other, question)


@pytest.mark.parametrize(
    ("question", "other"),
    [
        ("What is binary search?", "What does binary search mean?"),
        ("Binary search kya hai?", "binary search ka matlab batao"),
        ("two pointer kya hai", "2 pointer kya hai!"),
        ("२ पॉइंटर", "2 पॉइंटर"),
        ("smallest element", "minimum element"),
        ("When merging, which pointer moves?", "Which pointer moves while merging?"),
        ("Syntax for sorting", "Syntax of sorting"),
        ("What happens while sorting?", "What happens during sorting?"),
        ("difference between list and tuple", "difference between tuple and list"),
        ("list se tuple kaise banaye", "kaise list se tuple banaye"),
        ("int se float kaise banaye", "kaise int se float banaye"),
        ("change a list to a tuple", "convert a list into a tuple"),
        ("sort a dict", "sort a dictionary"),
        ("লিস্ট আর টাপল", "টাপল আর লিস্টের"),
        ("फाइल खोलना", "फाइल ओपन"),
        ("two-pointer approach", "two pointer approach"),
        ("why don't we sort", "why do we not sort"),
    ],
)
def test_the_guard_lets_rewordings_through(question: str, other: str) -> None:
    assert may_share_answer(question, other)
