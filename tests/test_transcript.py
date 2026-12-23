from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import pytest
import requests
import youtube_transcript_api as yta

from ytrag.cli import clock
from ytrag.models import Line, VideoInfo
from ytrag.transcript import (
    YOUTUBE_TIMEOUT_S,
    InvalidUrl,
    LanguageNotAvailable,
    NoCaptions,
    TrackList,
    TranscriptBlocked,
    TranscriptError,
    UnreadableUpload,
    VideoUnavailable,
    fetch_lines,
    fetch_video_info,
    original_audio_language,
    parse_uploaded,
    parse_video_id,
)

VID = "beZIlDRouWw"


def test_youtube_is_asked_with_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[object] = []

    def send(self: requests.Session, request: object, **kwargs: object) -> None:
        timeouts.append(kwargs.get("timeout"))
        raise requests.Timeout

    monkeypatch.setattr(requests.Session, "send", send)
    with pytest.raises(TranscriptError):
        fetch_lines(VID)
    assert timeouts == [YOUTUBE_TIMEOUT_S]


# --- fakes ---------------------------------------------------------------------------------


@dataclass
class FakeSnippet:
    text: str
    start: float
    duration: float


@dataclass
class FakeTranscript:
    language_code: str
    is_generated: bool
    snippets: list[FakeSnippet] = field(default_factory=list)
    error: Exception | None = None

    def fetch(self) -> list[FakeSnippet]:
        if self.error is not None:
            raise self.error
        return self.snippets


@dataclass
class FakeApi:
    transcripts: list[FakeTranscript] = field(default_factory=list)
    error: Exception | None = None
    original_language: str | None = None

    def list_tracks(self, video_id: str) -> TrackList:
        if self.error is not None:
            raise self.error
        return TrackList(tuple(self.transcripts), self.original_language)


def auto_tracks(*codes: str) -> list[FakeTranscript]:
    return [FakeTranscript(code, True, snippets((f"{code} text", 0.0, 1.0))) for code in codes]


def snippets(*rows: tuple[str, float, float]) -> list[FakeSnippet]:
    return [FakeSnippet(text, start, duration) for text, start, duration in rows]


ONE_LINE = snippets(("hello", 0.0, 1.0))


# --- parse_video_id ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VID}",
        f"https://youtube.com/watch?v={VID}&t=42s",
        f"https://www.youtube.com/watch?feature=share&v={VID}&list=PL123&index=2",
        f"https://m.youtube.com/watch?v={VID}",
        f"https://music.youtube.com/watch?v={VID}",
        f"http://www.youtube.com/watch?v={VID}",
        f"www.youtube.com/watch?v={VID}",
        f"youtube.com/watch?v={VID}",
        f"https://youtu.be/{VID}",
        f"https://youtu.be/{VID}?si=abcDEF123&t=10",
        f"youtu.be/{VID}",
        f"https://www.youtube.com/shorts/{VID}",
        f"https://youtube.com/shorts/{VID}?feature=share",
        f"https://www.youtube.com/live/{VID}?si=xyz",
        f"https://www.youtube.com/embed/{VID}",
        f"https://www.youtube-nocookie.com/embed/{VID}?start=30",
        VID,
        f"  {VID}  ",
        f"  https://youtu.be/{VID}\n",
    ],
)
def test_parse_video_id_accepts_every_form(url: str) -> None:
    assert parse_video_id(url) == VID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "hello",
        "beZIlDRouW",  # 10 characters
        "beZIlDRouWw1",  # 12 characters
        "https://vimeo.com/123456789",
        f"https://evil.com/watch?v={VID}",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/@SomeChannel",
        "https://www.youtube.com/channel/UCabcdefghijklmnopqrstuv",
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://youtu.be/",
        "https://www.youtube.com/shorts/",
    ],
)
def test_parse_video_id_rejects_everything_else(url: str) -> None:
    with pytest.raises(InvalidUrl):
        parse_video_id(url)


# --- fetch_lines -----------------------------------------------------------------------------


def test_overlapping_captions_end_at_next_start() -> None:
    api = FakeApi(
        [FakeTranscript("en", True, snippets(("a", 0.0, 5.0), ("b", 2.0, 4.0), ("c", 6.0, 1.5)))]
    )
    lines = fetch_lines(VID, api).lines
    assert [(line.start, line.end) for line in lines] == [(0.0, 2.0), (2.0, 6.0), (6.0, 7.5)]


def test_non_overlapping_captions_keep_their_own_end() -> None:
    api = FakeApi([FakeTranscript("en", True, snippets(("a", 0.0, 1.0), ("b", 3.0, 1.0)))])
    assert fetch_lines(VID, api).lines[0].end == 1.0


def test_tags_and_empty_lines_are_dropped_and_rest_renumbered() -> None:
    rows = snippets(
        ("[Music]", 0.0, 2.0),
        ("  hello\nworld  ", 2.0, 2.0),
        ("", 4.0, 1.0),
        ("[संगीत]", 5.0, 1.0),
        ("[Applause] thanks [ __ ] all ♪", 6.0, 1.0),
        ("print arr[i] and x[0]", 7.0, 1.0),
        ("Tom &amp; Jerry", 8.0, 1.0),
    )
    lines = fetch_lines(VID, FakeApi([FakeTranscript("en", True, rows)])).lines
    assert lines == (
        Line(idx=0, start=2.0, end=4.0, text="hello world"),
        Line(idx=1, start=6.0, end=7.0, text="thanks all"),
        Line(idx=2, start=7.0, end=8.0, text="print arr[i] and x[0]"),
        Line(idx=3, start=8.0, end=9.0, text="Tom & Jerry"),
    )


def test_a_tag_still_caps_the_previous_line() -> None:
    rows = snippets(("talk", 0.0, 10.0), ("[Music]", 4.0, 6.0))
    lines = fetch_lines(VID, FakeApi([FakeTranscript("en", True, rows)])).lines
    assert lines == (Line(idx=0, start=0.0, end=4.0, text="talk"),)


def test_hindi_and_bengali_text_kept_intact() -> None:
    rows = snippets(("सर्च एल्गोरिदम", 0.0, 2.0), ("বাইনারি সার্চ", 2.0, 2.0))
    lines = fetch_lines(VID, FakeApi([FakeTranscript("hi", True, rows)])).lines
    assert [line.text for line in lines] == ["सर्च एल्गोरिदम", "বাইনারি সার্চ"]


def test_prefers_human_over_automatic_in_same_language() -> None:
    api = FakeApi(
        [
            FakeTranscript("en", False, snippets(("human", 0.0, 1.0))),
            FakeTranscript("en", True, snippets(("auto", 0.0, 1.0))),
        ]
    )
    captions = fetch_lines(VID, api)
    assert captions.lines[0].text == "human"
    assert captions.is_generated is False


def test_prefers_original_language_over_human_translation() -> None:
    api = FakeApi(
        [
            FakeTranscript("en", False, snippets(("english subtitles", 0.0, 1.0))),
            FakeTranscript("hi", True, snippets(("हिंदी", 0.0, 1.0))),
        ]
    )
    captions = fetch_lines(VID, api)
    assert captions.language_code == "hi"
    assert captions.lines[0].text == "हिंदी"


def test_human_track_with_regional_code_counts_as_original() -> None:
    api = FakeApi(
        [
            FakeTranscript("hi", True, snippets(("auto", 0.0, 1.0))),
            FakeTranscript("hi-IN", False, snippets(("human", 0.0, 1.0))),
        ]
    )
    assert fetch_lines(VID, api).lines[0].text == "human"


@pytest.mark.parametrize(
    ("listed", "chosen"),
    [
        (["bn", "en"], "en"),
        (["fr", "bn", "hi"], "hi"),
        (["de", "bn", "fr"], "bn"),
        (["fr", "hi-IN", "en-US"], "en-US"),
        (["en-GB", "en"], "en-GB"),
        (["EN-us", "hi"], "EN-us"),
        (["bn-BD", "fr"], "bn-BD"),
        (["fr", "de"], "fr"),
        (["ja"], "ja"),
    ],
)
def test_without_automatic_track_human_tracks_follow_en_hi_bn(
    listed: list[str], chosen: str
) -> None:
    api = FakeApi([FakeTranscript(code, False, snippets((code, 0.0, 1.0))) for code in listed])
    assert fetch_lines(VID, api).language_code == chosen


def test_language_preference_does_not_override_spoken_language() -> None:
    api = FakeApi(
        [
            FakeTranscript("en", False, snippets(("english subtitles", 0.0, 1.0))),
            FakeTranscript("bn", False, snippets(("বাংলা", 0.0, 1.0))),
            FakeTranscript("bn", True, snippets(("auto", 0.0, 1.0))),
        ]
    )
    assert fetch_lines(VID, api).lines[0].text == "বাংলা"


def test_dubbed_video_uses_the_default_audio_track_language() -> None:
    # YouTube lists one automatic track per dub, alphabetically: ar would come first.
    api = FakeApi(auto_tracks("ar", "en", "hi"), original_language="hi")
    captions = fetch_lines(VID, api)
    assert captions.language_code == "hi"
    assert captions.lines[0].text == "hi text"
    assert captions.language_guessed is False


def test_default_audio_track_with_region_matches_base_language() -> None:
    api = FakeApi(auto_tracks("ar", "en", "hi"), original_language="en-US")
    assert fetch_lines(VID, api).language_code == "en"


def test_dubbed_video_prefers_human_track_in_original_language() -> None:
    tracks = [*auto_tracks("ar", "bn"), FakeTranscript("bn", False, snippets(("human", 0, 1)))]
    api = FakeApi(tracks, original_language="bn")
    captions = fetch_lines(VID, api)
    assert captions.lines[0].text == "human"
    assert captions.is_generated is False


@pytest.mark.parametrize(
    ("codes", "original", "chosen"),
    [
        (["ar", "en", "hi"], None, "en"),
        (["ar", "bn", "hi"], None, "hi"),
        (["ar", "de", "bn"], None, "bn"),
        (["ar", "de"], None, "ar"),
        # An original that has no track at all cannot be used either.
        (["ar", "en", "hi"], "ja", "en"),
    ],
)
def test_several_automatic_languages_without_audio_data_are_a_guess(
    codes: list[str], original: str | None, chosen: str
) -> None:
    captions = fetch_lines(VID, FakeApi(auto_tracks(*codes), original_language=original))
    assert captions.language_code == chosen
    assert captions.language_guessed is True


def test_one_automatic_language_is_not_a_guess_even_with_other_human_tracks() -> None:
    tracks = [FakeTranscript("en", False, snippets(("subs", 0, 1))), *auto_tracks("hi")]
    captions = fetch_lines(VID, FakeApi(tracks))
    assert captions.language_code == "hi"
    assert captions.language_guessed is False


def test_several_human_languages_alone_are_a_guess_but_one_is_not() -> None:
    def human(*codes: str) -> FakeApi:
        return FakeApi([FakeTranscript(c, False, snippets((c, 0, 1))) for c in codes])

    assert fetch_lines(VID, human("fr", "en")).language_guessed is True
    assert fetch_lines(VID, human("ja")).language_guessed is False


def test_requested_language_overrides_the_original() -> None:
    api = FakeApi(auto_tracks("ar", "en-US", "hi"), original_language="hi")
    captions = fetch_lines(VID, api, language="en")
    assert captions.language_code == "en-US"
    assert captions.language_guessed is False


def test_requested_language_missing_lists_available_languages() -> None:
    api = FakeApi(auto_tracks("ar", "en", "hi-IN"))
    with pytest.raises(LanguageNotAvailable) as caught:
        fetch_lines(VID, api, language="bn")
    assert str(caught.value) == "No captions in 'bn'. Available languages: ar, en, hi."


def test_original_audio_language_reads_the_live_shape() -> None:
    # Shape of the live reply for Vq4w8JAWjtE: the default index points into audioTracks.
    renderer = {
        "captionTracks": [],
        "audioTracks": [
            {"captionTrackIndices": [3, 0, 1], "audioTrackId": "ar.10"},
            {"captionTrackIndices": [3, 0, 1], "audioTrackId": "en-US.4"},
            {"captionTrackIndices": [3, 0, 1], "audioTrackId": "hi.10"},
        ],
        "defaultAudioTrackIndex": 1,
    }
    assert original_audio_language(renderer) == "en-US"


def audio(*track_ids: object, default: object = None) -> dict:
    tracks = [{"audioTrackId": i} if isinstance(i, str) else i for i in track_ids]
    renderer: dict = {"audioTracks": tracks}
    if default is not None:
        renderer["defaultAudioTrackIndex"] = default
    return renderer


def test_the_one_dot_4_track_beats_the_default_index() -> None:
    assert original_audio_language(audio("ar.10", "en-US.10", "hi.4", default=1)) == "hi"


def test_dot_4_track_is_used_without_a_default_index() -> None:
    assert original_audio_language(audio("ar.10", "bn.4")) == "bn"


@pytest.mark.parametrize(
    ("renderer", "expected"),
    [
        # No ".4" track: the default index decides.
        (audio("ar.10", "en-US.10", "hi.10", default=2), "hi"),
        # Several ".4" tracks: the ending tells nothing, so the default index decides.
        (audio("en.4", "hi.4", "ar.10", default=1), "hi"),
        (audio("en.4", "hi.4", default=0), "en"),
        # A ".4" track with no language before the dot is no help either.
        (audio(".4", "ar.10", "hi.10", default=2), "hi"),
        # Malformed IDs are skipped when looking for ".4".
        (audio({}, "bn.4", {"audioTrackId": 4}, "x", default=0), "bn"),
    ],
)
def test_without_exactly_one_usable_dot_4_track_the_default_index_decides(
    renderer: dict, expected: str
) -> None:
    assert original_audio_language(renderer) == expected


@pytest.mark.parametrize(
    "renderer",
    [
        {},
        {"audioTracks": None, "defaultAudioTrackIndex": 0},
        audio("en.10"),
        audio("en.4", "hi.4"),
        audio("en.10", default=1),
        audio("en.10", default=-1),
        audio("en.10", default="0"),
        audio({}, default=0),
        audio("en.10", "en.10", {"audioTrackId": None}, default=2),
        audio(["en.4"], default=0),
        audio("", default=0),
        audio(".10", default=0),
    ],
)
def test_original_audio_language_is_none_when_missing_or_malformed(renderer: dict) -> None:
    assert original_audio_language(renderer) is None


def test_no_tracks_raises_no_captions() -> None:
    with pytest.raises(NoCaptions):
        fetch_lines(VID, FakeApi([]))


def test_only_tags_raises_no_captions() -> None:
    api = FakeApi([FakeTranscript("en", True, snippets(("[Music]", 0.0, 1.0)))])
    with pytest.raises(NoCaptions):
        fetch_lines(VID, api)


@pytest.mark.parametrize(
    ("library_error", "ours"),
    [
        (yta.RequestBlocked(VID), TranscriptBlocked),
        (yta.IpBlocked(VID), TranscriptBlocked),
        (yta.TranscriptsDisabled(VID), NoCaptions),
        (yta.VideoUnavailable(VID), VideoUnavailable),
        (yta.VideoUnplayable(VID, "private", []), VideoUnavailable),
        (yta.InvalidVideoId(VID), VideoUnavailable),
        (yta.AgeRestricted(VID), VideoUnavailable),
        (yta.PoTokenRequired(VID), TranscriptBlocked),
        (ConnectionError("network down"), TranscriptError),
    ],
)
def test_library_errors_from_list_are_mapped(library_error: Exception, ours: type) -> None:
    with pytest.raises(ours) as caught:
        fetch_lines(VID, FakeApi(error=library_error))
    assert type(caught.value) is ours


def test_no_transcript_found_maps_to_no_captions() -> None:
    error = yta.NoTranscriptFound(VID, ["en"], FakeApi())  # type: ignore[arg-type]
    with pytest.raises(NoCaptions):
        fetch_lines(VID, FakeApi(error=error))


def test_errors_from_fetch_are_mapped_too() -> None:
    api = FakeApi([FakeTranscript("en", True, error=yta.IpBlocked(VID))])
    with pytest.raises(TranscriptBlocked):
        fetch_lines(VID, api)


# --- fetch_video_info ------------------------------------------------------------------------


def http_with(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_video_info_from_oembed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "www.youtube.com"
        assert request.url.path == "/oembed"
        assert request.url.params["url"] == f"https://www.youtube.com/watch?v={VID}"
        assert request.url.params["format"] == "json"
        return httpx.Response(200, json={"title": "Binary Search", "author_name": "CS Dojo"})

    assert fetch_video_info(VID, http_with(handler)) == VideoInfo(VID, "Binary Search", "CS Dojo")


@pytest.mark.parametrize(
    "handler",
    [
        lambda r: httpx.Response(404, text="Not Found"),
        lambda r: httpx.Response(200, text="<html>"),
        lambda r: httpx.Response(200, json=["not", "a", "dict"]),
        lambda r: httpx.Response(200, json={"title": "  ", "author_name": None}),
    ],
)
def test_video_info_falls_back_to_video_id(
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    assert fetch_video_info(VID, http_with(handler)) == VideoInfo(VID, VID, None)


def test_video_info_network_error_falls_back() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    assert fetch_video_info(VID, http_with(handler)).title == VID


# --- parse_uploaded --------------------------------------------------------------------------

SRT = """1
00:00:01,000 --> 00:00:04,500
Hello everyone

2
00:00:03,000 --> 00:00:06,000
सर्च एल्गोरिदम
दूसरी पंक्ति

3
01:02:03,250 --> 01:02:05,000
বাইনারি সার্চ
"""


def test_parse_srt_with_hours_and_overlap() -> None:
    lines = parse_uploaded(SRT)
    assert lines == (
        Line(idx=0, start=1.0, end=3.0, text="Hello everyone"),
        Line(idx=1, start=3.0, end=6.0, text="सर्च एल्गोरिदम दूसरी पंक्ति"),
        Line(idx=2, start=3723.25, end=3725.0, text="বাইনারি সার্চ"),
    )


def test_parse_srt_with_windows_line_endings_and_bom() -> None:
    lines = parse_uploaded("\ufeff" + SRT.replace("\n", "\r\n"))
    assert len(lines) == 3
    assert lines[2].start == 3723.25


VTT = """WEBVTT
Kind: captions
Language: en

NOTE this is a comment

intro
00:00.500 --> 00:02.000 align:start position:0%
<v Speaker>Welcome to the <b>course</b>

00:00:02.000 --> 00:00:04.000 align:start position:0%
Welcome to the course
today<00:00:02.500><c> we</c><00:00:03.000><c> learn</c>

00:00:04.000 --> 00:00:04.010 align:start position:0%
today we learn

1:00:00.000 --> 1:00:01.000
[Music]

1:00:01.000 --> 1:00:02.000
সার্চ কি
"""


def test_parse_vtt_with_settings_inline_tags_and_rolling_repeats() -> None:
    lines = parse_uploaded(VTT)
    assert lines == (
        Line(idx=0, start=0.5, end=2.0, text="Welcome to the course"),
        Line(idx=1, start=2.0, end=4.0, text="today we learn"),
        Line(idx=2, start=3601.0, end=3602.0, text="সার্চ কি"),
    )


PANEL = """0:00
hello and welcome
0:07
7 seconds
binary search kaise
kaam karta hai
1:05
सर्च एल्गोरिदम
1:02:03
বাইনারি সার্চ
"""


def test_parse_show_transcript_panel_with_hours() -> None:
    lines = parse_uploaded(PANEL)
    assert lines == (
        Line(idx=0, start=0.0, end=7.0, text="hello and welcome"),
        Line(idx=1, start=7.0, end=65.0, text="binary search kaise kaam karta hai"),
        Line(idx=2, start=65.0, end=3723.0, text="सर्च एल्गोरिदम"),
        Line(idx=3, start=3723.0, end=3728.0, text="বাইনারি সার্চ"),
    )


def test_panel_skips_spoken_time_labels() -> None:
    text = "1:05\n1 minute, 5 seconds\nhello\n2:00\n2 minutes\nbye\n"
    assert [line.text for line in parse_uploaded(text)] == ["hello", "bye"]


# Copied from a real "Show transcript" panel: time, spoken time and words share one row.
REAL_PANEL = """Chapter 1: Introduction: what is an AI Forward Deployed Engineer?
0:000 secondsHello everyone. In this video, we are going to discuss about one of the most interesting emerging career opportunities in artificial intelligence
0:088 secondsfor 2027 and that is AI forward deployed engineer commonly known as AIFD.
0:1515 secondsCompanies such as OpenAI, Anthropic, Data Bricks and several other AI organization are actively hiring engineers for forward deployed roles.
0:2525 secondsBut what exactly is this role all about? Is it a generative AI engineering role?
0:2929 secondsIs it a software developer role? Or is it a solution architect role? Or is it a combination of all these specific roles?
Chapter 2: Why companies struggle to turn AI into business value
0:3636 secondsOver the past few years, we have seen companies investing heavily [snorts] in artificial intelligence. They have developed rag application, AI agent,
0:4444 secondschat bots and multiple proof of concepts. But one of the major challenges currently organization are facing that how to convert these amazing
0:5353 secondsAI experiments into actual business values. Developing an AI application currently has become very very easy. But
1:021 minute, 2 secondsidentifying the right business problem, integrating AI with the existing enterprise system, deploying it securely
1:091 minute, 9 secondsand ensuring it that company employees actually use it as an entirely different challenge and this is exactly where the
1:181 minute, 18 secondsAI forward deployed engineer comes into the picture. In this video, we are going to understand about the AIFD role
1:261 minute, 26 secondsaltogether. What company expects from this role, what technical skills you should learn and how you can prepare yourself for the opportunities in 2027.
"""  # noqa: E501


def test_parse_real_glued_panel_copy() -> None:
    lines = parse_uploaded(REAL_PANEL)
    starts = [0, 8, 15, 25, 29, 36, 44, 53, 62, 69, 78, 86]
    assert [line.start for line in lines] == starts
    assert [line.end for line in lines] == starts[1:] + [91]
    assert [line.idx for line in lines] == list(range(12))
    assert lines[0].text.startswith("Hello everyone. In this video")
    assert (
        lines[1].text == "for 2027 and that is AI forward deployed engineer commonly known as AIFD."
    )
    assert lines[4].text.endswith("combination of all these specific roles?")
    assert "investing heavily in artificial intelligence" in lines[5].text
    assert lines[8].text.startswith("identifying the right business problem")
    assert lines[11].text.endswith("opportunities in 2027.")
    assert not any("Chapter" in line.text or "seconds" in line.text for line in lines)


@pytest.mark.parametrize(
    ("row", "start", "text"),
    [
        ("0:011 secondso far so good", 1.0, "so far so good"),
        ("1:001 minuteokay", 60.0, "okay"),
        ("1:001 minute, 0 secondsokay", 60.0, "okay"),
        ("10:0510 minutes, 5 seconds5 is a number", 605.0, "5 is a number"),
        ("1:02:031 hour, 2 minutes, 3 secondsसर्च एल्गोरिदम", 3723.0, "सर्च एल्गोरिदम"),
        ("1:00:051 hour, 5 secondsবাইনারি সার্চ", 3605.0, "বাইনারি সার্চ"),
    ],
)
def test_glued_panel_rows_split_at_the_spoken_time(row: str, start: float, text: str) -> None:
    lines = parse_uploaded(f"Chapter 1: Intro\n{row}\n")
    assert len(lines) == 1
    assert (lines[0].start, lines[0].text) == (start, text)


def test_split_panel_text_row_that_starts_with_a_time_is_kept_as_words() -> None:
    text = "0:00\n10:30 is when class starts\n0:05\nnext\n"
    assert [line.text for line in parse_uploaded(text)] == ["10:30 is when class starts", "next"]


@pytest.mark.parametrize("text", ["", "   \n\n", "just some words\nwithout times", "WEBVTT\n\n"])
def test_unreadable_upload_raises(text: str) -> None:
    with pytest.raises(UnreadableUpload):
        parse_uploaded(text)


def test_a_long_run_of_digits_or_brackets_is_read_at_once() -> None:
    """A pattern with an open-ended repeat would need hours here, and freeze the server."""
    with pytest.raises(UnreadableUpload):
        parse_uploaded("-->\n" + "1" * 2_000_000)
    with pytest.raises(UnreadableUpload):
        parse_uploaded("1" * 400 + ":00:00\nhi")
    [line] = parse_uploaded("00:01.000 --> 00:02.000\n" + "<" * 2_000_000)
    assert line.start == 1.0


def test_times_past_twelve_hours_are_refused() -> None:
    assert len(parse_uploaded("0:00\na\n12:00:00\nb")) == 2
    with pytest.raises(UnreadableUpload, match="12 hours"):
        parse_uploaded("0:00\na\n12:00:01\nb")


# --- cli helper ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "shown"), [(0, "0:00"), (65.9, "1:05"), (3600, "1:00:00"), (3723.4, "1:02:03")]
)
def test_clock(seconds: float, shown: str) -> None:
    assert clock(seconds) == shown
