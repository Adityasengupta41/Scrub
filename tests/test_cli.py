from collections.abc import Iterator

import httpx
import pytest
from fakes import World

from ytrag.cli import RESTART_NOTE, CheckResult, main, run_doctor
from ytrag.clients import EMBED_DIM
from ytrag.config import Settings
from ytrag.models import Captions, Line, VideoInfo
from ytrag.service import ask

KEYS = {
    "groq_api_key": "gsk-secret",
    "cloudflare_account_id": "acct-secret",
    "cloudflare_api_token": "cf-secret",
    "jina_api_key": "jina-secret",
}


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {**KEYS, "qdrant_mode": "local"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def groq_models(*ids: str) -> dict:
    data = [{"id": i, "object": "model", "created": 0, "owned_by": "x"} for i in ids]
    return {"object": "list", "data": data}


def fake_providers(groq_response: httpx.Response) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.cloudflare.com":
            return httpx.Response(200, json={"result": {"data": [[0.0] * EMBED_DIM]}})
        if host == "api.jina.ai":
            results = [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.4}]
            return httpx.Response(200, json={"results": results})
        if host == "api.groq.com":
            assert request.url.path == "/openai/v1/models"
            return groq_response
        raise AssertionError(f"unexpected host {host}")

    return httpx.Client(transport=httpx.MockTransport(handler))


def by_name(results: list[CheckResult]) -> dict[str, CheckResult]:
    return {r.name: r for r in results}


def test_all_ok_in_local_mode_and_qdrant_cloud_skipped() -> None:
    http = fake_providers(httpx.Response(200, json=groq_models("openai/gpt-oss-120b")))
    results = by_name(run_doctor(make_settings(), http))
    assert results["Cloudflare"].status == "OK"
    assert results["Cloudflare"].detail == "1024-number vector"
    assert results["Jina"].status == "OK"
    assert results["Groq"].status == "OK"
    assert results["Qdrant Cloud"].status == "SKIPPED"


def test_missing_key_fails_that_check_only_and_names_variable() -> None:
    http = fake_providers(httpx.Response(200, json=groq_models("openai/gpt-oss-120b")))
    results = by_name(run_doctor(make_settings(jina_api_key=None), http))
    assert results["Jina"].status == "FAIL"
    assert "JINA_API_KEY is not set" in results["Jina"].detail
    assert results["Cloudflare"].status == "OK"
    assert results["Groq"].status == "OK"


def test_groq_model_missing_from_list_fails() -> None:
    http = fake_providers(httpx.Response(200, json=groq_models("llama-3.1-8b-instant")))
    results = by_name(run_doctor(make_settings(), http))
    assert results["Groq"].status == "FAIL"
    assert "openai/gpt-oss-120b" in results["Groq"].detail


@pytest.mark.parametrize("status", [401, 500])
def test_groq_http_error_fails_without_leaking_keys(status: int) -> None:
    error = {"error": {"message": "Invalid API Key", "type": "invalid_request_error"}}
    http = fake_providers(httpx.Response(status, json=error))
    results = run_doctor(make_settings(), http)
    groq_result = by_name(results)["Groq"]
    assert groq_result.status == "FAIL"
    assert str(status) in groq_result.detail
    for result in results:
        for secret in KEYS.values():
            assert secret not in result.detail


VIDEO = "aaaaaaaaaaa"
OTHER = "bbbbbbbbbbb"


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    """Two indexed videos with one cached answer each, opened by the command."""
    made = World()
    for video_id in (VIDEO, OTHER):
        made.index(video_id)
        ask(made.services, video_id, "What is a loop?")
    monkeypatch.setattr("ytrag.cli.load_settings", make_settings)
    monkeypatch.setattr("ytrag.cli.open_client", lambda settings: made.client)
    monkeypatch.setattr(made.client, "close", lambda: None)  # so the test can look afterwards
    yield made
    monkeypatch.undo()
    made.close()


def stored(world: World, video_id: str) -> tuple[int, int]:
    return world.services.store.count(video_id), world.services.cache.count(video_id)


def test_forget_deletes_one_video_after_a_yes(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert stored(world, VIDEO) == (1, 1)
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    assert main(["forget", f"https://youtu.be/{VIDEO}"]) == 0
    assert stored(world, VIDEO) == (0, 0)
    assert stored(world, OTHER) == (1, 1)
    shown = capsys.readouterr().out
    assert "Binary Search" in shown
    assert "1 chunks, 1 cached answers" in shown


@pytest.mark.parametrize("reply", ["no", "", "y"])
def test_forget_deletes_nothing_without_a_yes(
    world: World, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt: reply)
    assert main(["forget", VIDEO]) == 1
    assert stored(world, VIDEO) == (1, 1)


def test_forget_without_a_terminal_deletes_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_terminal(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_terminal)
    assert main(["forget", VIDEO]) == 1
    assert stored(world, VIDEO) == (1, 1)


def test_forget_an_unknown_video_asks_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected(prompt: str) -> str:
        raise AssertionError("no question expected")

    monkeypatch.setattr("builtins.input", unexpected)
    assert main(["forget", "ccccccccccc"]) == 1
    assert "Nothing is stored" in capsys.readouterr().out


@pytest.fixture
def youtube(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hindi captions for every video, without the network."""
    captions = Captions("hi", True, False, (Line(0, 0.0, 4.0, "hello"),))
    monkeypatch.setattr("ytrag.ingest.fetch_lines", lambda *args: captions)
    monkeypatch.setattr("ytrag.ingest.fetch_video_info", lambda v, http: VideoInfo(v, "T", None))
    monkeypatch.setattr("ytrag.cli.CloudflareEmbedder", lambda *args: world.embedder)


def use_cloud_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = make_settings(
        qdrant_mode="cloud", qdrant_url="https://qdrant.invalid", qdrant_api_key="qdrant-secret"
    )
    monkeypatch.setattr("ytrag.cli.load_settings", lambda: cloud)


@pytest.mark.parametrize("cloud", [True, False])
def test_replacing_a_video_drops_its_answers_and_says_to_restart_the_live_site(
    world: World,
    youtube: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cloud: bool,
) -> None:
    if cloud:
        use_cloud_mode(monkeypatch)
    assert main(["add", VIDEO, "--lang", "hi"]) == 0
    assert stored(world, VIDEO) == (1, 0)
    assert stored(world, OTHER) == (1, 1)
    assert capsys.readouterr().out.count(RESTART_NOTE + "\n") == (1 if cloud else 0)


def test_adding_a_new_or_unchanged_video_does_not_mention_a_restart(
    world: World,
    youtube: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use_cloud_mode(monkeypatch)
    assert main(["add", "ccccccccccc"]) == 0
    assert main(["add", VIDEO]) == 0
    assert stored(world, VIDEO) == (1, 1)
    assert "restart" not in capsys.readouterr().out


@pytest.mark.parametrize(("cloud", "reply", "notes"), [(1, "yes", 1), (1, "no", 0), (0, "yes", 0)])
def test_forget_says_to_restart_the_live_site(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cloud: int,
    reply: str,
    notes: int,
) -> None:
    if cloud:
        use_cloud_mode(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt: reply)
    main(["forget", VIDEO])
    assert capsys.readouterr().out.count(RESTART_NOTE + "\n") == notes
