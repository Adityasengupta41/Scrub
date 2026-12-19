import httpx
import pytest

from ytrag.cli import CheckResult, run_doctor
from ytrag.clients import EMBED_DIM
from ytrag.config import Settings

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
