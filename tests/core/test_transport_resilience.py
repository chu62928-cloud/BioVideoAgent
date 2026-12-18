import json
from types import SimpleNamespace

import httpx
import openai
import pytest
import requests

from biovideoagent.retrieval.textbook_discovery import OpenStaxCatalog
from biovideoagent.models.gateway import CallLedger


def test_model_transport_retries_transient_connection_error_then_succeeds(tmp_path):
    delays = []
    ledger = CallLedger(tmp_path, deepseek_limit=1, sleep_fn=delays.append)
    errors = iter([openai.APIConnectionError(request=httpx.Request("POST", "https://example.org")),
                   httpx.RemoteProtocolError("disconnected"), None])
    call_ids = []

    def send(call_id):
        call_ids.append(call_id)
        error = next(errors)
        if error:
            raise error
        return "result", {"total_tokens": 7}, {}

    assert ledger.call("deepseek", "fact_review", None, {}, send) == "result"
    row, = json.loads(ledger.path.read_text())
    assert row["status"] == "ok" and row["transport_retries"] == 2
    assert [item["error_type"] for item in row["transport_errors"]] == [
        "APIConnectionError", "RemoteProtocolError"]
    assert len(set(call_ids)) == 1
    assert ledger.remaining("deepseek") == 0
    assert all(base <= delay < base + .5 for base, delay in zip((2, 4), delays))
    assert len(delays) == 2


def test_model_transport_does_not_retry_auth_or_bad_request(tmp_path):
    for status in (400, 401):
        ledger = CallLedger(tmp_path / str(status), sleep_fn=lambda _: pytest.fail("Unexpected retry"))
        request = httpx.Request("POST", "https://example.org")
        reply = httpx.Response(status, request=request)
        error = openai.APIStatusError("Rejected", response=reply, body=None)

        def send(_):
            raise error

        with pytest.raises(openai.APIStatusError):
            ledger.call("qwen", "l1_review", "scene_01", {}, send)
        row, = json.loads(ledger.path.read_text())
        assert row["http_status"] == status and row["status"] == "error"
        assert row["transport_retries"] == 0


def test_openstax_toc_shared_cache_and_read_timeout_retry(tmp_path, monkeypatch):
    shared = tmp_path / "shared" / "toc.json"
    monkeypatch.setenv("BIOVIDEO_TOC_CACHE", str(shared))
    books = {"generic": "Generic book", "other": "Other book"}
    delays, calls = [], []

    def fetch(url):
        calls.append(url)
        if len(calls) == 1:
            raise requests.ReadTimeout("transient")
        tree = {"title": "Book", "contents": [{"title": "A mechanism", "slug": "1-1-a-mechanism"}]}
        return SimpleNamespace(text="<script>" + json.dumps({"content": {"book": {"tree": tree}}}) + "</script>")

    first = OpenStaxCatalog(tmp_path / "task1", fetch, books=books, sleep_fn=delays.append)
    rows, errors = first.discover()
    assert len(rows) == 2 and not errors
    assert len(delays) == 1 and 2 <= delays[0] < 2.5 and len(calls) == 3
    assert shared.is_file()

    def forbidden(_):
        pytest.fail("A complete shared cache should require no network access")

    second = OpenStaxCatalog(tmp_path / "task2", forbidden, books=books, sleep_fn=delays.append)
    assert second.discover() == (rows, [])
    expanded = OpenStaxCatalog(tmp_path / "task3", fetch, books=books | {"extra": "Extra"}, sleep_fn=delays.append)
    assert len(expanded.discover()[0]) == 3
    assert len(calls) == 4 and "/extra/" in calls[-1]


@pytest.mark.parametrize("retry_valid", [True, False])
def test_conflicting_storyboard_verdict_rechecks_same_board(tmp_path, monkeypatch, retry_valid):
    from biovideoagent.models.gateway import PhaseModels
    import biovideoagent.models.clients.client as gpt_request

    for name in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
        monkeypatch.setenv(name, "unit-test")
    verdict = '{"decision":"PASS","blocker_issues":[]}'
    ambiguous = '{"decision":"REVISE","blocker_issues":["direction"]}\n' + verdict
    prompts = []

    def send(prompt, **kwargs):
        prompts.append(kwargs["chat_options"]["messages"])
        content = verdict if len(prompts) == 2 and retry_valid else ambiguous
        choices = [SimpleNamespace(message=SimpleNamespace(content=content))]
        return SimpleNamespace(choices=choices, model="fixture"), {}

    monkeypatch.setattr(gpt_request, "request_deepseek_token", send)
    models = PhaseModels(tmp_path, 2)
    args = ("scene_plan_review", "Audit", {"scene_id": "unchanged"})
    if retry_valid:
        assert models.ask(*args) == models.ask(*args) == json.loads(verdict)
    else:
        with pytest.raises(ValueError, match="one valid verdict"):
            models.ask(*args)
        assert not list(models.root.glob("text_*.json"))
    assert len(prompts) == 2
    first, retry = prompts
    assert [m["role"] for m in retry] == ["system", "user"]
    assert retry[0]["content"].startswith(first[0]["content"])
    assert "Repair only" in retry[0]["content"] and "direction" not in retry[0]["content"]
    payload = json.loads(retry[1]["content"].split("\n", 1)[1])
    assert payload["scene_id"] == "unchanged" and payload["format_repair"]["previous_output"] == ambiguous
