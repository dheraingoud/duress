"""Stream checker and gateway tests against a fake upstream."""
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from duress.checker import StreamChecker
from duress.gateway import Gateway, create_app
from duress.traces import Traces

SCHEMA = {
    "type": "object",
    "properties": {"mood": {"enum": ["good", "bad"]}, "day": {"type": "string", "format": "date"}},
    "required": ["mood"], "additionalProperties": False,
}
GOOD = '{"mood": "good"}'


def feed(text, size=1):
    checker = StreamChecker(SCHEMA)
    for start in range(0, len(text), size):
        if cut := checker.feed(text[start:start + size]):
            return checker, cut
    return checker, checker.finish()


@pytest.mark.parametrize("size", [1, 3, 200])
@pytest.mark.parametrize("text", [GOOD, f"\n{GOOD}\n", f"```json\n{GOOD}\n```", f"```\n{GOOD}```\nHope it helps {{}}"])
def test_checker_accepts_wrapped_replies(text, size):
    checker, cut = feed(text, size)
    assert cut is None and json.loads(checker.text) == {"mood": "good"}


def test_checker_cuts_at_the_first_impossible_character():
    _, cut = feed('{"mood": "great", "day": "2026-01-01"}')
    assert (cut.written, cut.got) == ('{"mood": "g', "r")
    assert "o" in cut.expected


def test_checker_reports_unfinished_and_bad_formats():
    assert feed('{"mood": "good"')[1].got == "end of reply"
    assert "format" in feed('{"mood": "good", "day": "someday"}')[1].expected


class Upstream:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.bodies = []
        self.headers = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.bodies.append(body)
        self.headers.append(request.headers)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        if not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})
        events = [{"id": "x", "choices": [{"delta": {"content": reply[i:i + 4]}}]} for i in range(0, len(reply), 4)]
        events.append({"id": "x", "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"total_tokens": 9, "cost": 0.5}})
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + ": note\n\ndata: [DONE]\n\n")


def gateway(*replies, **options):
    upstream = Upstream(*replies)
    client = httpx.AsyncClient(base_url="http://fake/v1", transport=httpx.MockTransport(upstream))
    traces = Traces(":memory:", keep_content=options.pop("keep_content", True))
    app = create_app(Gateway(client, traces, options.pop("api_key", "secret-key"), 0.0))
    return upstream, traces, TestClient(app, base_url="http://localhost")


def ask(client, schema=SCHEMA, headers=None, **extra):
    response_format = {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}} if schema else None
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "response_format": response_format, **extra}
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_valid_reply_passes_and_is_traced():
    _, traces, client = gateway(f"```json\n{GOOD}\n```")
    answer = ask(client).json()
    assert answer["choices"][0]["message"]["content"] == GOOD
    assert answer["duress"]["status"] == "ok"
    trace = traces.latest()[0]
    assert (trace["status"], trace["tokens"], trace["cost"]) == ("ok", 9, 0.5)


def test_broken_reply_is_retried_with_the_reason():
    upstream, traces, client = gateway('{"mood": "great"}', GOOD)
    answer = ask(client).json()
    assert answer["duress"] == {"status": "repaired", "attempts": 2, "trace": 1}
    assert "broke the required JSON schema" in upstream.bodies[1]["messages"][-1]["content"]
    assert traces.latest()[0]["cuts"][0]["got"] == "r"


def test_gives_up_after_three_attempts():
    _, traces, client = gateway(*['{"mood": "great"}'] * 3)
    assert ask(client).status_code == 422
    assert traces.latest()[0]["status"] == "broken"


def test_live_stream_ends_with_an_error_event():
    _, traces, client = gateway('{"mood": "great"}')
    text = ask(client, stream=True).text
    assert "duress_schema_broken" in text and "great" not in text and text.endswith("data: [DONE]\n\n")
    assert traces.latest()[0]["status"] == "broken"


def test_live_stream_passes_valid_replies():
    _, traces, client = gateway(GOOD)
    assert "error" not in ask(client, stream=True).text
    assert traces.latest()[0]["status"] == "ok"


def test_fenced_live_stream_reaches_the_client_as_plain_json():
    _, _, client = gateway(f"```json\n{GOOD}\n```\nHope that helps!")
    events = [line[6:] for line in ask(client, stream=True).text.splitlines() if line.startswith("data: {")]
    text = "".join(c["delta"].get("content", "") for e in events for c in json.loads(e)["choices"])
    assert json.loads(text) == {"mood": "good"}


def test_extra_keys_are_kept_when_the_schema_allows_them():
    _, _, client = gateway('{"extra": [1], "mood": "good"}')
    open_schema = {key: value for key, value in SCHEMA.items() if key != "additionalProperties"}
    assert ask(client, schema=open_schema).json()["duress"]["status"] == "ok"


@pytest.mark.parametrize("failure, status", [(httpx.ReadTimeout("slow"), 504), (httpx.ConnectError("down"), 502)])
def test_unreachable_provider_is_reported_and_traced(failure, status):
    _, traces, client = gateway(failure)
    assert ask(client).status_code == status
    assert traces.latest()[0]["status"] == "error"


def test_no_schema_and_unsupported_schema_pass_unchecked():
    _, traces, client = gateway("plain words", "plain words")
    assert ask(client, schema=None).json()["choices"][0]["message"]["content"] == "plain words"
    assert ask(client, schema={"type": "object", "properties": {"a": {"type": "nonsense"}}}).json()["duress"]["status"] == "unchecked"


def test_upstream_errors_keep_their_status():
    _, traces, client = gateway(httpx.Response(401, text="bad key"))
    assert ask(client).status_code == 401
    assert traces.latest()[0]["status"] == "error"


def test_probe_records_forced_fields():
    _, traces, client = gateway(GOOD, '{"mood": "sarcastic"}')
    with client:
        ask(client, headers={"x-duress-probe": "1"})
        for _ in range(50):
            if traces.latest()[0]["forced"]:
                break
            time.sleep(0.02)
    assert traces.latest()[0]["forced"] == {"mood": {"rate": 1.0, "wanted": [["sarcastic", 1]]}}


def test_key_is_sent_upstream_but_never_stored():
    upstream, traces, client = gateway(GOOD)
    ask(client)
    assert upstream.headers[0]["authorization"] == "Bearer secret-key"
    assert "secret-key" not in "\n".join(traces.database.iterdump())


def test_no_content_mode_stores_no_text():
    _, traces, client = gateway('{"mood": "great"}', GOOD, keep_content=False)
    ask(client)
    dump = "\n".join(traces.database.iterdump())
    assert "mood" not in dump and '"hi"' not in dump


def test_other_sites_cannot_use_the_gateway():
    _, _, client = gateway(GOOD)
    assert client.get("/api/traces", headers={"host": "evil.example"}).status_code == 400
    assert client.post("/v1/chat/completions", content="{}", headers={"content-type": "text/plain"}).status_code == 415
