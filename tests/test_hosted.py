"""Hosted probe and lint tests against a fake upstream."""
import asyncio
import json

import httpx

from duress import hosted
from duress.hosted import chat, extract_object, probe
from duress.lint import lint

SCHEMA = {"type": "object", "properties": {"mood": {"enum": ["good", "bad"]}}, "required": ["mood"]}


def reply(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def client(handler):
    return httpx.AsyncClient(base_url="http://fake/v1", transport=httpx.MockTransport(handler))


def test_extract_object_handles_fences_and_noise():
    assert extract_object('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_object("no json") is None
    assert extract_object('{"a": ') is None


def test_probe_reports_what_the_schema_refused():
    async def run():
        async with client(lambda request: reply('{"mood": "sarcastic"}')) as upstream:
            return await probe(upstream, "m", [{"role": "user", "content": "hi"}], SCHEMA)

    assert asyncio.run(run()).summary() == {"mood": {"rate": 1.0, "wanted": [("sarcastic", 1)]}}


def test_chat_retries_when_rate_limited(monkeypatch):
    monkeypatch.setattr(hosted, "_delay", lambda response, attempt: 0)
    answers = iter([httpx.Response(429), httpx.Response(429), reply("ok")])

    async def run():
        async with client(lambda request: next(answers)) as upstream:
            return await chat(upstream, {})

    assert asyncio.run(run())["choices"][0]["message"]["content"] == "ok"


def test_lint_counts_prompts_and_reports_skips():
    def handler(request):
        prompt = json.loads(request.content)["messages"][0]["content"]
        return {"a": reply('{"mood": "good"}'), "b": reply('{"mood": "mixed"}'),
                "c": reply("cannot"), "d": httpx.Response(401, text="bad key")}[prompt]

    async def run():
        async with client(handler) as upstream:
            return await lint(upstream, "m", SCHEMA, ["a", "b", "c", "d"])

    report = asyncio.run(run())
    assert report.checked == 2 and len(report.skipped) == 2
    assert [(f.path, f.forced, f.prompts, f.wanted) for f in report.findings] == [("mood", 1, 2, [("mixed", 1)])]
