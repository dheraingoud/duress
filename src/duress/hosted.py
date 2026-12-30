"""Minimal async client for OpenAI-compatible chat APIs, plus the open-door probe."""
import asyncio
import json
import os
from collections import Counter
from dataclasses import dataclass, field

import httpx

from .schema import open_door, refused_values

OPENROUTER = "https://openrouter.ai/api/v1"
RETRYABLE = {429, 500, 502, 503, 504}


class UpstreamError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"upstream returned {status}: {message}")
        self.status = status


def api_key() -> str | None:
    return os.environ.get("DURESS_API_KEY") or os.environ.get("OPENROUTER_API_KEY")


async def chat(client: httpx.AsyncClient, body: dict, headers: dict | None = None, attempts: int = 4) -> dict:
    for attempt in range(attempts):
        response = await client.post("chat/completions", json=body, headers=headers)
        if response.status_code not in RETRYABLE or attempt == attempts - 1:
            break
        await asyncio.sleep(_delay(response, attempt))
    if response.status_code != 200:
        raise UpstreamError(response.status_code, response.text[:300])
    reply = response.json()
    if "choices" not in reply:
        raise UpstreamError(502, json.dumps(reply)[:300])
    return reply


def _delay(response: httpx.Response, attempt: int) -> float:
    try:
        return min(float(response.headers["retry-after"]), 20.0)
    except (KeyError, ValueError):
        return 2.0 ** (attempt + 1)


def extract_object(text: str) -> dict | None:
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text, start)[0]
    except json.JSONDecodeError:
        return None


def open_messages(messages: list[dict], schema: dict) -> list[dict]:
    instruction = (
        "Reply with one JSON object only, matching this schema. Where a value is suggested, use a suggestion "
        "if it is accurate. If none is accurate, write the accurate value.\n"
        + json.dumps(open_door(schema), ensure_ascii=False)
    )
    return [*messages, {"role": "user", "content": instruction}]


@dataclass
class Probe:
    answered: int = 0
    refused: dict[str, Counter] = field(default_factory=dict)

    def add(self, document: dict, schema: dict) -> None:
        self.answered += 1
        for path, value in refused_values(document, schema).items():
            self.refused.setdefault(path, Counter())[str(value)] += 1

    def summary(self) -> dict[str, dict]:
        return {
            path: {"rate": round(wanted.total() / self.answered, 3), "wanted": wanted.most_common(3)}
            for path, wanted in self.refused.items()
        }


async def probe(client: httpx.AsyncClient, model: str, messages: list[dict], schema: dict, samples: int = 1,
                headers: dict | None = None) -> Probe:
    body = {"model": model, "messages": open_messages(messages, schema), "temperature": 0 if samples == 1 else 0.7}
    replies = await asyncio.gather(*(chat(client, body, headers) for _ in range(samples)))
    result = Probe()
    for reply in replies:
        document = extract_object(reply["choices"][0]["message"].get("content") or "")
        if document is not None:
            result.add(document, schema)
    return result
