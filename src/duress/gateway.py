"""OpenAI-compatible proxy that cuts replies at the first impossible byte, retries, and records traces."""
import asyncio
import json
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .checker import Cut, StreamChecker
from .engine import SchemaError
from .hosted import RETRYABLE, UpstreamError, _delay, probe
from .traces import Traces

ATTEMPTS = 3
DASHBOARD = Path(__file__).parent / "dashboard.html"


@dataclass
class Exchange:
    body: dict
    schema: dict | None
    headers: dict
    want_probe: bool
    started: float = field(default_factory=time.perf_counter)
    cuts: list[Cut] = field(default_factory=list)
    tokens: int = 0
    cost: float = 0.0

    def count(self, usage: dict | None) -> None:
        self.tokens += (usage or {}).get("total_tokens") or 0
        self.cost += (usage or {}).get("cost") or 0.0


class Gateway:
    def __init__(self, client: httpx.AsyncClient, traces: Traces, api_key: str | None, probe_rate: float):
        self.client = client
        self.traces = traces
        self.api_key = api_key
        self.probe_rate = probe_rate
        self.background: set[asyncio.Task] = set()

    def exchange(self, body: dict, request: Request) -> Exchange:
        authorization = f"Bearer {self.api_key}" if self.api_key else request.headers.get("authorization", "")
        schema = _json_schema(body)
        want_probe = schema is not None and (
            request.headers.get("x-duress-probe") == "1" or random.random() < self.probe_rate
        )
        return Exchange(body, schema, {"Authorization": authorization}, want_probe)

    async def deltas(self, exchange: Exchange, body: dict) -> AsyncIterator[dict]:
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        for attempt in range(ATTEMPTS):
            async with self.client.stream("POST", "chat/completions", json=body, headers=exchange.headers) as response:
                if response.status_code == 200:
                    async for line in response.aiter_lines():
                        if line.startswith("data:") and line[5:].strip() != "[DONE]":
                            event = json.loads(line[5:])
                            if "error" in event:
                                raise UpstreamError(502, json.dumps(event["error"])[:300])
                            exchange.count(event.get("usage"))
                            yield event
                    return
                await response.aread()
                if response.status_code not in RETRYABLE or attempt == ATTEMPTS - 1:
                    raise UpstreamError(response.status_code, response.text[:300])
                delay = _delay(response, attempt)
            await asyncio.sleep(delay)

    async def complete(self, exchange: Exchange) -> dict:
        body = exchange.body
        for attempt in range(1, ATTEMPTS + 1):
            checker = _checker(exchange.schema)
            text, last, cut, finish_reason = "", {}, None, None
            async for event in self.deltas(exchange, body):
                last = event
                for choice in event.get("choices", []):
                    finish_reason = choice.get("finish_reason") or finish_reason
                    piece = (choice.get("delta") or {}).get("content") or ""
                    text += piece
                    cut = checker.feed(piece) if checker else None
                if cut:
                    break
            cut = cut or (checker.finish() if checker else None)
            if not cut:
                status = "unchecked" if not checker else "repaired" if attempt > 1 else "ok"
                reply = checker.text.strip() if checker else text
                trace_id = self.record(exchange, status, attempt, reply)
                return _completion(last, reply, finish_reason, {"status": status, "attempts": attempt, "trace": trace_id})
            exchange.cuts.append(cut)
            note = f"Your last reply broke the required JSON schema: {cut}. Reply again with the JSON object only."
            body = {**exchange.body, "messages": [*exchange.body["messages"], {"role": "user", "content": note}]}
        self.record(exchange, "broken", ATTEMPTS, exchange.cuts[-1].written)
        raise HTTPException(422, f"no valid reply after {ATTEMPTS} attempts: {exchange.cuts[-1]}")

    async def stream(self, exchange: Exchange) -> AsyncIterator[str]:
        checker = _checker(exchange.schema)
        text, status = "", "ok" if checker else "unchecked"
        try:
            async for event in self.deltas(exchange, exchange.body):
                cut = None
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    if checker and piece:
                        accepted = len(checker.text)
                        cut = checker.feed(piece)
                        piece = delta["content"] = checker.text[accepted:]
                    text += piece
                if cut:
                    exchange.cuts.append(cut)
                    break
                yield _event(event)
            if checker and not exchange.cuts and (cut := checker.finish()):
                exchange.cuts.append(cut)
            if exchange.cuts:
                status = "broken"
                yield _event({"error": {"type": "duress_schema_broken", "message": str(exchange.cuts[0])}})
        except (UpstreamError, httpx.HTTPError) as error:
            status = "error"
            yield _event({"error": {"type": "upstream_error", "message": str(error)}})
        self.record(exchange, status, 1, text)
        yield "data: [DONE]\n\n"

    def record(self, exchange: Exchange, status: str, attempts: int, reply: str | None) -> int:
        trace_id = self.traces.add(
            model=exchange.body.get("model"), status=status, attempts=attempts,
            latency_ms=round((time.perf_counter() - exchange.started) * 1000),
            tokens=exchange.tokens, cost=exchange.cost,
            request=exchange.body["messages"], reply=reply, cuts=[cut.as_dict() for cut in exchange.cuts],
        )
        if exchange.want_probe and status in ("ok", "repaired"):
            task = asyncio.create_task(self.probe(exchange, trace_id))
            self.background.add(task)
            task.add_done_callback(self.background.discard)
        return trace_id

    async def probe(self, exchange: Exchange, trace_id: int) -> None:
        try:
            found = await probe(self.client, exchange.body["model"], exchange.body["messages"], exchange.schema,
                                headers=exchange.headers)
        except (UpstreamError, httpx.HTTPError):
            return
        if found.answered:
            self.traces.set_forced(trace_id, found.summary())


def _json_schema(body: dict) -> dict | None:
    response_format = body.get("response_format") or {}
    return (response_format.get("json_schema") or {}).get("schema")


def _checker(schema: dict | None) -> StreamChecker | None:
    if schema is None or schema.get("type") != "object":
        return None
    try:
        return StreamChecker(schema)
    except SchemaError:
        return None


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _completion(last: dict, text: str, finish_reason: str | None, duress: dict) -> dict:
    message = {"role": "assistant", "content": text}
    return {
        "id": last.get("id"), "object": "chat.completion", "created": last.get("created"), "model": last.get("model"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": last.get("usage"), "duress": duress,
    }


def create_app(gateway: Gateway) -> FastAPI:
    app = FastAPI(title="Duress")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        if not request.headers.get("content-type", "").startswith("application/json"):
            raise HTTPException(415, "send application/json")
        body = await request.json()
        exchange = gateway.exchange(body, request)
        if body.get("tools") or body.get("n", 1) != 1:
            raise HTTPException(400, "tools and n > 1 are not supported yet")
        if body.get("stream"):
            return StreamingResponse(gateway.stream(exchange), media_type="text/event-stream")
        try:
            return await gateway.complete(exchange)
        except UpstreamError as error:
            gateway.record(exchange, "error", 1, None)
            return JSONResponse({"error": {"type": "upstream_error", "message": str(error)}}, error.status)
        except httpx.HTTPError as error:
            gateway.record(exchange, "error", 1, None)
            message = f"could not reach the model provider: {type(error).__name__}"
            status = 504 if isinstance(error, httpx.TimeoutException) else 502
            return JSONResponse({"error": {"type": "upstream_error", "message": message}}, status)

    @app.get("/api/traces")
    async def traces():
        return gateway.traces.latest()

    @app.get("/")
    async def dashboard():
        return FileResponse(DASHBOARD)

    return app
