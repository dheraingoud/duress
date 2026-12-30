"""Command line: `duress lint` checks a schema, `duress serve` runs the gateway."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

from .hosted import OPENROUTER, api_key
from .lint import lint


def main() -> int:
    parser = argparse.ArgumentParser(prog="duress", description="Catches the answers your JSON schema forced an LLM to give.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("lint", help="find schema fields that force wrong answers")
    check.add_argument("schema", type=Path)
    check.add_argument("prompts", type=Path, help="text file with one prompt per line")
    check.add_argument("--model", required=True)
    check.add_argument("--base-url", default=OPENROUTER)
    check.set_defaults(run=_lint)
    serve = commands.add_parser("serve", help="run the gateway and dashboard on localhost")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--base-url", default=OPENROUTER)
    serve.add_argument("--traces", default="duress.db", help="SQLite file for traces")
    serve.add_argument("--probe-rate", type=float, default=0.0, help="share of replies to check for forced answers")
    serve.add_argument("--no-content", action="store_true", help="record outcomes but not prompts or replies")
    serve.set_defaults(run=_serve)
    arguments = parser.parse_args()
    return arguments.run(arguments)


def _lint(arguments) -> int:
    schema = json.loads(arguments.schema.read_text(encoding="utf-8"))
    prompts = [line for line in arguments.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not api_key():
        print("Set DURESS_API_KEY or OPENROUTER_API_KEY first.", file=sys.stderr)
        return 2

    async def run():
        headers = {"Authorization": f"Bearer {api_key()}"}
        async with httpx.AsyncClient(base_url=arguments.base_url, headers=headers, timeout=120) as client:
            return await lint(client, arguments.model, schema, prompts)

    report = asyncio.run(run())
    for finding in report.findings:
        values = ", ".join(f"{value!r} x{count}" for value, count in finding.wanted)
        print(f"FORCED  {finding.path}: {finding.forced} of {finding.prompts} prompts. Wanted: {values}")
    for reason in report.skipped:
        print(f"skipped one prompt: {reason}", file=sys.stderr)
    if not report.checked:
        return 2
    if not report.findings:
        print(f"No forced fields in {report.checked} prompts.")
    return 1 if report.findings else 0


def _serve(arguments) -> int:
    import uvicorn

    from .gateway import Gateway, create_app
    from .traces import Traces

    client = httpx.AsyncClient(base_url=arguments.base_url, timeout=120)
    traces = Traces(arguments.traces, keep_content=not arguments.no_content)
    gateway = Gateway(client, traces, api_key(), arguments.probe_rate)
    print(f"Gateway: http://127.0.0.1:{arguments.port}/v1  Dashboard: http://127.0.0.1:{arguments.port}/")
    uvicorn.run(create_app(gateway), host="127.0.0.1", port=arguments.port, log_level="warning")
    return 0
