"""Finds the schema fields that force wrong answers across a set of prompts."""
import asyncio
import re
from collections import Counter
from dataclasses import dataclass

import httpx

from .hosted import UpstreamError, probe


@dataclass(frozen=True)
class Finding:
    path: str
    forced: int
    prompts: int
    wanted: list[tuple[str, int]]


@dataclass(frozen=True)
class Report:
    findings: list[Finding]
    checked: int
    skipped: list[str]


async def lint(client: httpx.AsyncClient, model: str, schema: dict, prompts: list[str], parallel: int = 4) -> Report:
    gate = asyncio.Semaphore(parallel)

    async def check(prompt: str):
        async with gate:
            try:
                return await probe(client, model, [{"role": "user", "content": prompt}], schema)
            except (UpstreamError, httpx.HTTPError) as error:
                return f"{type(error).__name__}: {error}"

    results = await asyncio.gather(*map(check, prompts))
    skipped = [r if isinstance(r, str) else "the reply was not JSON"
               for r in results if isinstance(r, str) or not r.answered]
    probes = [r for r in results if not isinstance(r, str) and r.answered]
    forced: Counter = Counter()
    wanted: dict[str, Counter] = {}
    for result in probes:
        paths = {re.sub(r"\[\d+\]", "[]", path) for path in result.refused}
        forced.update(paths)
        for path, values in result.refused.items():
            wanted.setdefault(re.sub(r"\[\d+\]", "[]", path), Counter()).update(values)
    findings = [Finding(path, count, len(probes), wanted[path].most_common(5)) for path, count in forced.most_common()]
    return Report(findings, len(probes), skipped)
