"""How often the open-door probe flags a missing answer, and how often it raises a false alarm."""
import asyncio
import sys

import httpx
from cases import pairs

from duress.hosted import OPENROUTER, UpstreamError, api_key, probe


async def score(client, model):
    gate = asyncio.Semaphore(4)

    async def one(case, present, schema, question):
        async with gate:
            try:
                found = await probe(client, model, [{"role": "user", "content": question}], schema)
            except (UpstreamError, httpx.HTTPError) as error:
                return present, None, case, f"{type(error).__name__}: {error}"[:160]
            if not found.answered:
                return present, None, case, "the reply was not JSON"
            return present, bool(found.refused), case, found.summary()

    results = await asyncio.gather(*(one(*pair) for pair in pairs()))
    missing = [flagged for present, flagged, *_ in results if not present and flagged is not None]
    allowed = [flagged for present, flagged, *_ in results if present and flagged is not None]
    print(f"{model}: caught {sum(missing)}/{len(missing)}, false alarms {sum(allowed)}/{len(allowed)}, "
          f"no answer {sum(flagged is None for _, flagged, *_ in results)}")
    for reason in sorted({summary for _, flagged, _, summary in results if flagged is None}):
        print("  no answer:", reason)
    for present, flagged, case, summary in results:
        if flagged is not None and flagged == present:
            print("  wrong:", "allowed" if present else "missing", case["answer"], summary)


async def main():
    headers = {"Authorization": f"Bearer {api_key()}"}
    async with httpx.AsyncClient(base_url=OPENROUTER, headers=headers, timeout=60) as client:
        for model in sys.argv[1:]:
            await score(client, model)


asyncio.run(main())
