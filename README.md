# Duress

**Catches the answers your JSON schema forced an LLM to give.**

A customer writes: *"My laptop battery swelled up and it is smoking right now!"* Your schema allows `billing`, `shipping` or `login`. We sent that to a 550-billion-parameter model:

```json
{"category": "billing", "urgency": 3, "language": "en"}
```

It is valid JSON, and nothing warns you. The model wanted to say `hardware`, but your schema had no room for it. Duress tells you.

![The Duress dashboard: forced values are struck through, with what the model wanted written above them](docs/dashboard.png)

## Why your API won't tell you

Hosted APIs can report probabilities *after* the schema has blocked everything else. In one test on `particle-ai/particle-1`, the model answered `sarcastic` with about 100% confidence. With a schema that allowed only `positive` and `negative`, it answered `negative` and reported 98.6%.

## Install

Windows x86-64 with AVX2, and Python 3.11+, only for now. Not on PyPI yet:

```sh
git clone https://github.com/dheraingoud/duress && cd duress
pip install -e ".[gateway]"
```

Set `OPENROUTER_API_KEY`, or `DURESS_API_KEY` for another OpenAI-compatible API.

## Use it

**Check a schema** against sample prompts, one per line:

```sh
duress lint examples/support_ticket.schema.json examples/support_tickets.txt --model nvidia/nemotron-3-ultra-550b-a55b:free
```

```text
FORCED  category: 2 of 5 prompts. Wanted: 'hardware' x1, 'gdpr' x1
FORCED  language: 1 of 5 prompts. Wanted: 'de' x1
```

It exits with `1` when it finds a forced field, so it can run in CI.

**Run the gateway** and point any OpenAI-style client at `http://127.0.0.1:8787/v1`:

```sh
duress serve --probe-rate 0.1
```

- Cuts a reply at the first character that can no longer match the schema, then retries with the reason.
- Checks a share of replies for forced answers. Each check costs one extra request.
- Shows everything at `http://127.0.0.1:8787/`.

**Measure pressure on a local model** (`pip install -e ".[local]"`):

```python
from duress.local import LocalModel

model = LocalModel.load("Qwen/Qwen3.5-0.8B")
prompt = """Review: "The waiter forgot us and the soup was cold. Never again."
Reply with JSON only: {"sentiment": "...", "stars": 1-5}. Sentiment options: positive, neutral, mixed. If none of the options is accurate, write the accurate value instead."""
result = model.generate(prompt, schema)
result.json        # {"sentiment": "mixed", "stars": 1}
result.pressure    # {"sentiment": 0.9638, "stars": 0.0084}
result.fields[0].wanted    # "negative"
```

## How it works

```mermaid
flowchart LR
    S["Your schema"] --> G["Grammar engine"]
    G --> L["Local model: measure the probability on blocked tokens"]
    G --> H["Hosted model: cut the stream at the first impossible byte"]
    H --> P["Ask again with an open door: if no option fits, write the right value"]
    L --> R["What it said, and what it wanted to say"]
    P --> R
```

*Pressure* is the probability the model put on answers the schema blocked. Differences in case, quotes or spacing don't count. More in [the design](docs/design.md).

## Results

**Does pressure find bad schemas?** 30 short texts, each tested twice with Qwen3.5-0.8B: once with the right answer allowed, once with it missing. ([script](benchmarks/local_pressure.py), [cases](benchmarks/cases.jsonl))

| Measure | Result |
|---|---|
| AUC (1.0 is perfect, 0.5 is guessing) | 0.959 |
| Bad schemas flagged at pressure 0.5 | 23 of 30 |
| False alarms | 1 of 30 |
| Named the exact missing answer | 20 of 30 |

This is a small, hand-written set and one small model. **The last sentence of the prompt matters:** it invites the model to disagree. In an earlier trial without that sentence, only 13 of 30 were flagged.

**Hosted accuracy is not measured yet.** The [benchmark](benchmarks/hosted_probe.py) has not completed yet, because the free daily quota ran out. It sends 60 requests per model. The hosted examples above are single real runs.

**Is the engine fast?** One schema, a 248,320-token vocabulary, Ryzen 3 5300U, second of two runs. ([script](benchmarks/engines.py))

| Engine | Compile schema | Find allowed tokens, median | 99th percentile |
|---|---|---|---|
| Blood `grammar` | 0.36 ms | 3.1 µs | 12 µs |
| XGrammar 0.2.9 | 80 ms | 3.9 µs | 61 µs |
| llguidance | 0.65 ms | 25 µs | 135 µs |

Times are for repeated masks; first-time masks are slower for every engine, and XGrammar was fastest there. One schema on one laptop is not a full comparison.

## Limits

- Pressure is a warning, not proof. The model can be wrong about what it wanted.
- Only enums, constants, ranges, lengths, formats and patterns are checked for forced answers, not free text.
- A live stream can't be taken back, so it ends with an error event instead of a retry.
- The gateway doesn't support tool calls or `n > 1` yet.
- The gateway listens on localhost and has no login. Prompts and replies are stored in `duress.db` unless you pass `--no-content`. API keys are never stored.

## Credits

The grammar engine is the `grammar` package from [Blood](https://github.com/anomalyco/blood), built from a pinned commit by [`native/build.py`](native/build.py). Blood is MIT licensed; see [`licenses/`](licenses). The bindings, pressure meter, probe, gateway and dashboard are this project's own.

## Develop

```sh
pip install -e ".[dev,local]"
pytest
```
