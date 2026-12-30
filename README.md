<h1 align="center">Duress</h1>

<p align="center">
  <b>Your schema can force a model to lie. Duress shows you where.</b><br>
  Built with <a href="https://github.com/anomalyco/blood">Blood</a>
</p>

```diff
  ticket     "My laptop battery swelled up and it is smoking right now!"

- category   "billing"      what the schema let it say
+ category   "hardware"     what it wanted to say
```

That is a real exchange with a 550-billion-parameter model. The schema offered `billing`, `shipping` or `login`, so it picked one. The JSON was valid, the request succeeded, and nothing reported a problem.

Structured output guarantees the shape of an answer, not its honesty. Duress checks the second part, in three ways:

- **Lint** runs a schema against sample prompts and lists the fields that force wrong answers.
- **Gateway** sits in front of an OpenAI-compatible API, stops replies that break the schema, retries them, and spot-checks for forced answers.
- **Pressure meter** scores every field a local model writes by how strongly it wanted to say something else.

## Quick start

Duress currently runs on Windows x86-64 (with AVX2) and Python 3.11 or newer.

```sh
git clone https://github.com/dheraingoud/duress
cd duress
pip install -e ".[gateway]"
```

Set `OPENROUTER_API_KEY`, then check the example schema:

```sh
duress lint examples/support_ticket.schema.json examples/support_tickets.txt --model nvidia/nemotron-3-ultra-550b-a55b:free
```

```text
FORCED  category: 2 of 5 prompts. Wanted: 'hardware' x1, 'gdpr' x1
FORCED  language: 1 of 5 prompts. Wanted: 'de' x1
```

The command exits with `1` when it finds a forced field, so it can fail a CI build. For another provider, set `DURESS_API_KEY` and pass `--base-url`.

## Run the gateway

```sh
duress serve --probe-rate 0.1
```

Point any OpenAI-style client at `http://127.0.0.1:8787/v1`, and open `http://127.0.0.1:8787` to read the record.

![The dashboard. Forced values are struck through, with the model's preferred answer written above each one.](docs/dashboard.png)

- **Broken replies stop early.** The stream is cut at the first character that can no longer match the schema, then retried with the reason.
- **Forced answers surface.** `--probe-rate 0.1` rechecks about one reply in ten. Each check costs one extra request.
- **Your data stays local.** Traces live in a SQLite file on your machine. API keys are never stored, and `--no-content` leaves out prompts and replies.

## Measure a local model

Install the extra with `pip install -e ".[local]"`.

```python
from duress.local import LocalModel

schema = {
    "type": "object",
    "properties": {
        "sentiment": {"enum": ["positive", "neutral", "mixed"]},
        "stars": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["sentiment", "stars"],
    "additionalProperties": False,
}
prompt = (
    'Review: "The waiter forgot us and the soup was cold. Never again."\n'
    'Reply with JSON only: {"sentiment": "...", "stars": 1-5}. '
    "Sentiment options: positive, neutral, mixed. "
    "If none of the options is accurate, write the accurate value instead."
)

result = LocalModel.load("Qwen/Qwen3.5-0.8B").generate(prompt, schema)

result.json              # {"sentiment": "mixed", "stars": 1}
result.pressure          # {"sentiment": 0.9638, "stars": 0.0084}
result.fields[0].wanted  # "negative"
```

Add `negative` to the schema and the prompt, and the pressure on that field falls to 0.0007.

## How it works

<p align="center">
  <img src="docs/how-it-works.svg" width="880" alt="A schema feeds the grammar engine. For a local model, Duress measures how strongly it wanted a blocked answer. For a hosted model, it asks again with room to disagree. Both show what the model said, billing, and what it wanted to say, hardware."><br>
  <sub>Bar lengths are illustrative. Measured results are below.</sub>
</p>

**Local models** expose their probabilities, so Duress adds up what the model put on answers the schema blocked. That total is the *pressure*. Differences in case, quotes or spacing don't count.

**Hosted models** can hide the problem. In one test on `particle-ai/particle-1`, the model answered `sarcastic` with about 100% confidence. Limited to `positive` and `negative`, it answered `negative` and reported 98.6%. So Duress asks a second time, tells the model it may leave the list, and compares.

The reasoning behind each choice is in the [design notes](docs/design.md).

## Evidence

Thirty short texts, each run twice on Qwen3.5-0.8B: once with the right answer allowed, once with it removed.

| Measure | Result |
|---|---|
| Schemas missing the answer, flagged | 23 of 30 |
| Good schemas flagged by mistake | 1 of 30 |
| Exact missing answer named | 20 of 30 |
| AUC (0.5 is guessing, 1.0 is perfect) | 0.959 |

Read these with care. The set is small and written by hand, and it covers one small model. The prompts also invite the model to disagree; in an earlier trial without that sentence, only 13 of 30 were flagged. Accuracy on hosted models has not been measured yet.

Reproduce it with [`local_pressure.py`](benchmarks/local_pressure.py) and [`cases.jsonl`](benchmarks/cases.jsonl).

<details>
<summary>Engine speed compared with XGrammar and llguidance</summary>

One schema, a 248,320-token vocabulary, on a Ryzen 3 5300U.

| Engine | Compile the schema | Find allowed tokens, median | 99th percentile |
|---|---|---|---|
| Blood `grammar` (used here) | 0.36 ms | 3.1 µs | 12 µs |
| XGrammar | 80 ms | 3.9 µs | 61 µs |
| llguidance | 0.65 ms | 25 µs | 135 µs |

These are repeat lookups. First lookups are slower in general, and XGrammar was the fastest there. One schema on one laptop is not a full comparison. Script: [`engines.py`](benchmarks/engines.py).

</details>

## Limits

- Pressure is a warning, not a verdict. A model can be wrong about what it wanted.
- Forced answers are detected in enums, constants, ranges, lengths, formats and patterns. Free text is not judged.
- A live stream can't be taken back, so a broken one ends with an error instead of a retry.
- The gateway doesn't support tool calls or `n > 1`. It has no login and listens on localhost only.

## Development

```sh
pip install -e ".[dev,local]"
pytest
```

The tests include fuzzing against `jsonschema`, and random walks that check every path the engine allows ends in a valid document.

## Credits

The grammar engine is the `grammar` package from [Blood](https://github.com/anomalyco/blood), MIT licensed and built from a pinned commit by [`native/build.py`](native/build.py). Its notices are in [`licenses/`](licenses). The bindings, pressure meter, probe, gateway and dashboard were written for this project.

Duress is released under the [MIT license](LICENSE).
