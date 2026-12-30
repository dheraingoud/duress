# Duress design

**Problem.** A JSON schema guarantees shape, not truth. When the right answer is missing from an enum or a range, the model is forced to give a wrong one, and nothing reports it.

**Goal.** Make forced answers visible, for local models and hosted APIs.

## Approaches considered

| Approach | Trade-off |
|---|---|
| Read probabilities from the hosted API's constrained reply | Fails: hosted probabilities are reported after blocking, so a forced answer looks confident |
| **Local models: measure probability on blocked tokens** | Direct signal, needs logits. Chosen |
| **Hosted models: ask again with an open door** | Works on any model, costs one more call. Chosen |

An *open door* tells the model the allowed values and invites it to write the accurate one if none fits.

## Parts

- `engine.py`: bindings for the Blood `grammar` package. Reply checking uses its RFC 8259 dialect. Local generation uses the dialect without JSON escapes in enum values, because the RFC one can start an escape it cannot finish.
- `local.py`: constrained generation with a pressure score per field.
- `probe.py`: the open-door check for hosted models, used by `duress lint` and the gateway.
- `gateway.py`: OpenAI-compatible proxy. Cuts a stream at the first impossible byte and retries.
- `traces.py` and `dashboard.html`: a local SQLite log and a page to read it.

## Decisions

- Pressure ignores formatting: a blocked token that only differs in case, quotes or spacing does not count.
- Replies are retried only for clients that wait for the whole reply. A live stream cannot be taken back, so it ends with an error event.
- Hosted replies may list keys in any order. Local generation follows schema order.
- The gateway also checks a finished reply with `jsonschema`, because the engine does not enforce `format`. Local generation does not.
- Local generation refuses undeclared keys. The gateway allows them unless the schema sets `additionalProperties: false`.
- A schema the engine cannot compile passes through and is recorded as `unchecked`.
- The gateway listens on localhost and never stores API keys.

## Limits

Pressure is a warning, not proof of a mistake. Only enums, constants, numeric ranges, lengths and patterns can put a model under duress; nothing here judges free text.
