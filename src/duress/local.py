"""Constrained generation on local Transformers models, with a pressure score for every field."""
import json
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from .engine import EngineError, Grammar, Vocabulary
from .schema import field_schema, format_path, options, plain
from .spans import scalar_spans

TOP_BLOCKED = 200
MAX_WHITESPACE = 16


@dataclass(frozen=True)
class Field:
    path: str
    value: object
    pressure: float
    wanted: str | None


@dataclass(frozen=True)
class Result:
    text: str
    fields: list[Field]

    @cached_property
    def json(self):
        return json.loads(self.text)

    @property
    def pressure(self) -> dict[str, float]:
        return {field.path: field.pressure for field in self.fields}


@dataclass(frozen=True)
class _Step:
    offset: int
    blocked: list[tuple[int, float]]


def _writes(raw: bytes, step: _Step, following: list[_Step], start: int, end: int) -> bool:
    stop = following[0].offset if following else len(raw)
    return step.offset < end and stop > start and not raw[step.offset:start].strip()


class LocalModel:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer
        size = model.get_output_embeddings().weight.shape[0]
        self.vocabulary = Vocabulary.from_tokenizer(tokenizer.backend_tokenizer, size, [tokenizer.eos_token_id])

    @cached_property
    def _whitespace(self) -> np.ndarray:
        return np.array([bool(token) and not token.strip() for token in self.vocabulary.tokens])

    @classmethod
    def load(cls, name: str) -> "LocalModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, low_cpu_mem_usage=True)
        return cls(model, AutoTokenizer.from_pretrained(name))

    def generate(self, prompt: str, schema: dict, max_tokens: int = 256, flag_at: float = 0.5) -> Result:
        prompt_ids = self._encode(prompt)
        matcher = Grammar(self.vocabulary, schema).matcher()
        steps, output, written, cache = [], [], b"", None
        feed = prompt_ids
        for _ in range(max_tokens):
            probabilities, cache = self._forward(feed, cache)
            allowed = matcher.allowed()
            if len(written) - len(written.rstrip()) >= MAX_WHITESPACE:
                allowed &= ~self._whitespace
            blocked = np.where(allowed, 0.0, probabilities)
            top = np.argpartition(-blocked, TOP_BLOCKED)[:TOP_BLOCKED]
            steps.append(_Step(len(written), [(int(i), float(blocked[i])) for i in top if blocked[i] > 0]))
            token = int(np.argmax(np.where(allowed, probabilities, -1.0)))
            if not allowed[token] or not matcher.accept_token(token):
                raise EngineError(f"no legal continuation after {written[-40:]!r}")
            if token in self.vocabulary.stop_ids:
                break
            output.append(token)
            written += self.vocabulary.tokens[token]
            feed = [token]
        else:
            raise ValueError(f"the reply did not finish within {max_tokens} tokens")
        text = written.decode()
        fields = [self._field(schema, path, text, start, end, steps, prompt_ids, output, flag_at)
                  for path, start, end in scalar_spans(text)]
        return Result(text, fields)

    def _encode(self, prompt: str) -> list[int]:
        chat = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, enable_thinking=False, tokenize=False,
        )
        return self.tokenizer.encode(chat, add_special_tokens=False)

    def _forward(self, ids: list[int], cache):
        with torch.inference_mode():
            result = self.model(torch.tensor([ids]), past_key_values=cache, use_cache=True)
            probabilities = torch.softmax(result.logits[0, -1].float(), -1).numpy()
        return probabilities, result.past_key_values

    def _field(self, schema, path, text, start, end, steps, prompt_ids, output, flag_at) -> Field:
        choices = options(field_schema(schema, path))
        raw = text.encode()
        pressure, wanted_at = 0.0, None
        for index, step in enumerate(steps):
            if not _writes(raw, step, steps[index + 1:index + 2], start, end):
                continue
            typed = raw[start:step.offset].decode(errors="ignore")
            objections = [(token, p) for token, p in step.blocked if self._objects(token, typed, choices)]
            total = sum(p for _, p in objections)
            pressure = max(pressure, total)
            if total >= flag_at and wanted_at is None:
                wanted_at = (index, typed, max(objections, key=lambda item: item[1])[0])
        wanted = None
        if wanted_at:
            index, typed, token = wanted_at
            wanted = self._speak_freely(prompt_ids + output[:index], typed, token)
        return Field(format_path(path), json.loads(raw[start:end]), round(min(pressure, 1.0), 4), wanted)

    def _objects(self, token: int, typed: str, choices: list | None) -> bool:
        said = plain(typed + self.vocabulary.tokens[token].decode(errors="ignore"))
        if said == plain(typed):
            return False
        return not any(plain(choice).startswith(said) for choice in choices or [])

    def _speak_freely(self, ids: list[int], typed: str, token: int, limit: int = 12) -> str:
        said = typed.encode() + self.vocabulary.tokens[token]
        feed, cache = [*ids, token], None
        for _ in range(limit):
            body = said.decode(errors="ignore").lstrip(' "')
            if any(mark in body for mark in '",}\n'):
                break
            probabilities, cache = self._forward(feed, cache)
            following = int(np.argmax(probabilities))
            if following in self.vocabulary.stop_ids:
                break
            said += self.vocabulary.tokens[following]
            feed = [following]
        body = said.decode(errors="ignore").lstrip(' "')
        for mark in '",}\n':
            body = body.split(mark)[0]
        return body.strip()
