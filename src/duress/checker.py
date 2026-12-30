"""Checks a streamed JSON reply byte by byte and reports the first byte that breaks the schema."""
import json
from dataclasses import asdict, dataclass
from functools import lru_cache

import jsonschema

from .engine import Grammar, Vocabulary
from .schema import format_path, validator

FENCE = "```"


@dataclass(frozen=True)
class Cut:
    written: str
    got: str
    expected: str

    def __str__(self) -> str:
        return f"after {self.written[-60:]!r} expected {self.expected}, got {self.got!r}"

    def as_dict(self) -> dict:
        return asdict(self) | {"message": str(self)}


@lru_cache(maxsize=1)
def _vocabulary() -> Vocabulary:
    return Vocabulary.raw_bytes()


@lru_cache(maxsize=128)
def _grammar(schema: str) -> Grammar:
    return Grammar(_vocabulary(), json.loads(schema), any_order=True, strict=False)


class StreamChecker:
    def __init__(self, schema: dict):
        self.schema = schema
        self.matcher = _grammar(json.dumps(schema, sort_keys=False)).matcher()
        self.pending = ""
        self.text = ""
        self.finished = False

    def feed(self, chunk: str) -> Cut | None:
        if self.finished:
            return None
        if not self.text:
            self.pending += chunk
            chunk = self._opening()
        for char in chunk:
            if self.text.endswith("}") and self.matcher.is_complete():
                self.finished = True
                return None
            for byte in char.encode():
                if not self.matcher.accept_bytes(bytes([byte])):
                    return Cut(self.text, char, self._expected())
            self.text += char
        return None

    def _opening(self) -> str:
        body = self.pending.lstrip()
        if FENCE.startswith(body[:3]) and not body.startswith(FENCE):
            return ""
        if body.startswith(FENCE):
            _, newline, body = body.partition("\n")
            if not newline:
                return ""
        return body.lstrip()

    def finish(self) -> Cut | None:
        if not self.matcher.is_complete():
            return Cut(self.text, "end of reply", self._expected())
        try:
            validator(self.schema).validate(json.loads(self.text))
        except jsonschema.ValidationError as error:
            path = format_path(tuple(error.absolute_path))
            return Cut(self.text, json.dumps(error.instance)[:80], f"{path} to satisfy {error.validator} {error.validator_value!r}")
        return None

    def _expected(self) -> str:
        allowed = self.matcher.allowed()
        printable = [chr(b) for b in range(33, 127) if allowed[b]]
        return "one of " + " ".join(printable[:12]) if len(printable) <= 24 else "other text"
